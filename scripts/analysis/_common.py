"""Shared read-only helpers for the feasibility audit (scripts/analysis/).

Reads only data/standardized/<dataset>/<game_id>/. Never touches data/raw/ and
writes nothing under data/. Analysis only: no resampling of stored data, no
clip files, no model code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
STD_ROOT = REPO_ROOT / "data" / "standardized"

DATASETS = ("idsse", "metrica", "wcsf_groningen")


def game_dirs() -> list[Path]:
    return sorted(p for ds in DATASETS for p in (STD_ROOT / ds).glob(f"{ds}_*") if p.is_dir())


def load_game(gdir: Path, tracking_cols: list[str] | None = None) -> dict:
    """Load one standardized game into a dict of DataFrames (missing optional files -> None)."""
    g = {"dir": gdir, "game_id": gdir.name, "dataset": gdir.parent.name,
         "meta": json.loads((gdir / "metadata.json").read_text(encoding="utf-8"))}
    g["players"] = pd.read_csv(gdir / "players.csv", dtype={"source_player_id": str})
    g["tracking"] = pd.read_parquet(gdir / "tracking.parquet", columns=tracking_cols)
    for name, fn in (("ball", "ball.parquet"), ("events", "events.csv"),
                     ("possession", "possession.csv"), ("anomalies", "anomalies.csv")):
        p = gdir / fn
        if not p.exists():
            g[name] = None
        elif fn.endswith(".parquet"):
            g[name] = pd.read_parquet(p)
        else:
            g[name] = pd.read_csv(p, dtype={"source_event_id": str})
    return g


def frame_index(ts: pd.Series | np.ndarray, fps: float) -> np.ndarray:
    """Integer frame index within a period from the period clock (timestamp * fps, rounded)."""
    return np.rint(np.asarray(ts, dtype=float) * fps).astype(np.int64)


def period_grid(g: dict) -> dict[int, int]:
    """Number of frames per period on the regular grid 0..max(frame index)."""
    fps = g["meta"]["tracking_fps_original"]
    t = g["tracking"]
    out = {}
    for p, ts in t.groupby("period")["timestamp"]:
        out[int(p)] = int(frame_index(ts.max(), fps)) + 1
    return out


def per_frame_arrays(g: dict) -> dict[int, dict[str, np.ndarray]]:
    """Per period, arrays on the full regular frame grid (missing frames included):

    n_home, n_away: tracked players per team; ball: ball row present;
    in_play: 1 true / 0 false / -1 null-or-no-ball; poss: 1 home / 0 away / -1 none.
    """
    meta = g["meta"]
    fps = meta["tracking_fps_original"]
    home, away = meta["home_team_id"], meta["away_team_id"]
    grid = period_grid(g)
    t = g["tracking"]
    out = {}
    for p, n in grid.items():
        tp = t[t.period == p]
        fi = frame_index(tp.timestamp, fps)
        d = {"n_home": np.bincount(fi[(tp.team_id == home).to_numpy()], minlength=n)[:n],
             "n_away": np.bincount(fi[(tp.team_id == away).to_numpy()], minlength=n)[:n],
             "ball": np.zeros(n, bool), "in_play": np.full(n, -1, np.int8),
             "poss": np.full(n, -1, np.int8)}
        b = g["ball"]
        if b is not None:
            bp = b[b.period == p]
            bi = frame_index(bp.timestamp, fps)
            ok = (bi >= 0) & (bi < n)
            bi, bp = bi[ok], bp[ok]
            d["ball"][bi] = True
            ip = bp.in_play
            known = ip.notna().to_numpy()
            d["in_play"][bi[known]] = ip[known].astype(bool).astype(np.int8).to_numpy()
            if "possession_team_id" in bp:
                pt = bp.possession_team_id.to_numpy()
                d["poss"][bi[pt == home]] = 1
                d["poss"][bi[pt == away]] = 0
        out[p] = d
    return out


def dense(g: dict) -> dict:
    """Dense arrays on the concatenated (P1, P2, ...) native grid, for analysis only:

    pos[f, j, 2]  player j's x, y (NaN when j has no row at f); players ordered as players.csv
    team[j]       1 home / 0 away;  ball[f, 2] (NaN when no ball row);  period[f];  fi[f] (frame in period)
    home_dir[f]   +1 if the home team attacks +x in that frame's period, else -1
    """
    meta = g["meta"]
    fps = meta["tracking_fps_original"]
    arr = per_frame_arrays(g)
    offsets, total = {}, 0
    for p, a in arr.items():
        offsets[p] = total
        total += len(a["ball"])
    pids = list(g["players"].player_id)
    col = {pid: j for j, pid in enumerate(pids)}
    t = g["tracking"]
    idx = np.array([offsets[p] for p in t.period]) + frame_index(t.timestamp, fps)
    j = t.player_id.map(col).to_numpy()
    pos = np.full((total, len(pids), 2), np.nan, dtype=np.float32)
    pos[idx, j, 0] = t.x.to_numpy()
    pos[idx, j, 1] = t.y.to_numpy()
    ball = np.full((total, 2), np.nan, dtype=np.float32)
    b = g["ball"]
    if b is not None:
        bi = np.array([offsets[p] for p in b.period]) + frame_index(b.timestamp, fps)
        ball[bi, 0] = b.x.to_numpy()
        ball[bi, 1] = b.y.to_numpy()
    hdir = {pp["period"]: (1 if pp["home_attacks_positive_x"] else -1) for pp in meta["periods"]}
    period = np.concatenate([np.full(len(a["ball"]), p) for p, a in arr.items()])
    return {
        "pos": pos, "ball": ball, "period": period, "offsets": offsets,
        "fi": np.concatenate([np.arange(len(a["ball"])) for a in arr.values()]),
        "team": (g["players"].team_id == meta["home_team_id"]).astype(int).to_numpy(),
        "home_dir": np.array([hdir[p] for p in period], dtype=np.int8),
        "in_play": np.concatenate([a["in_play"] for a in arr.values()]),
        "poss": np.concatenate([a["poss"] for a in arr.values()]),
        "fps": fps,
    }


def describe(x) -> dict:
    """min, 25/50/75/90 percentiles, max, n (NaNs dropped)."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return {"n": 0}
    q = np.percentile(a, [0, 25, 50, 75, 90, 100])
    return {"n": int(a.size), "min": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p90": q[4], "max": q[5]}


def save(df: pd.DataFrame, name: str) -> Path:
    """Write a result table to the scratch output folder given by $FEAS_OUT (default: no file)."""
    import os
    out = os.environ.get("FEAS_OUT")
    if not out:
        return Path()
    p = Path(out) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p
