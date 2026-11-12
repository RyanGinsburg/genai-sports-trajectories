"""Validate standardized games against docs/DATA_FORMAT.md and for data quality.

    python scripts/validate_dataset.py --dataset idsse                       # every game
    python scripts/validate_dataset.py --dataset idsse --game idsse_DFL-MAT-J03WMX

Reads only ``data/standardized/<dataset>/<game_id>/`` (never raw files), so it
works for any dataset. Rules come from ``src/schema.py`` (mirror of DATA_FORMAT.md).

Each check is PASS, WARN (look at it, may be fine for this source) or FAIL
(breaks the format or is physically impossible). Writes
``data/standardized/<dataset>/validation_report.md`` and exits with status 1 if
anything FAILs.

Checks
  A. Schema: required files; metadata fields, types, tracking_type,
     coordinate_system, periods; table columns, kinds, nulls, quality_flag values,
     sort order; ID prefixes and cross-file consistency.
  B. Units / origin / orientation: centre origin, metres, speed in m/s (compared
     with speed implied by positions), home direction per period from goalkeepers.
  C. Quality: frame rate and timestamp consistency, players per frame and team
     (22 never assumed), duplicates, NaN positions, gaps inside on-pitch spans,
     stable IDs (within and across games), coordinate bounds, ball completeness,
     implausible jumps, events and possession sanity.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import anomalies as anomaly_detection  # noqa: E402
from src import schema  # noqa: E402

STD_ROOT = REPO_ROOT / "data" / "standardized"

# Thresholds. Physical limits are deliberately loose: they catch unit and
# identity errors, not sporting outliers.
PLAYER_MAX_SPEED = 12.0       # m/s implied between consecutive frames
TELEPORT_SPEED = schema.ANOMALY_JUMP_SPEED  # 50 m/s: a position reset or identity swap -> WARN if any
BALL_MAX_SPEED = 50.0         # m/s
JUMP_WARN_FRAC = 1e-4         # fraction of player steps above the limit -> WARN
JUMP_FAIL_FRAC = 1e-2         # -> FAIL
OUTSIDE_MARGIN_M = 5.0        # beyond touch/goal line before a position counts as "outside"
OUTSIDE_WARN_FRAC = 0.01      # fraction of player rows outside -> WARN
FAR_OUTSIDE_M = 25.0          # beyond the lines: impossible for players -> FAIL
MAX_PER_TEAM = 11
MIN_PER_TEAM = 7              # fewer is not a legal match situation
SPEED_RATIO_OK = (0.8, 1.25)  # provided / implied speed, median
EVENT_TIME_SLACK_S = 120.0    # events this far outside a period's tracking -> WARN

STATUS_ORDER = {"FAIL": 0, "WARN": 1, "PASS": 2}


@dataclass
class Report:
    game: str
    rows: list[tuple[str, str, str, str]] = field(default_factory=list)  # (section, status, check, detail)
    metrics: dict = field(default_factory=dict)  # key numbers for the cross-game summary

    def add(self, section: str, status: str, check: str, detail: str = "") -> None:
        self.rows.append((section, status, check, detail))

    def ok(self, cond: bool, section: str, check: str, detail: str = "", bad: str = "FAIL") -> bool:
        self.add(section, "PASS" if cond else bad, check, detail)
        return cond

    def worst(self) -> str:
        return min((r[1] for r in self.rows), key=STATUS_ORDER.get, default="PASS")


# --------------------------------------------------------------------- helpers

def kind_ok(series: pd.Series, kind: str) -> bool:
    s = series.dropna()
    if s.empty:
        return True
    if kind == "string":
        return ptypes.is_string_dtype(series) or all(isinstance(v, str) for v in s.head(1000))
    if kind == "int":
        if ptypes.is_integer_dtype(series):
            return True
        return ptypes.is_float_dtype(series) and bool(np.all(np.mod(s, 1) == 0))
    if kind == "float":
        return ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)
    if kind == "bool":
        if ptypes.is_bool_dtype(series):
            return True
        return set(s.astype(str).str.lower().unique()) <= {"true", "false"}
    raise ValueError(kind)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"source_event_id": str, "source_player_id": str})


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}g}" if isinstance(x, float) else str(x)


# --------------------------------------------------------------- A. schema

def check_metadata(rep: Report, game_dir: Path, dataset: str) -> dict | None:
    sec = "schema: metadata"
    try:
        meta = json.loads((game_dir / "metadata.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        rep.add(sec, "FAIL", "metadata.json parses", repr(exc))
        return None
    for level, fields in schema.METADATA.items():
        for name, types in fields.items():
            if name not in meta or meta[name] is None:
                if level == "required":
                    rep.add(sec, "FAIL", f"required field `{name}`", "missing")
                elif level == "preferred":
                    rep.add(sec, "WARN", f"preferred field `{name}`", "missing")
                continue
            if not isinstance(meta[name], types) or isinstance(meta[name], bool) and bool not in types:
                rep.add(sec, "FAIL", f"field `{name}` type", f"{type(meta[name]).__name__}")
    known = {k for f in schema.METADATA.values() for k in f}
    extra = sorted(set(meta) - known)
    rep.ok(not extra, sec, "no fields outside the format", ", ".join(extra), bad="WARN")
    rep.ok(meta.get("game_id") == game_dir.name, sec, "game_id = folder name", str(meta.get("game_id")))
    rep.ok(meta.get("source_dataset") == dataset, sec, "source_dataset = dataset", str(meta.get("source_dataset")))
    rep.ok(str(meta.get("game_id", "")).startswith(f"{dataset}_"), sec, "game_id has dataset prefix")
    rep.ok(meta.get("id_scope") in schema.ID_SCOPES, sec, "id_scope allowed", str(meta.get("id_scope")))
    rep.ok(meta.get("tracking_type") in schema.TRACKING_TYPES, sec, "tracking_type allowed",
           str(meta.get("tracking_type")))
    rep.ok(meta.get("coordinate_system") == schema.COORDINATE_SYSTEM, sec,
           "coordinate_system matches the format", json.dumps(meta.get("coordinate_system")))
    fps = meta.get("tracking_fps_original")
    rep.ok(isinstance(fps, (int, float)) and fps > 0, sec, "tracking_fps_original > 0", str(fps))
    teams = {meta.get("home_team_id"), meta.get("away_team_id")}
    tracked = meta.get("tracked_team_ids") or []
    rep.ok(bool(tracked) and set(tracked) <= teams, sec, "tracked_team_ids ⊆ {home, away}", str(tracked))
    rep.ok(all(str(t).startswith(f"{dataset}_") for t in teams), sec, "team ids have dataset prefix")
    periods = meta.get("periods") or []
    good = all(isinstance(p, dict) and all(isinstance(p.get(k), t) and not (bool not in t and isinstance(p.get(k), bool))
                                           for k, t in schema.PERIOD_REQUIRED.items()) for p in periods)
    rep.ok(bool(periods) and good, sec, "periods well-formed", json.dumps(periods))
    ko = [p.get("kickoff_offset_s") for p in periods if isinstance(p, dict)]
    has_ko = bool(ko) and all(v is not None for v in ko)
    rep.ok(has_ko, sec, "periods have kickoff_offset_s", str(ko), bad="WARN")
    if has_ko:
        rep.ok(all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in ko), sec,
               "kickoff_offset_s is a finite number", str(ko))
    bases = [p["period_start_basis"] for p in periods if isinstance(p, dict) and "period_start_basis" in p]
    if bases:
        rep.ok(set(bases) <= schema.PERIOD_START_BASES, sec, "period_start_basis allowed", ", ".join(map(str, bases)))
    if len(tracked) < 2:
        rep.ok(bool(meta.get("notes")), sec, "one-team tracking explained in notes")
    return meta


def check_table_schema(rep: Report, name: str, df: pd.DataFrame) -> None:
    sec = f"schema: {name}"
    spec = schema.TABLES[name]
    missing_req = [c for c in spec["required"] if c not in df]
    rep.ok(not missing_req, sec, "required columns present", ", ".join(missing_req))
    missing_pref = [c for c in spec["preferred"] if c not in df]
    rep.ok(not missing_pref, sec, "preferred columns present", ", ".join(missing_pref), bad="WARN")
    extra = [c for c in df.columns if c not in schema.columns(name)]
    rep.ok(not extra, sec, "no columns outside the format", ", ".join(extra), bad="WARN")
    kinds = {**spec["required"], **spec["preferred"], **spec["optional"]}
    wrong = [f"{c} ({df[c].dtype}, want {k})" for c, k in kinds.items() if c in df and not kind_ok(df[c], k)]
    rep.ok(not wrong, sec, "column types", "; ".join(wrong))
    nulls = [f"{c}: {int(df[c].isna().sum())}" for c in spec["required"]
             if c in df and c not in spec["nullable"] and df[c].isna().any()]
    rep.ok(not nulls, sec, "no nulls in required columns", "; ".join(nulls))
    if "quality_flag" in df:
        vals = set(df["quality_flag"].dropna().unique())
        rep.ok(vals <= schema.QUALITY_FLAGS, sec, "quality_flag values allowed", ", ".join(sorted(map(str, vals))))


def check_ids(rep: Report, meta: dict, players: pd.DataFrame, tracking: pd.DataFrame, dataset: str) -> None:
    sec = "ids"
    teams = {meta["home_team_id"], meta["away_team_id"]}
    rep.ok(players.player_id.is_unique, sec, "players.csv player_id unique")
    rep.ok(players.player_id.astype(str).str.startswith(f"{dataset}_").all(), sec, "player ids have dataset prefix")
    rep.ok(set(players.team_id) <= teams, sec, "players.csv team_id ∈ {home, away}")
    rep.ok((tracking.game_id == meta["game_id"]).all(), sec, "tracking game_id = metadata game_id")
    tp = set(tracking.player_id.unique())
    unknown = tp - set(players.player_id)
    rep.ok(not unknown, sec, "every tracked player is in players.csv", f"{len(unknown)} unknown")
    absent = set(players.player_id) - tp
    rep.ok(not absent, sec, "every players.csv player has tracking rows",
           f"{len(absent)} without rows", bad="WARN")
    per_player = tracking.groupby("player_id", observed=True).team_id.nunique()
    rep.ok((per_player == 1).all(), sec, "each player has one team in tracking",
           f"{int((per_player > 1).sum())} players with several")
    team_map = tracking.groupby("player_id", observed=True).team_id.first()
    pl = players.set_index("player_id").team_id
    common = team_map.index.intersection(pl.index)
    mism = int((team_map.loc[common] != pl.loc[common]).sum())
    rep.ok(mism == 0, sec, "tracking team = players.csv team", f"{mism} mismatches")
    rep.ok(set(tracking.team_id.unique()) <= set(meta["tracked_team_ids"]), sec,
           "tracking team_id ⊆ tracked_team_ids")
    if "jersey_number" in players:
        dup = players.dropna(subset=["jersey_number"]).duplicated(["team_id", "jersey_number"]).sum()
        rep.ok(dup == 0, sec, "jersey numbers unique within team", f"{int(dup)} duplicates", bad="WARN")


# ------------------------------------------------ B. units, origin, orientation

def check_units_orientation(rep: Report, meta: dict, tracking: pd.DataFrame, steps: pd.DataFrame) -> None:
    sec = "units / orientation"
    L, W = meta.get("pitch_length_m") or 105.0, meta.get("pitch_width_m") or 68.0
    x, y = tracking.x, tracking.y
    rep.ok(x.min() < -L / 4 and x.max() > L / 4, sec, "x spans both halves (centre origin)",
           f"x {x.min():.1f}..{x.max():.1f}")
    rep.ok(y.min() < -W / 4 and y.max() > W / 4, sec, "y spans both sides (centre origin)",
           f"y {y.min():.1f}..{y.max():.1f}")
    rep.ok(x.abs().max() < L, sec, "coordinates look like metres", f"max |x| {x.abs().max():.1f}")
    if "speed" in tracking and len(steps):
        moving = steps[(steps.implied > 1.0) & steps.speed.notna()]
        ratio = float((moving.speed / moving.implied).median()) if len(moving) else float("nan")
        lo, hi = SPEED_RATIO_OK
        detail = f"median provided/implied speed = {ratio:.3f} over {len(moving):,} moving steps"
        if 3.0 < ratio < 4.2:
            rep.add(sec, "FAIL", "speed is m/s", detail + " (looks like km/h)")
        else:
            rep.ok(lo <= ratio <= hi, sec, "speed is m/s", detail)
    # direction: each team's goalkeeper = the regular player furthest from the centre on average
    for p in meta.get("periods", []):
        g = tracking[tracking.period == p["period"]]
        if g.empty:
            rep.add(sec, "FAIL", f"period {p['period']} has tracking", "no rows")
            continue
        verdicts = []
        for team, sign_if_attacks_pos in ((meta["home_team_id"], 1), (meta["away_team_id"], -1)):
            tg = g[g.team_id == team]
            if tg.empty:
                continue
            stats = tg.groupby("player_id", observed=True).agg(n=("x", "size"), mx=("x", "mean"))
            regular = stats[stats.n >= 0.5 * stats.n.max()]
            gk_x = float(regular.mx.loc[regular.mx.abs().idxmax()])
            # a team attacking +x keeps its goalkeeper at negative x
            attacks_pos = gk_x < 0
            verdicts.append(attacks_pos if sign_if_attacks_pos == 1 else not attacks_pos)
        consistent = all(v == p["home_attacks_positive_x"] for v in verdicts)
        rep.ok(bool(verdicts) and consistent, sec, f"period {p['period']} direction matches goalkeepers",
               f"home_attacks_positive_x={p['home_attacks_positive_x']}")


# --------------------------------------------------------------- C. quality

def player_steps(tracking: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Consecutive rows of the same player exactly one frame apart, with implied speed."""
    cols = ["player_id", "period", "timestamp", "x", "y"] + (["speed"] if "speed" in tracking else [])
    t = tracking[cols].sort_values(["player_id", "period", "timestamp"], kind="stable")
    same = (t.player_id.values[1:] == t.player_id.values[:-1]) & (t.period.values[1:] == t.period.values[:-1])
    dt = np.diff(t.timestamp.values)
    one = same & np.isclose(dt, 1 / fps, rtol=0.05)
    dist = np.hypot(np.diff(t.x.values), np.diff(t.y.values))
    out = pd.DataFrame({"player_id": t.player_id.values[1:][one], "implied": dist[one] * fps})
    if "speed" in t:
        out["speed"] = t.speed.values[1:][one]
    return out


def check_time(rep: Report, meta: dict, tracking: pd.DataFrame, fps: float) -> None:
    sec = "time"
    dt0 = 1 / fps
    meta_periods = sorted(p["period"] for p in meta.get("periods", []))
    rep.ok(sorted(tracking.period.unique().tolist()) == meta_periods, sec, "periods in data = metadata periods",
           f"{sorted(tracking.period.unique().tolist())} vs {meta_periods}")
    for period, g in tracking.groupby("period"):
        ts = np.unique(g.timestamp.values)
        d = np.diff(ts)
        rep.ok(abs(ts[0]) < dt0 / 2, sec, f"period {period}: tracking starts at 0", f"first {ts[0]:.3f} s")
        mode = float(pd.Series(np.round(d, 6)).mode().iloc[0]) if len(d) else float("nan")
        rep.ok(np.isclose(mode, dt0, rtol=0.01), sec, f"period {period}: frame interval = 1/fps",
               f"typical step {mode:.4f} s vs {dt0:.4f} s")
        gaps = d > 1.5 * dt0
        rep.ok(not gaps.any(), sec, f"period {period}: no gaps in frame times",
               f"{int(gaps.sum())} gaps, {float((d[gaps] - dt0).sum()):.1f} s missing", bad="WARN")
        off = np.abs(d / dt0 - np.round(d / dt0)) > 0.05
        rep.ok(not off.any(), sec, f"period {period}: timestamps on the frame grid",
               f"{int(off.sum())} off-grid steps", bad="WARN")
        rep.add(sec, "PASS", f"period {period}: duration", f"{ts[-1] / 60:.1f} min, {len(ts):,} frames")
        if "frame" in g:
            fr = g.drop_duplicates("timestamp").sort_values("timestamp")
            resid = fr.timestamp.values - (fr.frame.values - fr.frame.values[0]) / fps
            rep.ok(np.abs(resid).max() < dt0 / 2, sec, f"period {period}: timestamp = (frame − first frame)/fps",
                   f"max deviation {np.abs(resid).max():.4f} s")
    p, t = tracking.period.values, tracking.timestamp.values
    pid = tracking.player_id.astype(str).values
    dp, dtt = np.diff(p), np.diff(t)
    ok = bool(np.all((dp > 0) | ((dp == 0) & (dtt > 0)) | ((dp == 0) & (dtt == 0) & (pid[1:] > pid[:-1]))))
    rep.ok(ok, sec, "tracking sorted by period, timestamp, player_id")


def substitution_overlaps(tracking: pd.DataFrame, team: str, over: pd.Series) -> set:
    """(period, timestamp) frames where the team's one extra player is a substitution overlap.

    Allowed only when the team has exactly MAX_PER_TEAM + 1 players on that frame, and one
    of them has their last frame there while another has their first frame there, at
    identical coordinates (within schema.SUB_OVERLAP_TOLERANCE_M). Metrica keeps such a
    one-frame overlap. Any other excess is not allowed.
    """
    over = over[over == MAX_PER_TEAM + 1]
    if over.empty or len(over) > 5000:  # a real overlap is rare; thousands means something else
        return set()
    frames = over.index.to_frame(index=False)
    tt = tracking[tracking.team_id == team]
    span = tt.groupby(["player_id", "period"], observed=True).timestamp.agg(first="min", last="max")
    sel = tt.merge(frames, on=["period", "timestamp"]).join(span, on=["player_id", "period"])
    allowed = set()
    for key, g in sel.groupby(["period", "timestamp"]):
        enders = g[(g.timestamp == g["last"]) & (g.timestamp != g["first"])]
        starters = g[(g.timestamp == g["first"]) & (g.timestamp != g["last"])]
        for _, e in enders.iterrows():
            d = np.hypot(starters.x - e.x, starters.y - e.y)
            if (d <= schema.SUB_OVERLAP_TOLERANCE_M).any():
                allowed.add(key)
                break
    return allowed


def check_presence(rep: Report, meta: dict, tracking: pd.DataFrame, fps: float) -> None:
    sec = "players per frame"
    counts = tracking.groupby(["period", "timestamp", "team_id"], observed=True).size()
    for team in meta["tracked_team_ids"]:
        c = counts.xs(team, level="team_id") if team in counts.index.get_level_values("team_id") else pd.Series(dtype=int)
        if c.empty:
            rep.add(sec, "FAIL", f"{team}: has tracking rows", "none")
            continue
        dist = c.value_counts().sort_index()
        rep.metrics.setdefault("min_per_team", []).append(int(c.min()))
        detail = ", ".join(f"{k}: {v / len(c):.1%}" for k, v in dist.items())
        over = c[c > MAX_PER_TEAM]
        allowed = substitution_overlaps(tracking, team, over)
        n_bad = len(over) - len(allowed)
        if allowed:
            detail += f"; {len(allowed)} frames with {MAX_PER_TEAM + 1} allowed (substitution-boundary overlap)"
        rep.ok(n_bad == 0, sec, f"{team}: ≤ {MAX_PER_TEAM} per frame ({MAX_PER_TEAM + 1} only at a substitution boundary)",
               detail + (f"; {n_bad} frames over the limit" if n_bad else ""))
        rep.ok(c.min() >= MIN_PER_TEAM, sec, f"{team}: ≥ {MIN_PER_TEAM} per frame", f"min {c.min()}", bad="WARN")
    all_frames = tracking.groupby("period").timestamp.nunique().sum()
    total = counts.groupby(level=["period", "timestamp"]).sum()
    rep.metrics["frames"] = int(all_frames)
    rep.metrics["share_full"] = float((total == MAX_PER_TEAM * len(meta["tracked_team_ids"])).mean())
    rep.metrics["players_per_frame"] = ", ".join(f"{k}: {v / len(total):.1%}" for k, v in total.value_counts().sort_index(ascending=False).items())
    frames_with_team = counts.groupby(level=["period", "timestamp"]).size()
    missing_team = int((frames_with_team < len(meta["tracked_team_ids"])).sum())
    rep.ok(missing_team == 0, sec, "every frame has every tracked team",
           f"{missing_team} of {all_frames:,} frames lack a team", bad="WARN")

    sec = "duplicates / missing"
    dup = int(tracking.duplicated(["period", "timestamp", "player_id"]).sum())
    rep.ok(dup == 0, sec, "no duplicate (period, timestamp, player_id)", f"{dup} duplicates")
    nan = int(tracking[["x", "y"]].isna().any(axis=1).sum())
    rep.ok(nan == 0, sec, "no NaN positions (missing = no row)", f"{nan} rows")
    # gaps inside each player's on-pitch span
    span = tracking.groupby(["player_id", "period"], observed=True).timestamp.agg(["min", "max", "size"])
    expected = np.round((span["max"] - span["min"]) * fps).astype(int) + 1
    missing = (expected - span["size"]).clip(lower=0)
    rep.ok(missing.sum() == 0, sec, "no gaps inside players' on-pitch spans",
           f"{int(missing.sum()):,} player-frames missing across {int((missing > 0).sum())} player-periods "
           "(includes players who left and came back)", bad="WARN")


def check_bounds_jumps(rep: Report, meta: dict, tracking: pd.DataFrame, steps: pd.DataFrame) -> None:
    sec = "bounds / jumps"
    hl, hw = (meta.get("pitch_length_m") or 105.0) / 2, (meta.get("pitch_width_m") or 68.0) / 2
    out = (tracking.x.abs() > hl + OUTSIDE_MARGIN_M) | (tracking.y.abs() > hw + OUTSIDE_MARGIN_M)
    rep.ok(out.mean() <= OUTSIDE_WARN_FRAC, sec, f"players within pitch + {OUTSIDE_MARGIN_M:g} m",
           f"{out.mean():.3%} of rows outside", bad="WARN")
    far = (tracking.x.abs() > hl + FAR_OUTSIDE_M) | (tracking.y.abs() > hw + FAR_OUTSIDE_M)
    rep.ok(not far.any(), sec, f"no player beyond pitch + {FAR_OUTSIDE_M:g} m", f"{int(far.sum())} rows")
    if len(steps):
        bad = steps.implied > PLAYER_MAX_SPEED
        frac = float(bad.mean())
        rep.metrics["player_jumps"] = int(bad.sum())
        rep.metrics["player_jump_max"] = float(steps.implied[bad].max()) if bad.any() else 0.0
        status = "FAIL" if frac > JUMP_FAIL_FRAC else "WARN" if frac > JUMP_WARN_FRAC else "PASS"
        rep.add(sec, status, f"player jumps > {PLAYER_MAX_SPEED:g} m/s between frames",
                f"{int(bad.sum())} of {len(steps):,} steps ({frac:.4%}); "
                f"max implied {steps.implied.max():.1f} m/s")
        tele = steps.implied > TELEPORT_SPEED
        rep.metrics["player_teleports"] = int(tele.sum())
        rep.ok(not tele.any(), sec, f"no player teleports > {TELEPORT_SPEED:g} m/s (resets / identity swaps)",
               f"{int(tele.sum())} steps, {steps.player_id[tele].nunique()} players", bad="WARN")


def check_ball(rep: Report, meta: dict, ball: pd.DataFrame, tracking: pd.DataFrame, fps: float) -> None:
    sec = "ball"
    dup = int(ball.duplicated(["period", "timestamp"]).sum())
    rep.ok(dup == 0, sec, "no duplicate ball timestamps", f"{dup}")
    rep.ok(not ball[["x", "y"]].isna().any(axis=None), sec, "no NaN ball positions")
    rep.ok((ball.game_id == meta["game_id"]).all(), sec, "ball game_id = metadata game_id")
    frames = tracking[["period", "timestamp"]].drop_duplicates()
    covered = frames.merge(ball[["period", "timestamp"]], how="left", indicator=True)["_merge"].eq("both").mean()
    rep.ok(covered >= 0.9, sec, "ball present in tracking frames", f"{covered:.1%} of frames", bad="WARN")
    if "in_play" in ball:
        ip = ball.in_play.dropna().astype(str).str.lower().eq("true")
        rep.add(sec, "PASS", "in_play share", f"{ip.mean():.1%} of rows with a value; "
                f"{int(ball.in_play.isna().sum())} rows without (allowed)")
    if "z" in ball:
        z = ball.z.dropna()
        rep.ok(z.empty or (z.min() >= -0.5 and z.max() < 60), sec, "ball height plausible",
               f"z {z.min():.2f}..{z.max():.2f} m" if len(z) else "no z")
    if "possession_team_id" in ball:
        teams = {meta["home_team_id"], meta["away_team_id"]}
        vals = set(ball.possession_team_id.dropna().unique())
        rep.ok(vals <= teams, sec, "possession_team_id ∈ {home, away}")
        rep.add(sec, "PASS", "possession coverage", f"{ball.possession_team_id.notna().mean():.1%} of ball rows")
    b = ball.sort_values(["period", "timestamp"])
    same = b.period.values[1:] == b.period.values[:-1]
    one = same & np.isclose(np.diff(b.timestamp.values), 1 / fps, rtol=0.05)
    v = np.hypot(np.diff(b.x.values), np.diff(b.y.values))[one] * fps
    if len(v):
        jump = v > BALL_MAX_SPEED
        if "in_play" in b and b.in_play.notna().any():
            # a step counts as in play only if the ball is in play at both ends
            ip = b.in_play.astype("object").where(b.in_play.notna(), False).astype(str).str.lower().eq("true").values
            live = (ip[1:] & ip[:-1])[one]
            n_live, n_dead = int((jump & live).sum()), int((jump & ~live).sum())
            rep.metrics["ball_jumps_live"], rep.metrics["ball_jumps_dead"] = n_live, n_dead
            rep.ok(n_live / max(int(live.sum()), 1) <= JUMP_WARN_FRAC * 10, sec,
                   f"ball jumps > {BALL_MAX_SPEED:g} m/s while in play",
                   f"{n_live} of {int(live.sum()):,} in-play steps; max {v[live].max():.1f} m/s"
                   if live.any() else "no in-play steps", bad="WARN")
            rep.add(sec, "PASS", "ball jumps while dead (info: resets, new balls)",
                    f"{n_dead}; max {v[~live].max():.1f} m/s" if (~live).any() else "0")
        else:
            # no in-play information at all: one unsplit count, same WARN threshold
            n = int(jump.sum())
            rep.metrics["ball_jumps_live"], rep.metrics["ball_jumps_dead"] = f"{n} (unsplit)", "–"
            rep.ok(n / len(v) <= JUMP_WARN_FRAC * 10, sec,
                   f"ball jumps > {BALL_MAX_SPEED:g} m/s (in-play unknown, not split)",
                   f"{n} of {len(v):,} steps; max {v.max():.1f} m/s", bad="WARN")
    if "speed" in ball and len(v):
        sp = b.speed.values[1:][one]
        moving = v > 2
        ratio = float(np.median(sp[moving] / v[moving])) if moving.any() else float("nan")
        rep.ok(SPEED_RATIO_OK[0] <= ratio <= SPEED_RATIO_OK[1], sec, "ball speed is m/s",
               f"median provided/implied = {ratio:.3f}")


def check_events(rep: Report, meta: dict, events: pd.DataFrame, players: pd.DataFrame,
                 tracking: pd.DataFrame, ball: pd.DataFrame | None, fps: float) -> None:
    sec = "events"
    teams = {meta["home_team_id"], meta["away_team_id"]}
    rep.ok(events.event_type.astype(str).str.fullmatch(r"[a-z0-9_]+").all(), sec, "event_type is snake_case")
    rep.ok(set(events.team_id.dropna()) <= teams, sec, "event team_id ∈ {home, away}")
    unknown = set(events.player_id.dropna()) - set(players.player_id)
    rep.ok(not unknown, sec, "event players are in players.csv",
           f"{len(unknown)} not (e.g. unused substitutes)", bad="WARN")
    rng = tracking.groupby("period").timestamp.max()
    per = events.period.map(rng)
    outside = (events.timestamp < -EVENT_TIME_SLACK_S) | (events.timestamp > per + EVENT_TIME_SLACK_S) | per.isna()
    rep.ok(not outside.any(), sec, f"event times within periods ± {EVENT_TIME_SLACK_S:g} s",
           f"{int(outside.sum())} outside", bad="WARN")
    neg = events[events.timestamp < 0]
    rep.metrics["events"] = len(events)
    rep.metrics["deletes"] = int((events.event_type == "delete").sum())
    rep.metrics["events_before_start"] = len(neg)
    rep.add(sec, "PASS", "events before period start (kept, not clamped)",
            f"{len(neg)}; earliest {neg.timestamp.min():.2f} s" if len(neg) else "0")
    if {"x", "y"} <= set(events.columns):
        hl, hw = (meta.get("pitch_length_m") or 105.0) / 2, (meta.get("pitch_width_m") or 68.0) / 2
        xy = events.dropna(subset=["x", "y"])
        bad = (xy.x.abs() > hl + 1) | (xy.y.abs() > hw + 1)
        rep.ok(not bad.any(), sec, "event x/y on the pitch (centre origin)", f"{int(bad.sum())} outside",
               bad="WARN")
    if "frame" in events and "frame" in tracking:
        ef = events.dropna(subset=["frame"])
        if len(ef):
            # tracking frames, not ball rows: an event can happen while the ball is untracked
            frames = tracking[["period", "frame", "timestamp"]].drop_duplicates(["period", "frame"])
            m = ef.merge(frames, on=["period", "frame"], suffixes=("", "_trk"))
            rep.ok(len(m) == len(ef), sec, "event frames exist in tracking", f"{len(m)} of {len(ef)}")
            if len(m):
                d = (m.timestamp - m.timestamp_trk).abs()
                rep.metrics["event_frame_n"] = len(m)
                rep.metrics["event_offset"] = f"{d.median():.2f} / {d.max():.2f}"
                rep.add(sec, "PASS", "event timestamp vs its frame (timing accuracy, info)",
                        f"median {d.median():.2f} s, max {d.max():.2f} s over {len(m)} events")


def check_possession(rep: Report, meta: dict, pos: pd.DataFrame) -> None:
    sec = "possession"
    teams = {meta["home_team_id"], meta["away_team_id"]}
    rep.ok(set(pos.team_id) <= teams, sec, "team_id ∈ {home, away}")
    rep.ok((pos.end_time > pos.start_time).all(), sec, "end_time > start_time")
    overlap = 0
    for _, g in pos.sort_values(["period", "start_time"]).groupby("period"):
        overlap += int((g.start_time.values[1:] < g.end_time.values[:-1] - 1e-9).sum())
    rep.ok(overlap == 0, sec, "spells don't overlap", f"{overlap} overlaps")
    if "source" in pos:
        rep.ok(set(pos.source.dropna()) <= schema.POSSESSION_SOURCES, sec, "source values allowed")


def check_frozen_time(rep: Report, detected: pd.DataFrame, tracking: pd.DataFrame, fps: float) -> None:
    """Info: share of tracked player-time spent in frozen stretches (identical position ≥ 1 s)."""
    frozen = detected[detected.anomaly_type == "frozen_position"]
    frozen_rows = int((np.round(frozen.duration_s * fps) + 1).sum())  # rows covered, both ends included
    share = frozen_rows / len(tracking) if len(tracking) else 0.0
    rep.metrics["frozen_time_pct"] = 100 * share
    rep.add("bounds / jumps", "PASS", "frozen player-time (info)",
            f"{share:.2%} of tracked player-time ({frozen_rows / fps / 60:.1f} of {len(tracking) / fps / 60:.0f} "
            f"player-minutes) in {len(frozen)} stretches of identical position ≥ {schema.ANOMALY_FROZEN_MIN_S:g} s")


def check_anomalies(rep: Report, anomalies: pd.DataFrame, detected: pd.DataFrame, players: pd.DataFrame) -> None:
    sec = "anomalies"
    rep.ok(set(anomalies.anomaly_type) <= schema.ANOMALY_TYPES, sec, "anomaly_type values allowed")
    if "source" in anomalies:
        rep.ok(set(anomalies.source.dropna()) <= {"derived"}, sec, "source = derived")
    rep.ok(set(anomalies.player_id) <= set(players.player_id), sec, "anomaly players are in players.csv")
    rep.ok((anomalies.end_time >= anomalies.start_time).all(), sec, "end_time ≥ start_time")
    expected = anomaly_detection.summary(detected)
    found = anomaly_detection.summary(anomalies)
    rep.metrics.update({f"anomalies_{k}": v for k, v in found.items()})
    rep.ok(found == expected, sec, "anomalies.csv matches tracking (recomputed)",
           f"file {found} vs recomputed {expected}")


# ---------------------------------------------------------------- per game

def validate_game(game_dir: Path, dataset: str) -> tuple[Report, pd.DataFrame | None]:
    rep = Report(game_dir.name)
    for f in schema.REQUIRED_FILES:
        rep.ok((game_dir / f).exists(), "schema: files", f"`{f}` exists")
    present_opt = [f for f in schema.OPTIONAL_FILES if (game_dir / f).exists()]
    rep.add("schema: files", "PASS", "optional files", ", ".join(present_opt) or "none")
    if rep.worst() == "FAIL":
        return rep, None
    meta = check_metadata(rep, game_dir, dataset)
    if meta is None or any(k not in meta for k in schema.METADATA["required"]):
        return rep, None
    fps = float(meta["tracking_fps_original"])

    tables = {"players.csv": read_table(game_dir / "players.csv"),
              "tracking.parquet": read_table(game_dir / "tracking.parquet")}
    for f in present_opt:
        tables[f] = read_table(game_dir / f)
    for name, df in tables.items():
        check_table_schema(rep, name, df)
    if any(r[1] == "FAIL" and r[2] == "required columns present" for r in rep.rows):
        return rep, None

    players, tracking = tables["players.csv"], tables["tracking.parquet"]
    rep.metrics.update(tracking_rows=len(tracking), players=len(players),
                       minutes=round(float(tracking.groupby("period").timestamp.max().sum()) / 60, 1),
                       teams=f"{meta.get('home_team', '?')} – {meta.get('away_team', '?')}")
    check_ids(rep, meta, players, tracking, dataset)
    steps = player_steps(tracking, fps)
    check_units_orientation(rep, meta, tracking, steps)
    check_time(rep, meta, tracking, fps)
    check_presence(rep, meta, tracking, fps)
    check_bounds_jumps(rep, meta, tracking, steps)
    detected = anomaly_detection.detect(tracking, fps)
    check_frozen_time(rep, detected, tracking, fps)
    ball = tables.get("ball.parquet")
    if ball is not None:
        check_ball(rep, meta, ball, tracking, fps)
    if "events.csv" in tables:
        check_events(rep, meta, tables["events.csv"], players, tracking, ball, fps)
    if "possession.csv" in tables:
        check_possession(rep, meta, tables["possession.csv"])
    if "anomalies.csv" in tables:
        check_anomalies(rep, tables["anomalies.csv"], detected, players)
    roster = players.assign(game_id=meta["game_id"],
                            team_name=players.team_id.map({meta["home_team_id"]: meta.get("home_team"),
                                                           meta["away_team_id"]: meta.get("away_team")}))
    return rep, roster


def check_across_games(rosters: list[pd.DataFrame]) -> Report:
    rep = Report("across games")
    if len(rosters) < 2:
        rep.add("ids across games", "PASS", "cross-game ID stability", "only one game validated")
        return rep
    r = pd.concat(rosters)
    if "name" in r:
        n = r.groupby("player_id").name.nunique()
        rep.ok((n <= 1).all(), "ids across games", "a player_id has one name in every game",
               f"{int((n > 1).sum())} player_ids with several names", bad="WARN")
    t = r.groupby("team_id").team_name.nunique()
    rep.ok((t <= 1).all(), "ids across games", "a team_id has one team name in every game",
           f"{int((t > 1).sum())} team_ids with several names")
    rep.add("ids across games", "PASS", "players seen in several games",
            f"{int((r.groupby('player_id').game_id.nunique() > 1).sum())}")
    return rep


def render(dataset: str, reports: list[Report]) -> str:
    lines = [f"# Validation report: `{dataset}`", "",
             "Generated by `scripts/validate_dataset.py` against `docs/DATA_FORMAT.md` "
             "(via `src/schema.py`). Rows are PASS, WARN (review) or FAIL.", "",
             "| Game | Result | FAIL | WARN | PASS |", "|---|---|---|---|---|"]
    for r in reports:
        c = pd.Series([row[1] for row in r.rows]).value_counts()
        lines.append(f"| {r.game} | **{r.worst()}** | {c.get('FAIL', 0)} | {c.get('WARN', 0)} | {c.get('PASS', 0)} |")
    games = [r for r in reports if r.metrics]
    if games:
        lines += ["", "## Summary across games", "",
                  "| Game | Teams | Min | Player rows | Players | Players per frame (share of frames) "
                  "| Min per team | Player jumps > 12 m/s (max) | of which > 50 m/s | Frozen ≥ 1 s | Frozen player-time | Ball jumps live / dead | Events (delete) "
                  "| Before start | Event vs frame offset s, median / max (n) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in games:
            m = r.metrics
            lines.append(
                f"| {r.game} | {m.get('teams', '')} | {m.get('minutes', '')} | {m.get('tracking_rows', 0):,} "
                f"| {m.get('players', '')} | {m.get('players_per_frame', '')} | {min(m.get('min_per_team', [0]))} "
                f"| {m.get('player_jumps', '')} ({m.get('player_jump_max', 0):.1f}) "
                f"| {m.get('player_teleports', '')} | {m.get('anomalies_frozen_position', '–')} "
                f"| {m.get('frozen_time_pct', float('nan')):.2f}% "
                f"| {m.get('ball_jumps_live', '')} / {m.get('ball_jumps_dead', '')} "
                f"| {m.get('events', '')} ({m.get('deletes', '')}) | {m.get('events_before_start', '')} "
                f"| {m.get('event_offset', '–')} ({m.get('event_frame_n', 0)}) |")
    for r in reports:
        lines += ["", f"## {r.game}", "", "| Section | Status | Check | Detail |", "|---|---|---|---|"]
        for sec, status, check, detail in sorted(r.rows, key=lambda x: STATUS_ORDER[x[1]]):
            mark = {"FAIL": "❌ FAIL", "WARN": "⚠️ WARN", "PASS": "PASS"}[status]
            lines.append(f"| {sec} | {mark} | {check} | {str(detail).replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, help="folder name under data/standardized/")
    ap.add_argument("--game", action="append", help="game_id folder (repeatable); default: all")
    ap.add_argument("--out", type=Path, help="report path (default: data/standardized/<dataset>/validation_report.md)")
    args = ap.parse_args()
    root = STD_ROOT / args.dataset
    games = args.game or sorted(p.name for p in root.iterdir() if p.is_dir())
    if not games:
        print(f"no games under {root}", file=sys.stderr)
        return 1
    reports, rosters = [], []
    for g in games:
        rep, roster = validate_game(root / g, args.dataset)
        reports.append(rep)
        if roster is not None:
            rosters.append(roster)
        c = pd.Series([row[1] for row in rep.rows]).value_counts().to_dict()
        print(f"{g}: {rep.worst()}  {c}", flush=True)
        for sec, status, check, detail in rep.rows:
            if status != "PASS":
                print(f"   {status:4} [{sec}] {check}: {detail}")
    reports.append(check_across_games(rosters))
    out = args.out or root / "validation_report.md"
    out.write_text(render(args.dataset, reports), encoding="utf-8")
    print(f"report: {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    return 1 if any(r.worst() == "FAIL" for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
