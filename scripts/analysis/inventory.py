"""Step 1 of the feasibility audit: one inventory row per standardized match.

    .venv/bin/python scripts/analysis/inventory.py

Read-only. Prints a markdown table plus totals (all 11; IDSSE only). License/tier
and y-axis status are copied from docs/datasets/*.md (cited in the report), not
computed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import describe, frame_index, game_dirs, load_game, per_frame_arrays, save  # noqa: E402

# From docs/datasets/<dataset>.md (Access/license, Tier and Status/y-axis lines).
DOC_INFO = {
    "idsse": ("Tier 1; CC BY 4.0 (cite Bassek et al. 2025)",
              "verified independently (throw-in Side), tests/test_idsse_y_axis.py"),
    "metrica": ("tier not assigned; LICENSE UNCONFIRMED (none stated; do not redistribute)",
                "verified (Game 3 position labels, substitutes' touchline, event-player distance), "
                "tests/test_metrica_y_axis.py"),
    "wcsf_groningen": ("Tier 2; INTERNAL-ONLY (no LICENSE file; owner says MIT in issue #5)",
                       "global sign UNCONFIRMED (relative handedness proven), tests/test_wcsf_groningen_y_axis.py"),
}


def substitutions(t: pd.DataFrame, fps: float) -> tuple[int, int]:
    """(players entering after P1 frame 0, players leaving before the end of the last period),
    from tracking alone."""
    t = t.assign(fi=frame_index(t.timestamp, fps))
    first = t.sort_values(["period", "fi"]).groupby("player_id").first()
    last = t.sort_values(["period", "fi"]).groupby("player_id").last()
    pmax = t.period.max()
    end_fi = t[t.period == pmax].fi.max()
    entered = int(((first.period > 1) | (first.fi > 0)).sum())
    left = int(((last.period < pmax) | (last.fi < end_fi)).sum())
    return entered, left


def row(gdir: Path) -> dict:
    g = load_game(gdir, tracking_cols=["period", "timestamp", "player_id", "team_id", "quality_flag"])
    m, t, b = g["meta"], g["tracking"], g["ball"]
    fps = float(m["tracking_fps_original"])
    arr = per_frame_arrays(g)
    n_grid = sum(len(a["ball"]) for a in arr.values())
    n_distinct = int(t[["period", "timestamp"]].drop_duplicates().shape[0])
    n22 = np.concatenate([a["n_home"] + a["n_away"] for a in arr.values()])
    ip = np.concatenate([a["in_play"] for a in arr.values()])
    ball_present = np.concatenate([a["ball"] for a in arr.values()])
    if (ip >= 0).any():
        inplay_min = (ip == 1).sum() / fps / 60
        inplay_basis = "ball.in_play"
    else:
        inplay_min = ball_present.sum() / fps / 60
        inplay_basis = "PROXY: ball-tracked frames (in_play null)"
    qf = t.quality_flag.fillna("<empty>").value_counts(normalize=True)
    an = g["anomalies"]
    ev = g["events"]
    pos = g["possession"]
    entered, left = substitutions(t, fps)
    starting = g["players"].starting
    ds = g["dataset"]
    return {
        "game_id": g["game_id"], "dataset": ds, "license_tier": DOC_INFO[ds][0], "fps": fps,
        "grid_frames": n_grid, "frames_with_rows": n_distinct, "grid_frames_missing": n_grid - n_distinct,
        "duration_min": n_grid / fps / 60, "inplay_min": round(inplay_min, 1), "inplay_basis": inplay_basis,
        "periods": ",".join(str(p) for p in sorted(t.period.unique())),
        "ball_frame_share": ball_present.mean(),
        "ball_z_share": (b.z.notna().mean() if b is not None else np.nan),
        "ball_inplay_nonnull_share": (b.in_play.notna().mean() if b is not None else np.nan),
        "events": (len(ev) if ev is not None else 0),
        "possession_spells": (len(pos) if pos is not None else 0),
        "ball_possession_share": ((b.possession_team_id.notna().mean())
                                  if b is not None and "possession_team_id" in b else 0.0),
        "qf_measured": qf.get("measured", 0.0), "qf_estimated": qf.get("estimated", 0.0),
        "qf_interpolated": qf.get("interpolated", 0.0), "qf_empty": qf.get("<empty>", 0.0),
        "anom_jumps": int((an.anomaly_type == "position_jump").sum()) if an is not None else 0,
        "anom_frozen": int((an.anomaly_type == "frozen_position").sum()) if an is not None else 0,
        "frames_lt22": int((n22 < 22).sum()), "frames_lt22_share": (n22 < 22).mean(),
        "frames_gt22": int((n22 > 22).sum()),
        "players_entered_midmatch": entered, "players_left_early": left,
        "players_starting_false": int((starting == False).sum()),  # noqa: E712
        "players_starting_unknown": int(starting.isna().sum()),
        "pitch_m": f"{m.get('pitch_length_m')} x {m.get('pitch_width_m')}",
        "y_axis": DOC_INFO[ds][1],
    }


def main() -> None:
    rows = pd.DataFrame([row(d) for d in game_dirs()])
    save(rows, "inventory.csv")
    pd.set_option("display.width", 250)
    show = rows.drop(columns=["license_tier", "y_axis"])
    with pd.option_context("display.max_columns", None, "display.float_format", "{:.4f}".format):
        print(show.T.to_string())
    for label, sel in (("ALL 11", rows), ("IDSSE ONLY", rows[rows.dataset == "idsse"])):
        print(f"\n== totals {label}: games {len(sel)}, grid frames {sel.grid_frames.sum():,}, "
              f"duration {sel.duration_min.sum():.1f} min, in-play {sel.inplay_min.sum():.1f} min "
              f"(of which proxy {sel[sel.inplay_basis.str.startswith('PROXY')].inplay_min.sum():.1f}), "
              f"events {sel.events.sum():,}, jumps {sel.anom_jumps.sum()}, frozen {sel.anom_frozen.sum()}, "
              f"frames<22 {sel.frames_lt22.sum():,}, subs-entered {sel.players_entered_midmatch.sum()}")
    print("\nlicense / y-axis (from docs/datasets/*.md):")
    for ds, (lic, y) in DOC_INFO.items():
        print(f"  {ds}: {lic} | y: {y}")


if __name__ == "__main__":
    main()
