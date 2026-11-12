"""Convert the WCSF 2023 Solution Room (Groningen) match into the standardized game format.

    python src/converters/wcsf_groningen.py

Output: ``data/standardized/wcsf_groningen/wcsf_groningen_match1/`` with metadata.json,
players.csv, tracking.parquet, ball.parquet, possession.csv and anomalies.csv (derived
by src/anomalies.py; tracking is not modified). No events exist in the source. Raw files
are parsed by ``src/loaders/wcsf_groningen.py``. Findings and the approved decisions are
in docs/datasets/wcsf_groningen.md.

Conversion rules (decisions approved 2026-11-11):
  * De-mirroring. The source gives every team in its own frame (own goal at -x in both
    halves; away = home rotated by 180 degrees). The stadium frame is the home frame of
    period 1: P1 home (x, y), P1 away (-x, -y), P2 home (-x, -y), P2 away (x, y). The
    ball comes from starters' rows of the home team and is rotated like the home team.
    home_attacks_positive_x: P1 true, P2 false (by construction). The converter stops
    if the ball relation between the teams or the goalkeeper / kick-off sides disagree.
  * y sign: taken as delivered. UNCONFIRMED: consistent handedness of the four
    team/period frames is proven; the global sign rests on one weak test.
  * Clock: timestamp = (timestamp_ms - period's first timestamp_ms) / 1000; frame =
    timestamp_ms / 100 (the source's match-continuous clock at 10 Hz).
    kickoff_offset_s = 0.0, period_start_basis = first_tracked_frame.
  * quality_flag: rows at a multiple of 200 ms after the player's first frame are
    original 25 Hz samples (measured); the others are the source's linear midpoints
    (interpolated). Ball: the same on the match clock. Checked against the 1 cm grid.
  * Substitution overlaps: on a frame where a team has 12 players, the row that breaks
    its own player's continuity (larger deviation from linear extrapolation of that
    player's two neighbouring rows) is dropped; within 1 cm of each other, the
    outgoing player's last row. Listed in notes.
  * speed / acceleration: the source's values, after confirming speed is m/s against
    position differences (it is the trailing 1 s mean of 10 Hz step speeds).
  * in_play = AliveFlag; possession_team_id = PossessionFlag on live frames, carried
    forward over dead-ball frames (the source's dead-ball value is a default). Flags
    are taken from starters' rows (substitutes' flags lead by one frame).
  * IDs game-scoped (id_scope game). starting = on the pitch at P1's first frame.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src import anomalies as anomaly_detection  # noqa: E402
from src import schema  # noqa: E402
from src.loaders import wcsf_groningen as loader  # noqa: E402

DATASET = "wcsf_groningen"
GAME_ID = f"{DATASET}_match1"
SOURCE_GAME_ID = "match1"
OUT_ROOT = REPO_ROOT / "data" / "standardized" / DATASET
FPS = 10.0
CAPTURE_FPS = 25.0
STEP_MS = 100
RAW_STEP_MS = 200  # common multiple of the 40 ms (25 Hz) and 100 ms (10 Hz) grids
HOME_ID, AWAY_ID = f"{GAME_ID}_home", f"{GAME_ID}_away"
SIDE = {1: "home", 2: "away"}
TEAM = {1: HOME_ID, 2: AWAY_ID}
SOURCE_URL = ("https://github.com/MatKempeGroningen/WCSF_SolutionRoom "
              "(archive of main, commit 1c9ba798f98a9fffb16081a5d3965774d4e5662c)")
TIE_M = 0.01  # continuity deviations within 1 cm count as equal


class ConversionError(RuntimeError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConversionError(msg)


def on_grid(v: np.ndarray, step_m: float) -> np.ndarray:
    q = v / step_m
    return np.isclose(q, np.round(q), atol=1e-6)


# ------------------------------------------------------------------ checks on raw

def check_raw(raw: pd.DataFrame) -> dict[int, int]:
    """Structure checks; returns each period's first timestamp_ms."""
    first = {}
    for period, g in raw.groupby("period"):
        ts = np.sort(g.timestamp_ms.unique())
        check(np.all(np.diff(ts) == STEP_MS), f"period {period}: frame spacing is not exactly {STEP_MS} ms")
        check(not g.duplicated(["timestamp_ms", "player_id"]).any(), f"period {period}: duplicate rows")
        first[int(period)] = int(ts[0])
    check((raw.groupby("player_id").group_id.nunique() == 1).all(), "a player appears in both teams")
    # the mirroring: away ball = home ball rotated by 180 degrees, on every frame
    b = raw.groupby(["period", "timestamp_ms", "group_id"])[["x_ball", "y_ball"]].agg(["first", "nunique"])
    check((b.xs("nunique", axis=1, level=1) == 1).all().all(), "ball differs within a team on a frame")
    b = b.xs("first", axis=1, level=1).unstack("group_id")
    check(np.allclose(b[("x_ball", 2)], -b[("x_ball", 1)], atol=1e-9) and
          np.allclose(b[("y_ball", 2)], -b[("y_ball", 1)], atol=1e-9),
          "away ball is not the home ball rotated by 180 degrees: mirroring assumption broken")
    return first


def check_speed_units(raw: pd.DataFrame) -> str:
    """speed must be m/s: compare with the trailing 1 s mean of step speeds from positions."""
    d = raw.sort_values(["player_id", "period", "timestamp_ms"])
    g = d.groupby(["player_id", "period"])
    step = np.hypot(g.x.diff(), g.y.diff()) * FPS
    trailing = step.groupby([d.player_id, d.period]).transform(lambda s: s.rolling(10, min_periods=10).mean())
    m = trailing.notna()
    err = (d.speed[m] - trailing[m]).abs()
    ratio = float(np.median(d.speed[m][trailing[m] > 0.5] / trailing[m][trailing[m] > 0.5]))
    check(abs(ratio - 1) < 0.01 and err.median() < 1e-3,
          f"speed is not m/s as the trailing 1 s mean of position steps (median ratio {ratio:.3f}); "
          "check the unit before converting")
    # acceleration = speed(t) - speed(t - 1 s)
    acc = d.speed - g.speed.shift(10)
    ma = acc.notna()
    check((d.acceleration[ma] - acc[ma]).abs().median() < 1e-6, "acceleration is not speed(t) - speed(t - 1 s)")
    return (f"speed confirmed as m/s: it equals the trailing mean of the last 10 step speeds computed from "
            f"positions (median |difference| {err.median():.1e} m/s, median ratio {ratio:.4f} over {int(m.sum()):,} rows)")


# ------------------------------------------------------------------ building blocks

def quality(raw: pd.DataFrame) -> tuple[pd.Series, dict]:
    """measured on original 25 Hz samples, interpolated on the source's midpoints."""
    anchor = raw.groupby("player_id").timestamp_ms.transform("min")
    measured = (raw.timestamp_ms - anchor) % RAW_STEP_MS == 0
    cm = on_grid(raw.x.to_numpy(np.float32).astype(float), 0.01) & on_grid(raw.y.to_numpy(np.float32).astype(float), 0.01)
    half = on_grid(np.round(raw.x.to_numpy(), 3), 0.005) & on_grid(np.round(raw.y.to_numpy(), 3), 0.005)
    facts = {"measured_rows": int(measured.sum()), "interpolated_rows": int((~measured).sum()),
             "measured_on_1cm": float(cm[measured].mean()), "interpolated_on_1cm": float(cm[~measured].mean()),
             "measured_off_1cm": int((~cm[measured]).sum()), "all_on_half_cm": float(half.mean())}
    check(facts["measured_on_1cm"] > 0.999 and facts["interpolated_on_1cm"] < 0.4 and facts["all_on_half_cm"] > 0.9999,
          f"the 25 Hz grid / midpoint pattern does not hold: {facts}")
    return measured.map({True: "measured", False: "interpolated"}), facts


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    rot = ((raw.period == 1) & (raw.group_id == 2)) | ((raw.period == 2) & (raw.group_id == 1))
    s = np.where(rot, -1.0, 1.0)
    out = raw.copy()
    out["x"] = np.round(raw.x.to_numpy() * s, 3) + 0.0
    out["y"] = np.round(raw.y.to_numpy() * s, 3) + 0.0
    return out


def drop_overlaps(t: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """One row per 12-player frame, by the continuity rule (see module docstring)."""
    per = t.groupby(["period", "timestamp_ms", "group_id"]).size()
    span = t.groupby("player_id").timestamp_ms.agg(["min", "max"])
    pos = t.set_index(["player_id", "timestamp_ms"])[["x", "y"]]
    p = lambda pid, ts: pos.loc[(pid, ts)].to_numpy(float)  # noqa: E731
    dropped, drop_idx = [], []
    for (period, ts, gid), n in per[per > 11].items():
        check(n == 12, f"{n} players in one team at {ts} ms")
        g = t[(t.period == period) & (t.timestamp_ms == ts) & (t.group_id == gid)]
        enders = [q for q in g.player_id if span.at[q, "max"] == ts and span.at[q, "min"] != ts]
        starters = [q for q in g.player_id if span.at[q, "min"] == ts and span.at[q, "max"] != ts]
        check(len(enders) == 1 and len(starters) == 1, f"12 players at {ts} ms without one clear substitution")
        e, s = enders[0], starters[0]
        dev_e = float(np.linalg.norm(p(e, ts) - (2 * p(e, ts - STEP_MS) - p(e, ts - 2 * STEP_MS))))
        dev_s = float(np.linalg.norm(p(s, ts) - (2 * p(s, ts + STEP_MS) - p(s, ts + 2 * STEP_MS))))
        victim = s if dev_s - dev_e > TIE_M else e
        dropped.append({"period": int(period), "frame": int(ts // STEP_MS), "timestamp_ms": int(ts),
                        "team": SIDE[int(gid)], "outgoing": int(e), "incoming": int(s),
                        "distance_m": round(float(np.linalg.norm(p(e, ts) - p(s, ts))), 3),
                        "dev_outgoing_m": round(dev_e, 3), "dev_incoming_m": round(dev_s, 3),
                        "dropped": int(victim), "dropped_role": "outgoing (last row)" if victim == e else "incoming (first row)"})
        drop_idx += list(g.index[g.player_id == victim])
    return t.drop(index=drop_idx), dropped


def frame_flags(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-frame ball and flags from starters' rows (substitutes' flags lead by one frame)."""
    start = raw.groupby("player_id").timestamp_ms.transform("min") == raw.timestamp_ms.min()
    s = raw[start]
    agree = s.groupby(["period", "timestamp_ms"])[["AliveFlag", "PossessionFlag"]].nunique()
    check((agree == 1).all().all(), "starters disagree on AliveFlag / PossessionFlag on some frame")
    home = s[s.group_id == 1].groupby(["period", "timestamp_ms"])[
        ["x_ball", "y_ball", "AliveFlag", "PossessionFlag"]].first().reset_index()
    check(len(home) == raw.groupby(["period", "timestamp_ms"]).ngroups, "a frame without home starters")
    check(set(home.AliveFlag.unique()) <= {0, 1} and set(home.PossessionFlag.unique()) <= {1, 2},
          "unexpected flag values")
    return home


def build_tracking(t: pd.DataFrame, first: dict[int, int], qflag: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({
        "game_id": GAME_ID,
        "period": t.period.astype("int64"),
        "timestamp": np.round((t.timestamp_ms - t.period.map(first)) / 1000.0, 1),
        "player_id": [f"{GAME_ID}_{SIDE[g]}_{p}" for g, p in zip(t.group_id, t.player_id)],
        "team_id": t.group_id.map(TEAM),
        "x": t.x, "y": t.y,
        "speed": t.speed,
        "quality_flag": qflag.loc[t.index],
        "frame": (t.timestamp_ms // STEP_MS).astype("int64"),
        "acceleration": t.acceleration,
    })
    return out.sort_values(list(schema.TRACKING_SORT), kind="stable").reset_index(drop=True)


def build_ball(fr: pd.DataFrame, first: dict[int, int]) -> tuple[pd.DataFrame, dict]:
    s = np.where(fr.period == 2, -1.0, 1.0)  # rotate like the home team
    x = np.round(fr.x_ball.to_numpy() * s, 3) + 0.0
    y = np.round(fr.y_ball.to_numpy() * s, 3) + 0.0
    measured = fr.timestamp_ms % RAW_STEP_MS == 0
    cm = on_grid(fr.x_ball.to_numpy(np.float32).astype(float), 0.01) & on_grid(fr.y_ball.to_numpy(np.float32).astype(float), 0.01)
    check(cm[measured].mean() > 0.999, "ball: original-sample frames are not on the 1 cm grid")
    live = fr.AliveFlag == 1
    poss = fr.PossessionFlag.map({1: HOME_ID, 2: AWAY_ID}).where(live)
    poss = poss.groupby(fr.period).ffill()  # last live possession carried over dead ball
    ball = pd.DataFrame({
        "game_id": GAME_ID, "period": fr.period.astype("int64"),
        "timestamp": np.round((fr.timestamp_ms - fr.period.map(first)) / 1000.0, 1),
        "x": x, "y": y, "z": pd.Series(np.nan, index=fr.index, dtype="float64"),
        "in_play": live.astype(bool),
        "frame": (fr.timestamp_ms // STEP_MS).astype("int64"),
        "possession_team_id": poss.astype(object),
        "quality_flag": np.where(measured, "measured", "interpolated"),
    }).sort_values(["period", "timestamp"]).reset_index(drop=True)
    dead = ~live
    facts = {"dead_frames": int(dead.sum()), "dead_raw_default_2": int((fr.PossessionFlag[dead] == 2).sum()),
             "no_possession_frames": int(ball.possession_team_id.isna().sum()),
             "ball_on_1cm_measured": float(cm[measured].mean())}
    return ball, facts


def build_possession(ball: pd.DataFrame) -> pd.DataFrame:
    """Runs of possession_team_id as [start_time, end_time); frames without a value get no row."""
    rows = []
    for period, g in ball.groupby("period"):
        team = g.possession_team_id.to_numpy(dtype=object)
        t = g.timestamp.to_numpy()
        change = np.r_[True, team[1:] != team[:-1]]
        starts = np.flatnonzero(change)
        ends = np.r_[t[starts[1:]], t[-1] + 1 / FPS]
        for s, end in zip(starts, ends):
            if isinstance(team[s], str):
                rows.append({"period": int(period), "start_time": round(float(t[s]), 3),
                             "end_time": round(float(end), 3), "team_id": team[s], "source": "derived"})
    return pd.DataFrame(rows, columns=schema.columns("possession.csv"))


def build_players(t: pd.DataFrame) -> pd.DataFrame:
    p1_start = t[(t.period == 1) & (t.timestamp_ms == t[t.period == 1].timestamp_ms.min())].player_id
    ps = t[["player_id", "group_id"]].drop_duplicates().sort_values(["group_id", "player_id"])
    return pd.DataFrame({
        "player_id": [f"{GAME_ID}_{SIDE[g]}_{p}" for g, p in zip(ps.group_id, ps.player_id)],
        "team_id": ps.group_id.map(TEAM).to_numpy(),
        "source_player_id": ps.player_id.astype(str).to_numpy(),
        "name": pd.NA, "jersey_number": pd.NA, "position": pd.NA,
        "starting": ps.player_id.isin(set(p1_start)).to_numpy(),
    }, columns=schema.columns("players.csv"))


def check_direction(tracking: pd.DataFrame) -> dict[int, bool]:
    """home_attacks_positive_x per period, from the kick-off frame and the goalkeeper side."""
    dirs = {}
    for period, g in tracking.groupby("period"):
        home = g[g.team_id == HOME_ID]
        k0 = home[home.timestamp == 0.0]
        by_kickoff = k0.x.mean() < 0  # home in the -x half at kick-off -> attacks +x
        gk = home.groupby("player_id").x.mean().sort_values()
        lowest, highest = gk.iloc[0], gk.iloc[-1]
        by_gk = abs(lowest) > abs(highest) and lowest < 0  # goalkeeper deepest, at -x
        check(by_kickoff == by_gk, f"period {period}: kick-off side and goalkeeper side disagree")
        dirs[int(period)] = bool(by_kickoff)
    check(dirs == {1: True, 2: False}, f"unexpected directions {dirs} for the construction P1 home = +x")
    return dirs


def kickoff_facts(ball: pd.DataFrame) -> dict[int, dict]:
    out = {}
    for period, g in ball.groupby("period"):
        g = g.sort_values("timestamp")
        r0, r1 = g.iloc[0], g.iloc[1]
        out[int(period)] = {"dist_m": round(float(np.hypot(r0.x, r0.y)), 2),
                            "speed_ms": round(float(np.hypot(r1.x - r0.x, r1.y - r0.y) * FPS), 1),
                            "in_play": bool(r0.in_play)}
    return out


# ------------------------------------------------------------------ metadata

def build_metadata(first, last, dirs, facts) -> dict:
    q, b, k, a = facts["quality"], facts["ball"], facts["kickoff"], facts["anomalies"]
    tq = facts["tracking_flags"]  # counts in tracking.parquet, i.e. after the overlap drops
    drops = "; ".join(f"P{d['period']} frame {d['frame']} ({d['team']}): {d['outgoing']} -> {d['incoming']} "
                      f"{d['distance_m']} m apart, deviation outgoing {d['dev_outgoing_m']} m / incoming "
                      f"{d['dev_incoming_m']} m; dropped {d['dropped_role']} of source player {d['dropped']}"
                      for d in facts["dropped"])
    notes = [
        "Anonymized single match. Competition: 'an official game of the Dutch Eredivise' according to the repo "
        "owner's reply in GitHub issue #5 (README: 'a professional european football league'); unverified, so the "
        "competition field is left empty. Teams, players and date are not identified.",
        "De-mirrored by us. The source gives each team in its own frame (own goal at -x in both halves; the away "
        "frame is the home frame rotated by 180 degrees, checked on every frame via the ball). Stadium frame = the "
        "home frame of period 1: P1 home (x, y), P1 away (-x, -y), P2 home (-x, -y), P2 away (x, y). "
        "home_attacks_positive_x is therefore true in P1 and false in P2 by construction; the real stadium "
        "orientation is unknown. Teams changing ends at half-time is assumed (the source removed it).",
        "y sign UNCONFIRMED. Proven: all four team/period frames share one handedness (ball rotation between "
        "teams; wide players keep their side across halves; P2 substitutions of both teams on the same touchline). "
        "The global sign of y rests on one weak test: 54.4% of 285 in-play ball flights curl counter-clockwise "
        "(right-footed bias; IDSSE 63%), p = 0.16. y is kept as delivered.",
        f"Tracking delivered at 10 Hz (tracking_fps_original), resampled by the source from 25 Hz optical "
        f"tracking (README). Identified from the data: rows at multiples of 200 ms after a player's first frame "
        f"are original 25 Hz samples on the 1 cm grid ({q['measured_on_1cm']:.4%} of them) -> quality_flag "
        f"measured; the rows in between are linear midpoints of two 25 Hz samples (0.5 cm grid, "
        f"{q['interpolated_on_1cm']:.1%} on the 1 cm grid) -> interpolated. tracking.parquet: "
        f"{tq['measured']:,} measured + {tq['interpolated']:,} interpolated = {tq['measured'] + tq['interpolated']:,} "
        f"rows (source: {q['measured_rows']:,} + {q['interpolated_rows']:,}; the "
        f"{q['measured_rows'] - tq['measured'] + q['interpolated_rows'] - tq['interpolated']} rows dropped at "
        f"substitution overlaps were {q['measured_rows'] - tq['measured']} measured / "
        f"{q['interpolated_rows'] - tq['interpolated']} interpolated). {q['measured_off_1cm']} source measured "
        f"rows are off the 1 cm grid. Ball: the same on the match clock. No position smoothing is detectable.",
        "speed and acceleration are the source's values: speed = trailing mean of the last 10 step speeds at 10 Hz "
        "(1 s window), acceleration = speed(t) - speed(t - 1 s). Both lag the motion by about 0.5 s and are not "
        "comparable with other datasets' speeds. " + facts["speed_check"] + ".",
        f"Clock: the source's timestamp_ms is match-continuous (P2 starts at {first[2]:,} ms, after the half-time "
        f"break). timestamp = (timestamp_ms - first timestamp_ms of the period) / 1000; frame = timestamp_ms / 100. "
        f"Periods last {(last[1] - first[1]) / 1000:.1f} s and {(last[2] - first[2]) / 1000:.1f} s.",
        f"kickoff_offset_s = 0: each period starts at its kick-off. P1: README timestamps are 'since kick-off'; "
        f"ball {k[1]['dist_m']} m from the centre spot on the first frame, moving at {k[1]['speed_ms']} m/s by the "
        f"next. P2: the source gives no kick-off time; AliveFlag is 1 from the first frame, but the ball is "
        f"already {k[2]['dist_m']} m from the spot and moving at {k[2]['speed_ms']} m/s, so the physical kick is "
        f"~0.05 s before the first frame. Not estimated.",
        "Source gaps: the frame at 3,735,400 ms (just before the P2 kick-off) was removed by the source (its CSV "
        "index skips 22 rows; it exists in centroid_positions.csv), and centroid_positions.csv continues 63.3 s "
        "after the last positions frame. Whether P2 tracking ends at the final whistle is unknown.",
        f"Substitution overlaps: the source has three one-frame overlaps (12 in a team) at non-identical "
        f"positions. One row each was dropped (the row that breaks its own player's continuity, measured as the "
        f"deviation from linear extrapolation of that player's two neighbouring rows; within 1 cm: the outgoing "
        f"player's last row): {drops}.",
        "Substitutes were processed separately by the source: their AliveFlag / PossessionFlag switch one frame "
        "(100 ms) before their teammates', so ball flags are taken from starters' rows; for substitutes 897104 "
        "and 895772 the original 25 Hz samples fall on the odd 100 ms frames, i.e. their sampling instants are at "
        "least 20 ms off everyone else's (exact offset unknown). Kept as delivered.",
        f"in_play = the source's AliveFlag (manual label by SciSports according to the owner, issue #5). "
        f"possession_team_id / possession.csv: the source's PossessionFlag on live frames; on dead-ball frames the "
        f"source value is a default (2 on {b['dead_raw_default_2']:,} of {b['dead_frames']:,} dead frames), so "
        f"the last live possession is carried forward (derived). possession.csv source = derived; frames before "
        f"the first live possession of a period would get no row ({b['no_possession_frames']} such frames).",
        "Ball: x, y on every frame (the source has no missing-ball encoding); no height (z null); ball speed not "
        "given. The source's team_game_phase (derived from the flags) is not kept.",
        "players.csv: names, jersey numbers and positions are not in the source (anonymized, random IDs). "
        "starting = on the pitch at P1's first frame. Goalkeepers (by position only, not labelled): home source "
        "player 888778, away 95573. Officials are not present in the source.",
        f"anomalies.csv (derived by us; tracking.parquet is unchanged): {a['position_jump']} position jumps "
        f"> 50 m/s and {a['frozen_position']} frozen stretches (identical position for >= 1 s).",
        "Not converted: centroid_positions.csv and the physical KPI CSVs (aggregates derived by the source). "
        "The away KPI file lists 893106 where tracking has 895106 (probably a typo).",
        "License: no LICENSE file in the repository; the owner states 'MIT' in a reply to GitHub issue #5. "
        "Treated as internal use only. The README asks for citation.",
    ]
    return {
        "game_id": GAME_ID,
        "source_dataset": DATASET,
        "source_game_id": SOURCE_GAME_ID,
        "tracking_fps_original": FPS,
        "home_team_id": HOME_ID,
        "away_team_id": AWAY_ID,
        "tracked_team_ids": [HOME_ID, AWAY_ID],
        "tracking_type": "unknown",
        "coordinate_system": schema.COORDINATE_SYSTEM,
        "periods": [{"period": p, "home_attacks_positive_x": dirs[p], "kickoff_offset_s": 0.0,
                     "period_start_basis": "first_tracked_frame"} for p in sorted(dirs)],
        "id_scope": "game",
        "pitch_length_m": 105.0,
        "pitch_width_m": 68.0,
        "tracking_provider": ("unnamed optical tracking system (README; vendor unverified); preprocessed by "
                              "SciSports B.V. for the University of Groningen"),
        "source_url": SOURCE_URL,
        "license": "none stated in the repository; owner states MIT in GitHub issue #5 (internal use only)",
        "citation": ("WCSF_SolutionRoom, University of Groningen (M. Kempe, F. Goes-Smit), "
                     "https://github.com/MatKempeGroningen/WCSF_SolutionRoom; see the PhD thesis of "
                     "F. Goes-Smit cited in its README"),
        "notes": notes,
        "source_capture_fps": CAPTURE_FPS,
        "resampling": {"from_hz": CAPTURE_FPS, "to_hz": FPS,
                       "method": "linear interpolation by the source (midpoints of two 25 Hz samples on every "
                                 "other 10 Hz frame; identified from the 1 cm / 0.5 cm grids)"},
        "smoothing": ("README says the data were 'smoothed'. No smoothing of positions is detectable (original "
                      "samples stay exactly on the 1 cm grid). speed is a trailing 1 s mean of 10 Hz step speeds; "
                      "acceleration = speed(t) - speed(t - 1 s)."),
    }


# ------------------------------------------------------------------ main

def convert(out_root: Path = OUT_ROOT) -> dict:
    raw = loader.load()
    first = check_raw(raw)
    last = {int(p): int(g.timestamp_ms.max()) for p, g in raw.groupby("period")}
    speed_check = check_speed_units(raw)
    qflag, qfacts = quality(raw)
    fr = frame_flags(raw)
    t = transform(raw)
    t, dropped = drop_overlaps(t)
    tracking = build_tracking(t, first, qflag)
    dirs = check_direction(tracking)
    players = build_players(t)
    ball, bfacts = build_ball(fr, first)
    possession = build_possession(ball)
    anomalies = anomaly_detection.detect(tracking, FPS)
    flags = tracking.quality_flag.value_counts()
    facts = {"quality": qfacts, "tracking_flags": {k: int(flags.get(k, 0)) for k in ("measured", "interpolated")},
             "ball": bfacts, "kickoff": kickoff_facts(ball), "dropped": dropped,
             "anomalies": anomaly_detection.summary(anomalies), "speed_check": speed_check}
    meta = build_metadata(first, last, dirs, facts)

    out = out_root / GAME_ID
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    players.to_csv(out / "players.csv", index=False)
    tracking.to_parquet(out / "tracking.parquet", index=False)
    ball.to_parquet(out / "ball.parquet", index=False)
    possession.to_csv(out / "possession.csv", index=False)
    anomalies.to_csv(out / "anomalies.csv", index=False)
    return {"game_id": GAME_ID, "tracking_rows": len(tracking), "ball_rows": len(ball),
            "possession_spells": len(possession), "players": len(players), **facts}


def main() -> None:
    print(json.dumps(convert(), indent=1, default=str))


if __name__ == "__main__":
    main()
