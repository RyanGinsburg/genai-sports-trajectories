"""Convert the Metrica Sports sample data into the standardized game format.

    python src/converters/metrica.py --game 1

Output: ``data/standardized/metrica/metrica_sample_game_<N>/`` with metadata.json,
players.csv, tracking.parquet, ball.parquet, events.csv and anomalies.csv
(derived by src/anomalies.py; tracking is not modified), in the format of
docs/DATA_FORMAT.md. Raw files are parsed by ``src/loaders/metrica.py``.

Only the CSV games (1, 2) are implemented; Game 3 (EPTS) is not converted yet.

Conversion rules (decisions in docs/datasets/metrica.md):
  * Coordinates: source is normalized 0-1, origin top-left, y downwards, on a
    stated 105 x 68 m pitch. x_m = (x - 0.5) * 105, y_m = (0.5 - y) * 68.
    Values outside 0-1 (and the source's clipping at -0.05 / 1.05) are kept.
  * Clock: the source frame numbering runs straight through half-time. Period
    start = the period's first tracking frame (period_start_basis
    first_tracked_frame); timestamp = (frame - first frame of period) / 25.
  * kickoff_offset_s: the period's first KICK OFF event (the source's definition),
    in the period clock. The ball at that frame is checked and any disagreement is
    noted, never estimated.
  * IDs are game-scoped (id_scope "game"): the source has only per-game labels
    (Player11) and Home / Away. jersey_number and name are left empty (the numbers
    look anonymized); the label is kept in source_player_id.
  * starting = on the pitch at the first frame of period 1.
  * quality_flag is empty (the source gives no indication); no speed in the source.
  * Ball: x, y only; frames without a tracked ball have no row; z and in_play null.
  * Events: timestamp and frame from Start Frame (the source links every event to a
    tracking frame). Subtypes, receiver (To) and end frame/time go into
    source_event_qualifiers. End Frame 0 is treated as missing.
  * Identical positions of two players on one frame are kept and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src import anomalies as anomaly_detection  # noqa: E402
from src import schema  # noqa: E402
from src.loaders import metrica  # noqa: E402

DATASET = "metrica"
OUT_ROOT = REPO_ROOT / "data" / "standardized" / DATASET
FPS = metrica.FPS
CLIP = (-0.05, 1.05)
KICKOFF_BALL_TOLERANCE_M = 2.0
SOURCE_URL = "https://github.com/metrica-sports/sample-data"


def to_metres(x, y, length: float, width: float):
    """Metrica normalized (top-left origin, y down) -> metres, centre origin, +y left of +x."""
    return (np.asarray(x) - 0.5) * length, (0.5 - np.asarray(y)) * width


def game_id(game: int) -> str:
    return f"{DATASET}_sample_game_{game}"


def snake(name: str) -> str:
    return "_".join(name.strip().lower().split())


# ------------------------------------------------------------------ builders

def build_players(t: metrica.Tracking, gid: str) -> pd.DataFrame:
    p1_first = np.flatnonzero(t.period == 1)[0]
    rows = []
    for j, p in t.players.iterrows():
        rows.append({
            "player_id": f"{gid}_{p.side}_{p.number}",
            "team_id": f"{gid}_{p.side}",
            "source_player_id": p.label,
            "name": None,
            "jersey_number": None,
            "position": None,
            "starting": bool(not np.isnan(t.x[p1_first, j])),
        })
    out = pd.DataFrame(rows, columns=schema.columns("players.csv"))
    out["jersey_number"] = out["jersey_number"].astype("Int64")
    return out


def period_first_frames(t: metrica.Tracking) -> dict[int, int]:
    return {int(p): int(t.frame[t.period == p].min()) for p in np.unique(t.period)}


def build_tracking(t: metrica.Tracking, players: pd.DataFrame, gid: str, first: dict[int, int]) -> pd.DataFrame:
    L, W = t.meta["pitch_length_m"], t.meta["pitch_width_m"]
    parts = []
    for j, p in players.iterrows():
        on = ~np.isnan(t.x[:, j])
        x, y = to_metres(t.x[on, j], t.y[on, j], L, W)
        per = t.period[on]
        fr = t.frame[on]
        parts.append(pd.DataFrame({
            "game_id": gid,
            "period": per.astype("int16"),
            "timestamp": np.round((fr - pd.Series(per).map(first).to_numpy()) / FPS, 2),
            "player_id": p.player_id,
            "team_id": p.team_id,
            "x": np.round(x, 4),
            "y": np.round(y, 4),
            "quality_flag": pd.Series([None] * int(on.sum()), dtype="string"),
            "frame": fr.astype("int64"),
        }))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(list(schema.TRACKING_SORT), kind="stable").reset_index(drop=True)


def build_ball(t: metrica.Tracking, gid: str, first: dict[int, int]) -> pd.DataFrame:
    L, W = t.meta["pitch_length_m"], t.meta["pitch_width_m"]
    on = ~np.isnan(t.ball_x)
    x, y = to_metres(t.ball_x[on], t.ball_y[on], L, W)
    per, fr = t.period[on], t.frame[on]
    return pd.DataFrame({
        "game_id": gid,
        "period": per.astype("int16"),
        "timestamp": np.round((fr - pd.Series(per).map(first).to_numpy()) / FPS, 2),
        "x": np.round(x, 4),
        "y": np.round(y, 4),
        "z": pd.Series([np.nan] * int(on.sum()), dtype="float64"),
        "in_play": pd.Series([pd.NA] * int(on.sum()), dtype="boolean"),
        "frame": fr.astype("int64"),
    })


def build_events(ev: pd.DataFrame, t: metrica.Tracking, players: pd.DataFrame, gid: str,
                 first: dict[int, int]) -> tuple[pd.DataFrame, list[str]]:
    L, W = t.meta["pitch_length_m"], t.meta["pitch_width_m"]
    by_label = {lbl.replace(" ", ""): pid for lbl, pid in zip(players.source_player_id, players.player_id)}
    problems = []

    def pid(label):
        if not isinstance(label, str):
            return None
        key = label.replace(" ", "")
        if key not in by_label:
            raise ValueError(f"event player {label!r} is not in tracking")
        return by_label[key]

    rows = []
    for _, e in ev.iterrows():
        period = int(e.Period)
        start = int(e["Start Frame"])
        end = int(e["End Frame"]) if pd.notna(e["End Frame"]) else None
        if end is not None and (end <= 0 or end < start):
            problems.append(f"Event {e.Type} / {e.Subtype} at frame {start} has End Frame {end} (before its start); "
                            "the end frame and end time are treated as missing.")
            end = None
        sx, sy = to_metres(e["Start X"], e["Start Y"], L, W)
        ex, ey = to_metres(e["End X"], e["End Y"], L, W)
        qual = {
            "subtype": e.Subtype if isinstance(e.Subtype, str) else None,
            "subtypes": e.Subtype.split("-") if isinstance(e.Subtype, str) else [],
            "to": e.To if isinstance(e.To, str) else None,
            "to_player_id": pid(e.To),
            "end_frame": end,
            "end_timestamp": round((end - first[period]) / FPS, 2) if end is not None else None,
            "source_start_time_s": float(e["Start Time [s]"]),
            "source_end_time_s": float(e["End Time [s]"]) if end is not None else None,
        }
        rows.append({
            "period": period,
            "timestamp": round((start - first[period]) / FPS, 2),
            "event_type": snake(e.Type),
            "team_id": f"{gid}_{e.Team.lower()}" if isinstance(e.Team, str) else None,
            "player_id": pid(e.From),
            "source_event_type": e.Type,
            "x": round(float(sx), 4) if pd.notna(sx) else None,
            "y": round(float(sy), 4) if pd.notna(sy) else None,
            "outcome": None,
            "end_x": round(float(ex), 4) if pd.notna(ex) else None,
            "end_y": round(float(ey), 4) if pd.notna(ey) else None,
            "source_event_id": None,
            "frame": start,
            "source_event_qualifiers": json.dumps(qual, separators=(",", ":")),
        })
    out = pd.DataFrame(rows, columns=schema.columns("events.csv"))
    out["frame"] = out["frame"].astype("Int64")
    return out, problems


# ------------------------------------------------------------ checks / facts

def directions(tracking: pd.DataFrame, home_id: str, kickoff_ts: dict[int, float]) -> dict[int, bool]:
    """Home attacks +x if the home team stands in the negative half at the kick-off frame.

    Cross-checked with the home goalkeeper (the regular home player furthest from the
    centre on average over the period). Stops if the two disagree.
    """
    out = {}
    for p, g in tracking.groupby("period"):
        at_ko = g[(g.timestamp == kickoff_ts[p]) & (g.team_id == home_id)]
        mean_x = at_ko.x.mean()
        if not abs(mean_x) > 3:
            raise ValueError(f"period {p}: home mean x {mean_x:.1f} at kick-off; can't infer direction")
        h = g[g.team_id == home_id].groupby("player_id").agg(n=("x", "size"), mx=("x", "mean"))
        h = h[h.n >= 0.5 * h.n.max()]
        gk_x = h.mx.loc[h.mx.abs().idxmax()]
        if (mean_x < 0) != (gk_x < 0):
            raise ValueError(f"period {p}: kick-off side ({mean_x:.1f}) and goalkeeper side ({gk_x:.1f}) disagree")
        out[int(p)] = bool(mean_x < 0)
    return out


def kickoffs(ev: pd.DataFrame, t: metrica.Tracking, first: dict[int, int]) -> tuple[dict[int, float], list[str]]:
    """kickoff_offset_s per period from the first KICK OFF event; checked against the ball."""
    L, W = t.meta["pitch_length_m"], t.meta["pitch_width_m"]
    offsets, notes = {}, []
    for p in sorted(first):
        ko = ev[(ev.Period == p) & ev.Subtype.fillna("").str.startswith("KICK OFF")].sort_values("Start Frame")
        if ko.empty:
            raise ValueError(f"period {p}: no KICK OFF event")
        f = int(ko["Start Frame"].iloc[0])
        offsets[p] = round((f - first[p]) / FPS, 2)
        k = int(np.flatnonzero(t.frame == f)[0])
        bx, by = to_metres(t.ball_x[k], t.ball_y[k], L, W)
        before = np.isnan(t.ball_x[np.flatnonzero(t.frame == first[p])[0]:k])
        if np.isnan(bx):
            notes.append(f"Period {p}: kick-off event at frame {f} (kickoff_offset_s {offsets[p]}), but the ball is "
                         "not tracked on that frame.")
            continue
        d = float(np.hypot(bx, by))
        if d > KICKOFF_BALL_TOLERANCE_M:
            notes.append(f"Period {p}: the source's kick-off event is at frame {f} (kickoff_offset_s {offsets[p]}), "
                         f"but the ball on that frame is {d:.1f} m from the centre spot, at the kick-off taker; it "
                         "reaches the receiver within two frames. The physical kick-off is not in the tracking "
                         "(it happened at or before the first tracked frame); not estimated.")
        else:
            gap = f" The ball is untracked from the period's first frame until then ({int(before.sum())} frames)." \
                if before.size and before.all() else ""
            notes.append(f"Period {p}: kick-off event at frame {f} (kickoff_offset_s {offsets[p]}); the ball is "
                         f"{d:.1f} m from the centre spot on that frame and starts moving.{gap}")
    return offsets, notes


def identical_positions(tracking: pd.DataFrame) -> tuple[int, int, int]:
    """Frames where two players share exactly the same (x, y): (frames, player pairs, sub overlaps)."""
    span = tracking.groupby(["player_id", "period"]).timestamp.agg(first="min", last="max")
    g = tracking.groupby(["period", "timestamp", "x", "y"]).player_id.agg(list)
    g = g[g.str.len() > 1]
    pairs = sub = 0
    frames = set()
    for (p, ts, _, _), pids in g.items():
        n = len(pids) * (len(pids) - 1) // 2
        if len(pids) == 2:
            a, b = (span.loc[(q, p)] for q in pids)
            if (a["last"] == ts and b["first"] == ts) or (b["last"] == ts and a["first"] == ts):
                sub += 1
                continue
        pairs += n
        frames.add((p, ts))
    return len(frames), pairs, sub


def clip_counts(t: metrica.Tracking) -> dict[str, int]:
    return {"x": int(np.isin(t.x, CLIP).sum()), "y": int(np.isin(t.y, CLIP).sum()),
            "players": int((np.isin(t.x, CLIP) | np.isin(t.y, CLIP)).any(axis=0).sum())}


def linear_share(t: metrica.Tracking) -> float:
    """Share of moving player steps lying on an exactly straight constant-velocity line (within rounding)."""
    lin = mv = 0
    same = t.period[2:] == t.period[:-2]
    for j in range(t.x.shape[1]):
        x, y = t.x[:, j], t.y[:, j]
        ax, ay = x[2:] - 2 * x[1:-1] + x[:-2], y[2:] - 2 * y[1:-1] + y[:-2]
        speed = np.hypot(np.diff(x)[1:] * t.meta["pitch_length_m"], np.diff(y)[1:] * t.meta["pitch_width_m"]) * FPS
        ok = same & ~np.isnan(ax) & (speed > 1.0)
        mv += int(ok.sum())
        lin += int((ok & (np.abs(ax) <= 3e-5) & (np.abs(ay) <= 3e-5)).sum())
    return lin / mv if mv else float("nan")


# ------------------------------------------------------------------ metadata

def build_metadata(game: int, gid: str, t: metrica.Tracking, dirs: dict[int, bool], offsets: dict[int, float],
                   facts: dict) -> dict:
    home, away = f"{gid}_home", f"{gid}_away"
    clip = facts["clip"]
    notes = [
        "Anonymized source: no competition, team, player names or date. Professional status unverified: the "
        "competition and level are unknown (README: a sample of Metrica's 'Elite data package').",
        "tracking_type unknown: the source does not say how the tracking was produced.",
        "IDs are game-scoped (id_scope 'game'): the source has only per-game labels (e.g. 'Player11') and "
        "'Home'/'Away'. Nothing links players or teams across games. The label numbers look anonymized (home "
        "1-14 with the goalkeeper as 11, away 15-28 with the goalkeeper as 25), so jersey_number and name are "
        "empty; the label is kept in source_player_id.",
        "starting = on the pitch at the first tracked frame of period 1 (derived from tracking; the source has "
        "no line-up).",
        "Coordinates: the source is normalized 0-1 with origin at the top-left corner and y increasing "
        "downwards on a stated 105 x 68 m pitch; converted as x = (x - 0.5) * 105, y = (0.5 - y) * 68. The "
        "y direction follows the README and was checked against Sample Game 3's position labels (see "
        "docs/datasets/metrica.md and tests/test_metrica_y_axis.py).",
        f"Positions are clipped by the source at -0.05 / 1.05 normalized (5.25 m beyond the goal lines, 3.4 m "
        f"beyond the touchlines): {clip['x']} x and {clip['y']} y values of {clip['players']} players sit "
        "exactly on these bounds. Kept as delivered.",
        "Clock: the source frame numbering runs straight through half-time (the break is not in the data). "
        "Each period starts at its first tracked frame (period_start_basis 'first_tracked_frame'), which is "
        "not the kick-off; kickoff_offset_s is the source's KICK OFF event.",
        *facts["kickoff_notes"],
        f"Ball: x and y only. {facts['ball_missing']:.1%} of frames have no tracked ball and no ball row; "
        "z and in_play are unknown (null). The source has no possession.",
        "quality_flag is empty: the source gives no per-row indication of measured, estimated or interpolated "
        f"positions. Every on-pitch player has a position on every frame. {facts['linear']:.0%} of moving "
        "player steps lie on an exactly straight constant-velocity line (within the source's 5-decimal "
        "rounding), at irregular spacing, which suggests source-side interpolation or smoothing; unconfirmed "
        "and not marked.",
        f"Substitutions: on {facts['sub_overlaps']} substitution frames the outgoing and incoming player both "
        "have a row at identical coordinates (12 players in that team for one frame). Kept as delivered.",
        f"WARNING identical positions: on {facts['dup_frames']:,} frames two different players have exactly the "
        f"same (x, y) ({facts['dup_pairs']:,} player pairs, substitution overlaps excluded). Kept, not "
        "deduplicated.",
        "No speed in the source; speed is not computed.",
        "Match officials are not present in the source.",
        "Events: timestamp and frame come from the source Start Frame (the source links every event to a "
        "tracking frame; the README says tracking and events are synchronized). Subtypes, receiver (To), end "
        "frame and end time are in source_event_qualifiers. FAULT RECEIVED is logged on the player who was "
        "fouled. The source has no event IDs.",
        *facts["event_problems"],
        f"anomalies.csv (derived by us; tracking.parquet is unchanged): {facts['anomalies']['position_jump']} "
        f"position jumps > {schema.ANOMALY_JUMP_SPEED:g} m/s between consecutive frames and "
        f"{facts['anomalies']['frozen_position']} frozen stretches (identical position for >= "
        f"{schema.ANOMALY_FROZEN_MIN_S:g} s).",
        f"Raw archive: GitHub metrica-sports/sample-data, commit {metrica.archive_comment()}, folder "
        f"data/Sample_Game_{game}.",
    ]
    return {
        "game_id": gid,
        "source_dataset": DATASET,
        "source_game_id": f"Sample_Game_{game}",
        "tracking_fps_original": FPS,
        "home_team_id": home,
        "away_team_id": away,
        "tracked_team_ids": [home, away],
        "tracking_type": "unknown",
        "coordinate_system": dict(schema.COORDINATE_SYSTEM),
        "periods": [{"period": p, "home_attacks_positive_x": dirs[p], "kickoff_offset_s": offsets[p],
                     "period_start_basis": "first_tracked_frame"} for p in sorted(dirs)],
        "id_scope": "game",
        "pitch_length_m": t.meta["pitch_length_m"],
        "pitch_width_m": t.meta["pitch_width_m"],
        "tracking_provider": "Metrica Sports",
        "source_url": SOURCE_URL,
        "license": "none stated (do not redistribute); the README asks users to acknowledge Metrica Sports "
                   "in any public use",
        "citation": f"Metrica Sports sample data, {SOURCE_URL}",
        "notes": notes,
    }


# ------------------------------------------------------------------- convert

def convert(game: int, out_root: Path = OUT_ROOT) -> dict:
    if game not in metrica.CSV_GAMES:
        raise SystemExit(f"game {game}: only the CSV games {metrica.CSV_GAMES} are implemented")
    gid = game_id(game)
    t = metrica.read_csv_tracking(game)
    ev_raw = metrica.read_csv_events(game)
    first = period_first_frames(t)

    players = build_players(t, gid)
    tracking = build_tracking(t, players, gid, first)
    ball = build_ball(t, gid, first)
    events, event_problems = build_events(ev_raw, t, players, gid, first)
    offsets, kickoff_notes = kickoffs(ev_raw, t, first)
    dirs = directions(tracking, f"{gid}_home", offsets)
    anomalies = anomaly_detection.detect(tracking, FPS)
    dup_frames, dup_pairs, sub_overlaps = identical_positions(tracking)
    facts = {"clip": clip_counts(t), "kickoff_notes": kickoff_notes, "event_problems": event_problems,
             "ball_missing": float(np.isnan(t.ball_x).mean()), "linear": linear_share(t),
             "sub_overlaps": sub_overlaps, "dup_frames": dup_frames, "dup_pairs": dup_pairs,
             "anomalies": anomaly_detection.summary(anomalies)}
    meta = build_metadata(game, gid, t, dirs, offsets, facts)

    out = out_root / gid
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    players.to_csv(out / "players.csv", index=False)
    tracking.to_parquet(out / "tracking.parquet", index=False)
    ball.to_parquet(out / "ball.parquet", index=False)
    events.to_csv(out / "events.csv", index=False)
    anomalies.to_csv(out / "anomalies.csv", index=False)
    return {"game_id": gid, "tracking_rows": len(tracking), "ball_rows": len(ball), "events": len(events),
            "players": len(players), "kickoff_offset_s": offsets, "home_attacks_positive_x": dirs,
            **{k: v for k, v in facts.items() if k not in ("kickoff_notes", "event_problems")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--game", type=int, action="append", required=True, help="sample game number (repeatable)")
    for g in ap.parse_args().game:
        print(json.dumps(convert(g), default=str))


if __name__ == "__main__":
    main()
