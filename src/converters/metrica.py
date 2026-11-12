"""Convert the Metrica Sports sample data into the standardized game format.

    python src/converters/metrica.py --game 1 --game 2 --game 3

Output: ``data/standardized/metrica/metrica_sample_game_<N>/`` with metadata.json,
players.csv, tracking.parquet, ball.parquet, events.csv and anomalies.csv
(derived by src/anomalies.py; tracking is not modified), in the format of
docs/DATA_FORMAT.md. Raw files are parsed by ``src/loaders/metrica.py``.

Games 1 and 2 are CSV; Game 3 is FIFA EPTS (tracking + metadata) with JSON events.

Conversion rules (decisions in docs/datasets/metrica.md):
  * Coordinates: source is normalized 0-1, origin top-left, y downwards, on a
    stated 105 x 68 m pitch. x_m = (x - 0.5) * 105, y_m = (0.5 - y) * 68.
    Values outside 0-1 (and the CSV games' clipping at -0.05 / 1.05) are kept.
  * Clock: the source frame numbering runs straight through half-time. Period
    start = the period's first tracking frame (period_start_basis
    first_tracked_frame); timestamp = (frame - first frame of period) / 25.
  * kickoff_offset_s: the period's first KICK OFF event (the source's definition),
    in the period clock. The ball at that frame is checked and any disagreement is
    noted, never estimated.
  * IDs are game-scoped (id_scope "game"). CSV: per-game labels (Player11) and
    Home / Away -> <game_id>_<home|away>_<label number>. EPTS: player IDs (P3578)
    -> <game_id>_<P-id>; teams -> <game_id>_home (local) / _away (visiting).
    jersey_number and name are left empty (anonymized); the label / P-id is kept
    in source_player_id. EPTS position = position_type as given.
  * starting: CSV = on the pitch at the first frame of period 1 (no line-up in the
    source); EPTS = in the first DataFormatSpecification (the source's starting 22).
  * EPTS substitutions: each DataFormatSpecification segment lists the 22 players
    on the pitch for its frame range; a player has rows only in their segments.
  * quality_flag is empty (the source gives no indication); no speed in the source.
  * Ball: x, y only; frames without a tracked ball have no row; z and in_play null.
  * Events: timestamp and frame from the start frame (the source links every event
    to a tracking frame). Subtypes, receiver and end frame/time go into
    source_event_qualifiers. An end frame before the start is treated as missing.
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


def pitch(t: metrica.Tracking) -> tuple[float, float]:
    if t.meta["format"] == "epts":
        return t.meta["pitch"]
    return t.meta["pitch_length_m"], t.meta["pitch_width_m"]


def round_or_none(v, nd: int = 4):
    return round(float(v), nd) if v is not None and pd.notna(v) else None


# ------------------------------------------------------------------ builders

def build_players(t: metrica.Tracking, gid: str) -> pd.DataFrame:
    epts = t.meta["format"] == "epts"
    p1_first = np.flatnonzero(t.period == 1)[0]
    starters = set(t.meta["segments"][0]["players"]) if epts else None
    rows = []
    for j, p in t.players.iterrows():
        if not (~np.isnan(t.x[:, j])).any():
            continue  # never on the pitch: unused substitute
        rows.append({
            "player_id": f"{gid}_{p.label}" if epts else f"{gid}_{p.side}_{p.number}",
            "team_id": f"{gid}_{p.side}",
            "source_player_id": p.label,
            "name": None,
            "jersey_number": None,
            "position": p.position_type if epts else None,
            "starting": (p.label in starters) if epts else bool(not np.isnan(t.x[p1_first, j])),
            "_col": j,
        })
    out = pd.DataFrame(rows, columns=[*schema.columns("players.csv"), "_col"])
    out["jersey_number"] = out["jersey_number"].astype("Int64")
    return out


def period_first_frames(t: metrica.Tracking) -> dict[int, int]:
    return {int(p): int(t.frame[t.period == p].min()) for p in np.unique(t.period)}


def build_tracking(t: metrica.Tracking, players: pd.DataFrame, gid: str, first: dict[int, int]) -> pd.DataFrame:
    L, W = pitch(t)
    parts = []
    for _, p in players.iterrows():
        j = p["_col"]
        on = ~np.isnan(t.x[:, j])
        x, y = to_metres(t.x[on, j], t.y[on, j], L, W)
        per, fr = t.period[on], t.frame[on]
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
    L, W = pitch(t)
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


def _event_row(*, period, start, end, source_type, subtypes, team_id, player_id, to_label, to_player_id,
               sx, sy, ex, ey, source_id, source_start_time, source_end_time, first, extra=None):
    qual = {"subtypes": subtypes, "to": to_label, "to_player_id": to_player_id, "end_frame": end,
            "end_timestamp": round((end - first[period]) / FPS, 2) if end is not None else None,
            "source_start_time_s": source_start_time, "source_end_time_s": source_end_time, **(extra or {})}
    return {
        "period": period,
        "timestamp": round((start - first[period]) / FPS, 2),
        "event_type": snake(source_type),
        "team_id": team_id,
        "player_id": player_id,
        "source_event_type": source_type,
        "x": round_or_none(sx), "y": round_or_none(sy),
        "outcome": None,
        "end_x": round_or_none(ex), "end_y": round_or_none(ey),
        "source_event_id": source_id,
        "frame": start,
        "source_event_qualifiers": json.dumps(qual, separators=(",", ":")),
    }


def _events_frame(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=schema.columns("events.csv"))
    out["frame"] = out["frame"].astype("Int64")
    return out


def build_events_csv(ev: pd.DataFrame, t: metrica.Tracking, players: pd.DataFrame, gid: str,
                     first: dict[int, int]) -> tuple[pd.DataFrame, list[str], list[tuple[int, int]]]:
    L, W = pitch(t)
    by_label = {lbl.replace(" ", ""): pid for lbl, pid in zip(players.source_player_id, players.player_id)}
    problems, kickoffs = [], []

    def pid(label):
        if not isinstance(label, str):
            return None
        key = label.replace(" ", "")
        if key not in by_label:
            raise ValueError(f"event player {label!r} is not in tracking")
        return by_label[key]

    rows = []
    for _, e in ev.iterrows():
        period, start = int(e.Period), int(e["Start Frame"])
        end = int(e["End Frame"]) if pd.notna(e["End Frame"]) else None
        if end is not None and (end <= 0 or end < start):
            problems.append(f"Event {e.Type} / {e.Subtype} at frame {start} has End Frame {end} (before its start); "
                            "the end frame and end time are treated as missing.")
            end = None
        subtype = e.Subtype if isinstance(e.Subtype, str) else None
        if subtype and subtype.startswith("KICK OFF"):
            kickoffs.append((period, start))
        sx, sy = to_metres(e["Start X"], e["Start Y"], L, W)
        ex, ey = to_metres(e["End X"], e["End Y"], L, W)
        rows.append(_event_row(
            period=period, start=start, end=end, source_type=e.Type, subtypes=subtype.split("-") if subtype else [],
            team_id=f"{gid}_{e.Team.lower()}" if isinstance(e.Team, str) else None, player_id=pid(e.From),
            to_label=e.To if isinstance(e.To, str) else None, to_player_id=pid(e.To), sx=sx, sy=sy, ex=ex, ey=ey,
            source_id=None, source_start_time=float(e["Start Time [s]"]),
            source_end_time=float(e["End Time [s]"]) if end is not None else None, first=first,
            extra={"subtype": subtype}))
    return _events_frame(rows), problems, kickoffs


def build_events_json(ev: list[dict], t: metrica.Tracking, players: pd.DataFrame, gid: str,
                      first: dict[int, int]) -> tuple[pd.DataFrame, list[str], list[tuple[int, int]]]:
    L, W = pitch(t)
    by_id = dict(zip(players.source_player_id, players.player_id))
    side = {t.meta["local_team"]: "home", t.meta["visiting_team"]: "away"}
    problems, kickoffs, rows = [], [], []

    def pid(ref):
        if not ref:
            return None
        if ref["id"] not in by_id:
            raise ValueError(f"event player {ref} is not in tracking")
        return by_id[ref["id"]]

    for e in ev:
        period, start = int(e["period"]), int(e["start"]["frame"])
        end = e["end"]["frame"]
        if end is not None and (end <= 0 or end < start):
            problems.append(f"Event {e['index']} ({e['type']['name']}) has end frame {end} before its start; "
                            "treated as missing.")
            end = None
        st = e["subtypes"]
        subtypes = [] if st is None else [st["name"]] if isinstance(st, dict) else [s["name"] for s in st]
        if "KICK OFF" in subtypes:
            kickoffs.append((period, start))
        sx, sy = to_metres(e["start"]["x"] if e["start"]["x"] is not None else np.nan,
                           e["start"]["y"] if e["start"]["y"] is not None else np.nan, L, W)
        ex, ey = to_metres(e["end"]["x"] if e["end"]["x"] is not None else np.nan,
                           e["end"]["y"] if e["end"]["y"] is not None else np.nan, L, W)
        rows.append(_event_row(
            period=period, start=start, end=end, source_type=e["type"]["name"], subtypes=subtypes,
            team_id=f"{gid}_{side[e['team']['id']]}" if e["team"] else None, player_id=pid(e["from"]),
            to_label=e["to"]["id"] if e["to"] else None, to_player_id=pid(e["to"]), sx=sx, sy=sy, ex=ex, ey=ey,
            source_id=str(e["index"]), source_start_time=e["start"]["time"],
            source_end_time=e["end"]["time"] if end is not None else None, first=first))
    return _events_frame(rows), problems, kickoffs


# ------------------------------------------------------------ checks / facts

def directions(tracking: pd.DataFrame, home_id: str, kickoff_ts: dict[int, float],
               source: dict[int, bool] | None = None) -> dict[int, bool]:
    """Home attacks +x if the home team stands in the negative half at the kick-off frame.

    Cross-checked with the home goalkeeper (the regular home player furthest from the
    centre on average over the period) and, where given, the source's own direction.
    Stops if any of them disagree.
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
        if source is not None and source[int(p)] != bool(mean_x < 0):
            raise ValueError(f"period {p}: tracking says home attacks +x = {mean_x < 0}, source says {source[int(p)]}")
        out[int(p)] = bool(mean_x < 0)
    return out


def kickoffs(ko: list[tuple[int, int]], t: metrica.Tracking, first: dict[int, int]) -> tuple[dict[int, float], list[str]]:
    """kickoff_offset_s per period from the first KICK OFF event; checked against the ball."""
    L, W = pitch(t)
    offsets, notes = {}, []
    for p in sorted(first):
        frames = sorted(f for q, f in ko if q == p)
        if not frames:
            raise ValueError(f"period {p}: no KICK OFF event")
        f = frames[0]
        offsets[p] = round((f - first[p]) / FPS, 2)
        k = int(np.flatnonzero(t.frame == f)[0])
        k0 = int(np.flatnonzero(t.frame == first[p])[0])
        bx, by = to_metres(t.ball_x[k], t.ball_y[k], L, W)
        before = np.isnan(t.ball_x[k0:k])
        if np.isnan(bx):
            notes.append(f"Period {p}: kick-off event at frame {f} (kickoff_offset_s {offsets[p]}), but the ball is "
                         "not tracked on that frame.")
            continue
        d = float(np.hypot(bx, by))
        if d > KICKOFF_BALL_TOLERANCE_M:
            notes.append(f"Period {p}: the source's kick-off event is at frame {f} (kickoff_offset_s {offsets[p]}), "
                         f"but the ball on that frame is {d:.1f} m from the centre spot. The physical kick-off is "
                         "not where the source puts it; not estimated.")
        else:
            gap = (f" The ball is untracked from the period's first frame until then ({int(before.sum())} frames)."
                   if before.size and before.all() else
                   f" Before it, the ball is untracked on {int(before.sum())} of {before.size} frames."
                   if before.size else "")
            notes.append(f"Period {p}: kick-off event at frame {f} (kickoff_offset_s {offsets[p]}); the ball is "
                         f"{d:.1f} m from the centre spot on that frame.{gap}")
    return offsets, notes


def identical_positions(tracking: pd.DataFrame) -> tuple[int, int, int]:
    """Frames where two players share exactly the same (x, y): (frames, player pairs, sub overlaps)."""
    span = tracking.groupby(["player_id", "period"]).timestamp.agg(first="min", last="max")
    g = tracking.groupby(["period", "timestamp", "x", "y"]).player_id.agg(list)
    g = g[g.str.len() > 1]
    pairs = sub = 0
    frames = set()
    for (p, ts, _, _), pids in g.items():
        if len(pids) == 2:
            a, b = (span.loc[(q, p)] for q in pids)
            if (a["last"] == ts and b["first"] == ts) or (b["last"] == ts and a["first"] == ts):
                sub += 1
                continue
        pairs += len(pids) * (len(pids) - 1) // 2
        frames.add((p, ts))
    return len(frames), pairs, sub


def clip_counts(t: metrica.Tracking) -> dict[str, int]:
    return {"x": int(np.isin(t.x, CLIP).sum()), "y": int(np.isin(t.y, CLIP).sum()),
            "players": int((np.isin(t.x, CLIP) | np.isin(t.y, CLIP)).any(axis=0).sum())}


# Same statistic on IDSSE's standardized output (TRACAB, 1 cm grid), computed read-only on 2026-11-11.
IDSSE_STRAIGHT_1CM = {"players": "12.7-13.0%", "ball": "3.4-5.0%"}


def straight_share_1cm(df: pd.DataFrame, by_player: bool) -> float:
    """Share of moving steps (> 1 m/s) whose next step continues exactly straight at constant speed.

    Positions are put on a 1 cm integer grid first (IDSSE's resolution), so the number is comparable across
    datasets: three consecutive one-frame-apart rows with a second difference of exactly 0 cm.
    """
    key = ["player_id", "period"] if by_player else ["period"]
    t = df.sort_values([*key, "timestamp"], kind="stable")
    x, y = np.round(t.x.to_numpy() * 100).astype(np.int64), np.round(t.y.to_numpy() * 100).astype(np.int64)
    same = t.period.to_numpy()[1:] == t.period.to_numpy()[:-1]
    if by_player:
        same &= t.player_id.to_numpy()[1:] == t.player_id.to_numpy()[:-1]
    one = same & np.isclose(np.diff(t.timestamp.to_numpy()), 1 / FPS, rtol=0.05)
    ok = one[1:] & one[:-1] & (np.hypot(np.diff(x), np.diff(y))[1:] / 100 * FPS > 1.0)
    flat = (x[2:] - 2 * x[1:-1] + x[:-2] == 0) & (y[2:] - 2 * y[1:-1] + y[:-2] == 0)
    return float((flat & ok).sum() / ok.sum())


def substitutions(t: metrica.Tracking, players: pd.DataFrame) -> list[dict]:
    """Where incoming players' first rows are relative to the outgoing players' last rows (same team, same frame or next)."""
    L, W = pitch(t)
    out = []
    for _, p in players[~players.starting.astype(bool)].iterrows():
        j = p["_col"]
        k = int(np.flatnonzero(~np.isnan(t.x[:, j]))[0])
        if t.frame[k] == t.frame[t.period == t.period[k]].min():
            out.append({"in": p.source_player_id, "frame": int(t.frame[k]), "at_period_start": True})
            continue
        same_team = players[(players.team_id == p.team_id) & (players.index != p.name)]
        best = None
        for _, o in same_team.iterrows():
            jo = o["_col"]
            for ko in (k, k - 1):  # CSV overlaps on the same frame; EPTS hands over on the next frame
                if not np.isnan(t.x[ko, jo]) and (ko + 1 >= len(t.frame) or np.isnan(t.x[ko + 1, jo])):
                    d = float(np.hypot((t.x[k, j] - t.x[ko, jo]) * L, (t.y[k, j] - t.y[ko, jo]) * W))
                    if best is None or d < best[1]:
                        best = (o.source_player_id, d)
        x, y = to_metres(t.x[k, j], t.y[k, j], L, W)
        out.append({"in": p.source_player_id, "frame": int(t.frame[k]), "at_period_start": False,
                    "out": best[0] if best else None, "handover_m": round(best[1], 3) if best else None,
                    "x": round(float(x), 1), "y": round(float(y), 1)})
    return out


# ------------------------------------------------------------------ metadata

def build_metadata(game: int, gid: str, t: metrica.Tracking, players: pd.DataFrame, dirs: dict[int, bool],
                   offsets: dict[int, float], facts: dict) -> dict:
    epts = t.meta["format"] == "epts"
    L, W = pitch(t)
    home, away = f"{gid}_home", f"{gid}_away"
    clip = facts["clip"]
    nums = {s: sorted(t.players[t.players.side == s].number) for s in ("home", "away")}
    subs = facts["subs"]
    in_play_subs = [s for s in subs if not s["at_period_start"]]
    notes = [
        "Anonymized source: no real competition, team or player names. Professional status unverified: the "
        "competition and level are unknown (README: a sample of Metrica's 'Elite data package').",
    ]
    if epts:
        m = t.meta
        notes += [
            f"tracking_type unknown: the EPTS metadata says only TrackingType '{m['tracking_type']}', which does "
            "not say whether the cameras were in-stadium or the tracking was derived from video.",
            f"Source metadata kept here rather than in fields because it is a placeholder or uncertain: "
            f"FileName '{m['file_name']}', Competition '{m['competition']}', team names "
            f"'{m['teams'][m['local_team']]['name']}' ({m['local_team']}, local = home) and "
            f"'{m['teams'][m['visiting_team']]['name']}' ({m['visiting_team']}, visiting = away), session start "
            f"{m['session_start']} (UTC; the local kick-off date is unknown, so `date` is empty).",
            "IDs are game-scoped (id_scope 'game'): the source's player IDs (e.g. 'P3578') are unique in this game, "
            "but nothing shows they hold across games. Names ('Player 11') and ShirtNumber equal anonymized "
            f"labels (local {nums['home'][0]}-{nums['home'][-1]}, visiting {nums['away'][0]}-{nums['away'][-1]}, "
            "numbered contiguously across both teams), so name and jersey_number are empty; position = the "
            "source's position_type.",
            "starting = listed in the first DataFormatSpecification (frames "
            f"{m['segments'][0]['start_frame']}-{m['segments'][0]['end_frame']}), the source's starting 22.",
            f"Substitutions: the metadata has {len(m['segments'])} DataFormatSpecification segments; each lists the "
            "22 players on the pitch for its frame range, and a player has tracking rows only in their segments. "
            f"{len(subs)} substitutions ({len(subs) - len(in_play_subs)} at half-time). At the {len(in_play_subs)} "
            "in-play changes, the incoming player's first position is within "
            f"{max(s['handover_m'] for s in in_play_subs):.2f} m of the outgoing player's last position (the source "
            "hands the track over). " + "; ".join(
                f"{s['in']} (frame {s['frame']}) takes over from {s['out']} at ({s['x']}, {s['y']}) m"
                for s in in_play_subs if abs(s["y"]) < 25) +
            (" — a handover in open play, not at the touchline." if any(abs(s["y"]) < 25 for s in in_play_subs)
             else ""),
        ]
    else:
        notes += [
            "tracking_type unknown: the source does not say how the tracking was produced.",
            "IDs are game-scoped (id_scope 'game'): the source has only per-game labels (e.g. 'Player11') and "
            "'Home'/'Away'. Nothing links players or teams across games. The label numbers look anonymized (home "
            f"{nums['home'][0]}-{nums['home'][-1]}, away {nums['away'][0]}-{nums['away'][-1]}, numbered "
            "contiguously across both teams), so jersey_number and name are empty; the label is kept in "
            "source_player_id.",
            "starting = on the pitch at the first tracked frame of period 1 (derived from tracking; the source has "
            "no line-up).",
            f"Substitutions: {len(subs)}; on {facts['sub_overlaps']} substitution frames the outgoing and incoming "
            "player both have a row at identical coordinates (12 players in that team for one frame). Kept as "
            "delivered.",
        ]
    notes += [
        f"Coordinates: the source is normalized 0-1 with origin at the top-left corner and y increasing "
        f"downwards on a stated {L:g} x {W:g} m pitch; converted as x = (x - 0.5) * {L:g}, y = (0.5 - y) * {W:g}. "
        "The y direction follows the README and was checked against Sample Game 3's position labels (see "
        "docs/datasets/metrica.md and tests/test_metrica_y_axis.py).",
        (f"Positions are clipped by the source at -0.05 / 1.05 normalized (5.25 m beyond the goal lines, 3.4 m "
         f"beyond the touchlines): {clip['x']} x and {clip['y']} y values of {clip['players']} players sit exactly "
         "on these bounds. Kept as delivered." if clip["x"] + clip["y"] else
         f"No position sits exactly on -0.05 / 1.05 (no sign of the clipping seen in the CSV games); "
         f"normalized player values range x {np.nanmin(t.x):.3f}..{np.nanmax(t.x):.3f}, "
         f"y {np.nanmin(t.y):.3f}..{np.nanmax(t.y):.3f}."),
        "Clock: the source frame numbering runs straight through half-time (the break is not in the data). "
        "Each period starts at its first tracked frame (period_start_basis 'first_tracked_frame'), which is "
        "not the kick-off; kickoff_offset_s is the source's first KICK OFF event of the period.",
        *facts["kickoff_notes"],
        f"Ball: x and y only. {facts['ball_missing']:.1%} of frames have no tracked ball and no ball row; "
        "z and in_play are unknown (null). The source has no possession.",
        "quality_flag is empty: the source gives no per-row indication of measured, estimated or interpolated "
        f"positions. Every on-pitch player has a position on every frame. Motion is smoother than in IDSSE's "
        f"TRACAB data: on a common 1 cm grid, {facts['straight']:.1%} of moving player steps (ball "
        f"{facts['straight_ball']:.1%}) continue exactly straight at constant speed, vs "
        f"{IDSSE_STRAIGHT_1CM['players']} (ball {IDSSE_STRAIGHT_1CM['ball']}) in IDSSE. This may be source-side "
        "smoothing or interpolation, or simply less measurement noise; unknown, and not marked (see "
        "docs/datasets/metrica.md).",
        f"WARNING identical positions: on {facts['dup_frames']:,} frames two different players have exactly the "
        f"same (x, y) ({facts['dup_pairs']:,} player pairs, substitution overlaps excluded). Kept, not "
        "deduplicated.",
        "No speed in the source; speed is not computed.",
        "Match officials are not present in the source.",
        "Events: timestamp and frame come from the source's start frame (the source links every event to a "
        "tracking frame; the README says tracking and events are synchronized). Subtypes, receiver, end frame "
        "and end time are in source_event_qualifiers. FAULT RECEIVED is logged on the player who was fouled. "
        + ("source_event_id = the JSON 'index'. CARRY is not defined in the source's event-definitions PDF."
           if epts else "The source has no event IDs."),
        *facts["event_problems"],
        f"anomalies.csv (derived by us; tracking.parquet is unchanged): {facts['anomalies']['position_jump']} "
        f"position jumps > {schema.ANOMALY_JUMP_SPEED:g} m/s between consecutive frames and "
        f"{facts['anomalies']['frozen_position']} frozen stretches (identical position for >= "
        f"{schema.ANOMALY_FROZEN_MIN_S:g} s).",
        f"Raw archive: GitHub metrica-sports/sample-data, commit {metrica.archive_comment()}, folder "
        f"data/Sample_Game_{game}.",
    ]
    meta = {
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
        "pitch_length_m": float(L),
        "pitch_width_m": float(W),
        "tracking_provider": "Metrica Sports",
        "source_url": SOURCE_URL,
        "license": "none stated (do not redistribute); the README asks users to acknowledge Metrica Sports "
                   "in any public use",
        "citation": f"Metrica Sports sample data, {SOURCE_URL}",
        "notes": notes,
    }
    if epts:
        meta["score"] = "{}:{}".format(*t.meta["score"])
    return meta


# ------------------------------------------------------------------- convert

def convert(game: int, out_root: Path = OUT_ROOT) -> dict:
    gid = game_id(game)
    if game in metrica.CSV_GAMES:
        t = metrica.read_csv_tracking(game)
    elif game in metrica.EPTS_GAMES:
        t = metrica.read_epts_tracking(game)
    else:
        raise SystemExit(f"unknown sample game {game}")
    epts = t.meta["format"] == "epts"
    L, W = pitch(t)
    first = period_first_frames(t)

    players = build_players(t, gid)
    tracking = build_tracking(t, players, gid, first)
    ball = build_ball(t, gid, first)
    if epts:
        events, event_problems, ko = build_events_json(metrica.read_epts_events(game), t, players, gid, first)
        local_dir = t.meta["teams"][t.meta["local_team"]]["attack_direction_first_half"]
        p1 = {"left_to_right": True, "right_to_left": False}[local_dir]
        source_dirs = {1: p1, 2: not p1}
    else:
        events, event_problems, ko = build_events_csv(metrica.read_csv_events(game), t, players, gid, first)
        source_dirs = None
    offsets, kickoff_notes = kickoffs(ko, t, first)
    dirs = directions(tracking, f"{gid}_home", offsets, source_dirs)
    anomalies = anomaly_detection.detect(tracking, FPS)
    dup_frames, dup_pairs, sub_overlaps = identical_positions(tracking)
    facts = {"clip": clip_counts(t), "kickoff_notes": kickoff_notes, "event_problems": event_problems,
             "ball_missing": float(np.isnan(t.ball_x).mean()),
             "straight": straight_share_1cm(tracking, True), "straight_ball": straight_share_1cm(ball, False),
             "sub_overlaps": sub_overlaps, "dup_frames": dup_frames, "dup_pairs": dup_pairs,
             "anomalies": anomaly_detection.summary(anomalies), "subs": substitutions(t, players)}
    meta = build_metadata(game, gid, t, players, dirs, offsets, facts)

    out = out_root / gid
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    players.drop(columns="_col").to_csv(out / "players.csv", index=False)
    tracking.to_parquet(out / "tracking.parquet", index=False)
    ball.to_parquet(out / "ball.parquet", index=False)
    events.to_csv(out / "events.csv", index=False)
    anomalies.to_csv(out / "anomalies.csv", index=False)
    return {"game_id": gid, "tracking_rows": len(tracking), "ball_rows": len(ball), "events": len(events),
            "players": len(players), "starting": int(players.starting.sum()), "kickoff_offset_s": offsets,
            "home_attacks_positive_x": dirs,
            **{k: v for k, v in facts.items() if k not in ("kickoff_notes", "event_problems")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--game", type=int, action="append", required=True, help="sample game number (repeatable)")
    for g in ap.parse_args().game:
        print(json.dumps(convert(g), default=str))


if __name__ == "__main__":
    main()
