"""Convert IDSSE (DFL / Sportec) raw files into the standardized game format.

    python src/converters/idsse.py --game DFL-MAT-J03WMX     # one or more matches
    python src/converters/idsse.py --all                     # every match in data/raw/idsse/

Output: ``data/standardized/idsse/idsse_<match id>/`` with metadata.json,
players.csv, tracking.parquet, ball.parquet, events.csv, possession.csv and
anomalies.csv (derived by src/anomalies.py; tracking is not modified), in
the format of docs/DATA_FORMAT.md. Positions are parsed by ``src/loaders/idsse.py``
(cached as Parquet). Events are parsed here.

Conversion rules (checked against the raw files; see docs/datasets/idsse.md):
  * Clock: period start = the period's first tracking frame;
    timestamp = (N - first N of period) / 25. Frame numbers are kept as ``frame``.
  * Positions are already metres from the centre spot with standard maths axes:
    kept as they are, rounded back to the source's 1 cm after float32 caching.
  * Speed ``S`` km/h -> m/s (/ 3.6). Acceleration ``A`` (m/s², clipped by the
    source at ±8) is kept. ``D`` (undocumented) and ``M`` (match minute) are dropped.
  * quality_flag = ``measured`` for every row (no per-row flag in the source; the
    file is TRACAB "positions_raw_observed").
  * Officials (TeamId "referee") are dropped. The ball becomes ball.parquet.
  * Possession: per-frame ``BallPossession`` (1 home / 2 guest) = last team in
    possession, including dead-ball time. possession.csv = its runs (``derived``).
  * Events: EventTime (ISO, +02:00) -> UTC -> tracking clock. Events between
    periods belong to the following period (negative timestamp). Coordinates
    from X-/Y-Position (corner origin) minus half the pitch; X-/Y-Source-Position
    (13 m further from the tracked player) go into source_event_qualifiers.
    ``frame`` = CalculatedFrame or StartFrame when given. ``Delete`` entries are
    kept as event_type ``delete``: they don't say which event they retract.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src import anomalies as anomaly_detection  # noqa: E402
from src import schema  # noqa: E402
from src.loaders import idsse  # noqa: E402

DATASET = "idsse"
OUT_ROOT = REPO_ROOT / "data" / "standardized" / DATASET
FPS = idsse.FPS
KMH_TO_MS = 1 / 3.6
LOCAL_TZ = ZoneInfo("Europe/Berlin")

SOURCE_INFO = {
    "tracking_type": "stadium_optical",
    "tracking_provider": "TRACAB Gen5 (ChyronHego) via DFL / Sportec Solutions",
    "source_url": "https://doi.org/10.6084/m9.figshare.28196177",
    "license": "CC BY 4.0",
    "citation": ("Bassek, Rein, Weber & Memmert (2025). An integrated dataset of spatiotemporal "
                 "and event data in elite soccer. Scientific Data. "
                 "https://doi.org/10.1038/s41597-025-04505-y"),
}

# Attributes searched (outer element first) for an event's team and main player.
EVENT_TEAM_ATTRS = ("Team", "WinnerTeam")
EVENT_PLAYER_ATTRS = ("Player", "Winner", "PlayerOut")
EVENT_FRAME_ATTRS = ("CalculatedFrame", "StartFrame")
EVENT_ATTRS_AS_COLUMNS = {"MatchId", "EventId", "EventTime", "X-Position", "Y-Position"}


def sid(source_id: str) -> str:
    """Dataset-prefixed standardized ID."""
    return f"{DATASET}_{source_id}"


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


class PeriodClock:
    """Maps frame numbers and UTC times onto (period, seconds since the period's first frame)."""

    def __init__(self, parse_stats: dict, last_frames: dict[int, int]):
        self.first_frame = {int(p): v["frame"] for p, v in parse_stats["period_start"].items()}
        self.start_utc = {int(p): datetime.fromisoformat(v["utc"]) for p, v in parse_stats["period_start"].items()}
        self.periods = sorted(self.first_frame)
        self.end_utc = {p: self.start_utc[p] + pd.Timedelta(seconds=(last_frames[p] - self.first_frame[p]) / FPS)
                        for p in self.periods}

    def frame_seconds(self, period: pd.Series, frame: pd.Series) -> pd.Series:
        return (frame - period.map(self.first_frame)) / FPS

    def locate(self, t: datetime) -> tuple[int, float]:
        """Period an event at UTC time ``t`` belongs to, and its timestamp in that period.

        Before a period's last frame -> that period (negative if before its start, which
        puts between-period events into the following period). After the last period
        ends -> the last period.
        """
        for p in self.periods:
            if t <= self.end_utc[p]:
                break
        return p, round((t - self.start_utc[p]).total_seconds(), 3)


def home_attacks_positive_x(tracking: pd.DataFrame, home_id: str) -> dict[int, bool]:
    """From kick-off: at each period's first frame, the home team stands in its own half."""
    first = tracking[tracking.timestamp == 0]
    out = {}
    for p, g in first.groupby("period"):
        mean_x = g.loc[g.team_id == home_id, "x"].mean()
        if not abs(mean_x) > 3:
            raise ValueError(f"period {p}: can't infer direction from kick-off (home mean x {mean_x:.1f})")
        out[int(p)] = bool(mean_x < 0)
    return out


def kickoff_directions(events_root: ET.Element, home_source_id: str, clock: PeriodClock) -> dict[int, bool]:
    """Cross-check from the KickOff events' TeamLeft (the team at negative x attacks +x)."""
    out = {}
    for ev in events_root.iter("Event"):
        ko = ev.find("KickOff")
        if ko is None or ko.get("GameSection") is None or ko.get("TeamLeft") is None:
            continue
        period = idsse.SECTIONS[ko.get("GameSection")]
        out[period] = ko.get("TeamLeft") == home_source_id
    return out


def kickoff_offsets(ball: pd.DataFrame) -> tuple[dict[int, float], list[str]]:
    """Kick-off offset per period, plus notes where the ball contradicts it.

    The offset is 0 by the source's definition: each half's tracking spans exactly the
    official half length in the match information, so frame 0 is DFL's official start
    of the half. Physically the ball is not always on the centre spot at that frame
    (checked on all 7 matches: in 10 of 14 halves the kick-off pass is already
    0.1–0.4 s underway; 2 halves start with a misplaced dead ball). Each such period
    gets a note; no physical offset is estimated.
    """
    offsets, notes = {}, []
    for p, g in ball.sort_values("timestamp").groupby("period"):
        first = g.iloc[0]
        offsets[int(p)] = 0.0
        dist = float(np.hypot(first.x, first.y))
        if dist > 1.0:
            state = (f"in play and moving at {first.speed:.0f} m/s: the kick-off pass appears to have started "
                     "just before the first frame") if first.in_play and first.speed > 1 else "ball dead"
            notes.append(f"Period {int(p)}: kickoff_offset_s = 0 is DFL's official half start; at that first "
                         f"frame the ball is {dist:.1f} m from the centre spot ({state}).")
    return offsets, notes


def build_tracking(game_id: str, players: pd.DataFrame, info: dict, clock: PeriodClock) -> pd.DataFrame:
    team_of = {pid: sid(meta["team_id"]) for pid, meta in info["players"].items()}
    person = players.person_id.astype(str)
    df = pd.DataFrame({
        "game_id": game_id,
        "period": players.period.astype("int16"),
        "timestamp": clock.frame_seconds(players.period, players.frame).round(3),
        "player_id": DATASET + "_" + person,
        "team_id": person.map(team_of),
        "x": players.x.astype("float64").round(2),
        "y": players.y.astype("float64").round(2),
        "speed": players.speed.astype("float64").round(2) * KMH_TO_MS,
        "quality_flag": "measured",
        "frame": players.frame.astype("int64"),
        "acceleration": players.accel.astype("float64").round(2),
    })
    if df.team_id.isna().any():
        raise ValueError("tracked person missing from match information")
    return df.sort_values(list(schema.TRACKING_SORT), kind="stable").reset_index(drop=True)


def build_ball(game_id: str, ball: pd.DataFrame, info: dict, clock: PeriodClock) -> pd.DataFrame:
    if not set(ball.status.unique()) <= {0, 1} or not set(ball.possession.unique()) <= {1, 2, -1}:
        raise ValueError(f"unexpected BallStatus / BallPossession values: "
                         f"{ball.status.unique()}, {ball.possession.unique()}")
    possession = ball.possession.map({1: sid(info["home_team_id"]), 2: sid(info["guest_team_id"])})
    df = pd.DataFrame({
        "game_id": game_id,
        "period": ball.period.astype("int16"),
        "timestamp": clock.frame_seconds(ball.period, ball.frame).round(3),
        "x": ball.x.astype("float64").round(2),
        "y": ball.y.astype("float64").round(2),
        "z": ball.z.astype("float64").round(2),
        "in_play": ball.status == 1,
        "frame": ball.frame.astype("int64"),
        "speed": ball.speed.astype("float64").round(2) * KMH_TO_MS,
        "possession_team_id": possession,  # NaN where the source has no value (-1)
        "quality_flag": "measured",
    })
    return df.sort_values(["period", "timestamp"], kind="stable").reset_index(drop=True)


def build_possession(ball: pd.DataFrame) -> pd.DataFrame:
    """Runs of the per-frame possession flag, as [start_time, end_time) intervals."""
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


def build_players(tracking: pd.DataFrame, info: dict) -> pd.DataFrame:
    appeared = set(tracking.player_id.unique())
    rows = []
    for pid, meta in info["players"].items():
        if sid(pid) not in appeared:
            continue
        rows.append({"player_id": sid(pid), "team_id": sid(meta["team_id"]), "source_player_id": pid,
                     "name": meta["full_name"] or meta["name"], "jersey_number": meta["jersey"],
                     "position": meta["position"], "starting": "true" if meta["starting"] else "false"})
    df = pd.DataFrame(rows, columns=schema.columns("players.csv"))
    return df.sort_values(["team_id", "jersey_number"]).reset_index(drop=True)


def _first_attr(elements: list[ET.Element], names: tuple[str, ...]) -> str | None:
    for name in names:
        for el in elements:
            if el.get(name):
                return el.get(name)
    return None


def build_events(root: ET.Element, info: dict, clock: PeriodClock) -> pd.DataFrame:
    half_l, half_w = info["pitch_length"] / 2, info["pitch_width"] / 2
    rows = []
    for ev in root.iter("Event"):
        elements = [el for el in ev.iter() if el is not ev]
        if not elements:
            raise ValueError(f"event {ev.get('EventId')} has no type element")
        top = elements[0]
        period, ts = clock.locate(datetime.fromisoformat(ev.get("EventTime")).astimezone(timezone.utc))
        section = top.get("GameSection")
        if section and idsse.SECTIONS[section] != period:
            raise ValueError(f"event {ev.get('EventId')} ({top.tag}, {section}) placed in period {period}")
        team, player = _first_attr(elements, EVENT_TEAM_ATTRS), _first_attr(elements, EVENT_PLAYER_ATTRS)
        frame = _first_attr([ev, *elements], EVENT_FRAME_ATTRS)  # attributes of <Event> itself
        has_xy = ev.get("X-Position") is not None
        qualifiers = {"event": {k: v for k, v in ev.attrib.items() if k not in EVENT_ATTRS_AS_COLUMNS},
                      "elements": [[el.tag, dict(el.attrib)] for el in elements]}
        rows.append({
            "period": period,
            "timestamp": ts,
            "event_type": snake(top.tag),
            "team_id": sid(team) if team else None,
            "player_id": sid(player) if player else None,
            "source_event_type": top.tag,
            "x": round(float(ev.get("X-Position")) - half_l, 2) if has_xy else None,
            "y": round(float(ev.get("Y-Position")) - half_w, 2) if has_xy else None,
            "outcome": _first_attr(elements, ("Evaluation",)),
            "end_x": None,
            "end_y": None,
            "source_event_id": ev.get("EventId"),
            "frame": int(frame) if frame else None,
            "source_event_qualifiers": json.dumps(qualifiers, ensure_ascii=False, separators=(",", ":")),
        })
    df = pd.DataFrame(rows, columns=schema.columns("events.csv"))
    df["frame"] = df["frame"].astype("Int64")
    return df.sort_values(["period", "timestamp"], kind="stable").reset_index(drop=True)


def build_metadata(game_id: str, info: dict, directions: dict[int, bool], n_deletes: int,
                   n_officials: int, n_unmatched_possession: int, anomaly_counts: dict[str, int],
                   kickoffs: dict[int, float], kickoff_notes: list[str]) -> dict:
    home, away = sid(info["home_team_id"]), sid(info["guest_team_id"])
    kickoff = datetime.fromisoformat(info["kickoff_time"]) if info.get("kickoff_time") else None
    notes = [
        f"Match officials ({n_officials}: referee and assistants) were tracked in the raw data but dropped.",
        f"The raw event feed has {n_deletes} 'Delete' entries that retract earlier events but do not "
        "identify them. They are kept as event_type 'delete'; the retracted events cannot be identified "
        "and remain in events.csv.",
        "quality_flag 'measured' = source-observed, not interpolated by us (no accuracy claim). Applied to "
        "every row: the source file is TRACAB in-stadium optical tracking ('positions_raw_observed') "
        "with no per-row flag.",
        "Possession (ball.parquet possession_team_id, possession.csv) is the source's per-frame "
        "BallPossession flag: last team in possession, including dead-ball time.",
        "Event timestamps come from the logged EventTime and are approximate (they can differ from the "
        "tracking by several seconds). The events 'frame' column (source CalculatedFrame / StartFrame), "
        "where present, is the precise alignment with tracking.",
        "Event x/y are the source X-/Y-Position, which matches tracking; X-/Y-Source-Position is kept in "
        "source_event_qualifiers.",
        "speed is the source value S converted from km/h to m/s. acceleration is the source value A "
        "(m/s²), which the source clips at ±8.",
    ]
    notes.append(
        f"anomalies.csv (derived by us; tracking.parquet is unchanged): "
        f"{anomaly_counts['position_jump']} position jumps > {schema.ANOMALY_JUMP_SPEED:g} m/s between consecutive "
        f"frames and {anomaly_counts['frozen_position']} frozen stretches (identical position for "
        f">= {schema.ANOMALY_FROZEN_MIN_S:g} s).")
    notes.extend(kickoff_notes)
    if n_unmatched_possession:
        notes.append(f"{n_unmatched_possession} ball frames have no possession value in the source.")
    return {
        "game_id": game_id,
        "source_dataset": DATASET,
        "source_game_id": info["match_id"],
        "tracking_fps_original": FPS,
        "home_team_id": home,
        "away_team_id": away,
        "tracked_team_ids": [home, away],
        "tracking_type": SOURCE_INFO["tracking_type"],
        "coordinate_system": dict(schema.COORDINATE_SYSTEM),
        "periods": [{"period": p, "home_attacks_positive_x": d, "kickoff_offset_s": kickoffs[p],
                     "period_start_basis": "source_official_start"}
                    for p, d in sorted(directions.items())],
        "competition": info["competition"],
        "season": info["season"],
        "date": kickoff.astimezone(LOCAL_TZ).date().isoformat() if kickoff else None,
        "home_team": info["home_team"],
        "away_team": info["guest_team"],
        "pitch_length_m": info["pitch_length"],
        "pitch_width_m": info["pitch_width"],
        "tracking_provider": SOURCE_INFO["tracking_provider"],
        "id_scope": "global",  # DFL PersonId / ClubId are stable across matches
        "source_url": SOURCE_INFO["source_url"],
        "license": SOURCE_INFO["license"],
        "citation": SOURCE_INFO["citation"],
        "notes": notes,
        "score": info["result"],
        "venue": info["stadium"],
    }


def count_officials(match_id: str) -> int:
    path = idsse._file(idsse.DATA_ROOT, "04_03_positions_raw_observed", match_id)
    ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if "<FrameSet " in line and 'TeamId="referee"' in line:
                ids.add(re.search(r'PersonId="([^"]+)"', line)[1])
            elif "<FrameSet " in line and "secondHalf" in line:
                break  # all officials appear in the first half's FrameSets
    return len(ids)


def convert(match_id: str, out_root: Path = OUT_ROOT) -> dict:
    game_id = sid(match_id)
    info = idsse.load_match_info(match_id)
    players, ball = idsse.load_positions(match_id)
    stats = idsse.load_parse_stats(match_id)
    clock = PeriodClock(stats, ball.groupby("period").frame.max().to_dict())

    tracking = build_tracking(game_id, players, info, clock)
    ball_df = build_ball(game_id, ball, info, clock)
    events_root = ET.parse(idsse._file(idsse.DATA_ROOT, "03_02_events_raw", match_id)).getroot()
    events = build_events(events_root, info, clock)

    anomalies = anomaly_detection.detect(tracking, FPS)
    kickoffs, kickoff_notes = kickoff_offsets(ball_df)
    directions = home_attacks_positive_x(tracking, sid(info["home_team_id"]))
    for p, d in kickoff_directions(events_root, info["home_team_id"], clock).items():
        if directions.get(p) != d:
            raise ValueError(f"period {p}: kick-off positions and KickOff event disagree on direction")

    meta = build_metadata(game_id, info, directions,
                          n_deletes=int((events.event_type == "delete").sum()),
                          n_officials=count_officials(match_id),
                          n_unmatched_possession=int(ball_df.possession_team_id.isna().sum()),
                          anomaly_counts=anomaly_detection.summary(anomalies),
                          kickoffs=kickoffs, kickoff_notes=kickoff_notes)

    out = out_root / game_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    build_players(tracking, info).to_csv(out / "players.csv", index=False)
    tracking.to_parquet(out / "tracking.parquet", index=False)
    ball_df.to_parquet(out / "ball.parquet", index=False)
    events.to_csv(out / "events.csv", index=False)
    build_possession(ball_df).to_csv(out / "possession.csv", index=False)
    anomalies.to_csv(out / "anomalies.csv", index=False)
    return {"game_id": game_id, "tracking_rows": len(tracking), "ball_rows": len(ball_df),
            "events": len(events), **anomaly_detection.summary(anomalies),
            "out": str(out.relative_to(REPO_ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--game", action="append", help="source match id, e.g. DFL-MAT-J03WMX (repeatable)")
    group.add_argument("--all", action="store_true", help="convert every match in data/raw/idsse/")
    args = ap.parse_args()
    for match_id in (idsse.match_ids() if args.all else args.game):
        print(convert(match_id), flush=True)


if __name__ == "__main__":
    main()
