"""Parse the Metrica Sports sample data straight from the raw archive.

    python src/loaders/metrica.py          # print a short summary of every game

Raw input: ``data/raw/metrica/sample-data-master.zip`` (the GitHub archive of
metrica-sports/sample-data), read in place. Nothing is unpacked or modified.

Values are returned exactly as the source gives them: normalized 0-1
coordinates with (0, 0) at the top-left corner and y increasing downwards,
``NaN`` where the source has ``NaN``. Conversion to the standardized format is
done in ``src/converters/metrica.py``. Findings behind this parser are in
docs/datasets/metrica.md.

* Games 1 and 2 (CSV): one tracking file per team with three header rows (team,
  per-player number, column labels), then Period, Frame, Time [s], x/y per player
  and the ball's x/y (duplicated in both files). Events in a separate CSV.
* Game 3 (FIFA EPTS): metadata XML whose DataFormatSpecifications give the player
  order of each frame range (the order changes at every substitution), a text
  file ``frame:x,y;x,y;...:ball_x,ball_y``, and events as JSON.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = REPO_ROOT / "data" / "raw" / "metrica" / "sample-data-master.zip"
PREFIX = "sample-data-master/data"
FPS = 25.0
CSV_GAMES = (1, 2)
EPTS_GAMES = (3,)


@dataclass
class Tracking:
    """Wide tracking for one game: one row per frame, raw normalized coordinates."""
    frame: np.ndarray                 # source frame numbers
    period: np.ndarray                # source period (1, 2)
    players: pd.DataFrame             # side ('home'/'away'), label, number, team_source_id
    x: np.ndarray                     # (frames, players), NaN = not on the pitch
    y: np.ndarray
    ball_x: np.ndarray
    ball_y: np.ndarray
    meta: dict = field(default_factory=dict)


def _open(member: str) -> bytes:
    with zipfile.ZipFile(ARCHIVE) as z:
        return z.read(f"{PREFIX}/{member}")


def archive_comment() -> str:
    """The GitHub archive stores the source commit hash as the zip comment."""
    with zipfile.ZipFile(ARCHIVE) as z:
        return z.comment.decode("ascii", "replace").strip()


# ------------------------------------------------------------------ CSV games

def _csv_team(game: int, side: str) -> tuple[pd.DataFrame, list[dict], np.ndarray]:
    raw = _open(f"Sample_Game_{game}/Sample_Game_{game}_RawTrackingData_{side.title()}_Team.csv")
    teams, numbers, labels = csv.reader(raw.decode("ascii").splitlines()[:3])
    if labels[:3] != ["Period", "Frame", "Time [s]"]:
        raise ValueError(f"game {game} {side}: unexpected header {labels[:3]}")
    players, i = [], 3
    while i < len(labels):
        if labels[i] == "":
            i += 1
            continue
        if labels[i] != "Ball":
            if teams[i] != side.title():
                raise ValueError(f"game {game} {side}: column {i} belongs to {teams[i]!r}")
            players.append({"side": side, "label": labels[i], "number": int(numbers[i]), "col": i})
        i += 2
    data = pd.read_csv(io.BytesIO(raw), skiprows=3, header=None, na_values=["NaN"])
    return data, players, np.asarray(labels)


def read_csv_tracking(game: int) -> Tracking:
    if game not in CSV_GAMES:
        raise ValueError(f"game {game} is not a CSV game")
    home, hp, hl = _csv_team(game, "home")
    away, ap, al = _csv_team(game, "away")
    if not np.array_equal(home.iloc[:, :3].to_numpy(), away.iloc[:, :3].to_numpy()):
        raise ValueError(f"game {game}: home and away files have different Period/Frame/Time")
    hb = home.iloc[:, [list(hl).index("Ball"), list(hl).index("Ball") + 1]].to_numpy(float)
    ab = away.iloc[:, [list(al).index("Ball"), list(al).index("Ball") + 1]].to_numpy(float)
    if not np.array_equal(np.nan_to_num(hb, nan=-9.0), np.nan_to_num(ab, nan=-9.0)):
        raise ValueError(f"game {game}: ball columns differ between home and away files")
    frame = home.iloc[:, 1].to_numpy(np.int64)
    if not np.all(np.diff(frame) == 1):
        raise ValueError(f"game {game}: frame numbers are not contiguous")
    if not np.allclose(home.iloc[:, 2].to_numpy(float), frame / FPS, atol=1e-6):
        raise ValueError(f"game {game}: Time [s] != Frame / {FPS}")
    xs, ys = [], []
    for df, pl in ((home, hp), (away, ap)):
        for p in pl:
            x, y = df.iloc[:, p["col"]].to_numpy(float), df.iloc[:, p["col"] + 1].to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                raise ValueError(f"game {game}: {p['label']} has x without y")
            xs.append(x)
            ys.append(y)
    players = pd.DataFrame(hp + ap).drop(columns="col")
    players["team_source_id"] = players.side  # the CSV only says Home / Away
    return Tracking(frame=frame, period=home.iloc[:, 0].to_numpy(np.int64), players=players,
                    x=np.column_stack(xs), y=np.column_stack(ys), ball_x=hb[:, 0], ball_y=hb[:, 1],
                    meta={"format": "csv", "pitch_length_m": 105.0, "pitch_width_m": 68.0})


def read_csv_events(game: int) -> pd.DataFrame:
    """Events CSV as given (game-continuous frames/times, normalized coordinates)."""
    if game not in CSV_GAMES:
        raise ValueError(f"game {game} is not a CSV game")
    return pd.read_csv(io.BytesIO(_open(f"Sample_Game_{game}/Sample_Game_{game}_RawEventsData.csv")),
                       na_values=["NaN"])


# ----------------------------------------------------------------- EPTS game

def read_epts_metadata(game: int = 3) -> dict:
    root = ET.fromstring(_open(f"Sample_Game_{game}/Sample_Game_{game}_metadata.xml"))
    md = root.find("Metadata")
    gc = md.find("GlobalConfig")
    params = {p.findtext("Name"): p.findtext("Value") for p in gc.iter("ProviderParameter")}
    session = md.find("Sessions/Session")
    score = session.find("MatchParameters/Score")
    teams = {}
    for t in md.find("Teams"):
        tp = {p.findtext("Name"): p.findtext("Value") for p in t.iter("ProviderParameter")}
        teams[t.get("id")] = {"name": t.findtext("Name"), "attack_direction_first_half": tp.get("attack_direction_first_half")}
    players = []
    for p in md.find("Players"):
        pp = {q.findtext("Name"): q.findtext("Value") for q in p.iter("ProviderParameter")}
        players.append({"player_source_id": p.get("id"), "team_source_id": p.get("teamId"), "name": p.findtext("Name"),
                        "shirt_number": int(p.findtext("ShirtNumber")), "position_type": pp.get("position_type")})
    channel = {pc.get("id"): pc.get("playerId") for pc in md.find("PlayerChannels")}
    segments = []
    for spec in root.find("DataFormatSpecifications"):
        order = [channel[r.get("playerChannelId")] for r in spec.iter("PlayerChannelRef")
                 if r.get("playerChannelId").endswith("_x")]
        segments.append({"start_frame": int(spec.get("startFrame")), "end_frame": int(spec.get("endFrame")),
                         "players": order})
    def frame_param(name):
        v = params.get(name)
        return int(v) if v else None
    return {
        "file_name": gc.findtext("FileName"), "file_date": gc.findtext("FileDate"),
        "tracking_type": gc.findtext("TrackingType"), "provider": gc.findtext("ProviderName"),
        "frame_rate": float(gc.findtext("FrameRate")),
        "periods": {1: (frame_param("first_half_start"), frame_param("first_half_end")),
                    2: (frame_param("second_half_start"), frame_param("second_half_end"))},
        "session_start": session.findtext("Start"), "competition": session.findtext("Competition"),
        "local_team": score.get("idLocalTeam"), "visiting_team": score.get("idVisitingTeam"),
        "score": (int(score.findtext("LocalTeamScore")), int(score.findtext("VisitingTeamScore"))),
        "pitch": (float(session.findtext("FieldSize/Width")), float(session.findtext("FieldSize/Height"))),
        "teams": teams, "players": players, "segments": segments,
    }


def read_epts_tracking(game: int = 3) -> Tracking:
    meta = read_epts_metadata(game)
    pl = pd.DataFrame(meta["players"])
    idx = {p: i for i, p in enumerate(pl.player_source_id)}
    lines = _open(f"Sample_Game_{game}/Sample_Game_{game}_tracking.txt").decode("ascii").split("\n")
    lines = [ln.strip() for ln in lines if ln.strip()]
    n = len(lines)
    frame = np.empty(n, np.int64)
    x = np.full((n, len(pl)), np.nan)
    y = np.full((n, len(pl)), np.nan)
    ball = np.full((n, 2), np.nan)
    segs = meta["segments"]
    s = 0
    for k, ln in enumerate(lines):
        f, body, b = ln.split(":")
        f = int(f)
        while f > segs[s]["end_frame"]:
            s += 1
        order = segs[s]["players"]
        pairs = body.split(";")
        if len(pairs) != len(order):
            raise ValueError(f"frame {f}: {len(pairs)} players, segment expects {len(order)}")
        frame[k] = f
        for pid, pr in zip(order, pairs):
            a, c = pr.split(",")
            x[k, idx[pid]], y[k, idx[pid]] = float(a), float(c)
        ball[k] = [float(v) for v in b.split(",")]
    if not np.all(np.diff(frame) == 1):
        raise ValueError("EPTS frames are not contiguous")
    period = np.zeros(n, np.int64)
    for p, (a, b) in meta["periods"].items():
        if a is not None:
            period[(frame >= a) & (frame <= b)] = p
    if (period == 0).any():
        raise ValueError(f"{int((period == 0).sum())} frames outside the metadata periods")
    side = {meta["local_team"]: "home", meta["visiting_team"]: "away"}
    players = pd.DataFrame({"side": pl.team_source_id.map(side), "label": pl.player_source_id,
                            "number": pl.shirt_number, "team_source_id": pl.team_source_id,
                            "name": pl.name, "position_type": pl.position_type})
    return Tracking(frame=frame, period=period, players=players, x=x, y=y, ball_x=ball[:, 0], ball_y=ball[:, 1],
                    meta={"format": "epts", **meta})


def read_epts_events(game: int = 3) -> list[dict]:
    return json.loads(_open(f"Sample_Game_{game}/Sample_Game_{game}_events.json"))["data"]


# ------------------------------------------------------------------ summary

def main() -> None:
    print(f"archive {ARCHIVE.relative_to(REPO_ROOT)} (commit {archive_comment()})")
    for g in (*CSV_GAMES, *EPTS_GAMES):
        t = read_csv_tracking(g) if g in CSV_GAMES else read_epts_tracking(g)
        on = ~np.isnan(t.x)
        print(f"game {g} ({t.meta['format']}): {len(t.frame):,} frames, {len(t.players)} players, "
              f"periods {sorted(set(t.period.tolist()))}, ball missing {np.isnan(t.ball_x).mean():.1%}, "
              f"players per frame {int(on.sum(1).min())}-{int(on.sum(1).max())}")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    main()
