"""Load one standardized match (docs/DATA_FORMAT.md, frozen schema) by game_id.

    from src.common.load import load_match
    m = load_match("idsse_DFL-MAT-J03WMX")
    m.tracking, m.ball, m.events, m.possession, m.players, m.metadata, m.anomalies

Reads only data/standardized/<dataset>/<game_id>/. Optional files that are absent
(e.g. WCSF has no events.csv, Metrica no possession.csv) are returned as None.
Units are the schema's: metres, seconds, pitch-centre origin, original frame rate and
original attack direction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import schema

REPO_ROOT = Path(__file__).resolve().parents[2]
STD_ROOT = REPO_ROOT / "data" / "standardized"

# The standardized datasets of Phase 2. DataStadium is excluded entirely (docs/history/PROJECT_PLAN.md).
DATASETS = ("idsse", "metrica", "wcsf_groningen")
EXCLUDED_DATASET_MARKERS = ("datastadium",)


@dataclass
class Match:
    """One standardized match held in memory. Tables are pandas DataFrames.

    rate_hz              sampling rate of tracking/ball as held now (native until resampled)
    direction_normalized True once normalize.normalize_match has rotated the coordinates
    """

    game_id: str
    dataset: str
    metadata: dict
    players: pd.DataFrame
    tracking: pd.DataFrame
    ball: pd.DataFrame | None
    events: pd.DataFrame | None
    possession: pd.DataFrame | None
    anomalies: pd.DataFrame | None
    rate_hz: float = 0.0
    direction_normalized: bool = False
    info: dict = field(default_factory=dict)

    @property
    def fps(self) -> float:
        """Native frame rate (metadata tracking_fps_original)."""
        return float(self.metadata["tracking_fps_original"])

    @property
    def home_team_id(self) -> str:
        return self.metadata["home_team_id"]

    @property
    def away_team_id(self) -> str:
        return self.metadata["away_team_id"]

    def copy(self, **changes) -> "Match":
        """Shallow copy with some fields replaced (tables are not deep-copied)."""
        return replace(self, **changes)


def _check_not_excluded(name: str) -> None:
    if any(m in name.lower() for m in EXCLUDED_DATASET_MARKERS):
        raise ValueError(f"{name}: DataStadium files are excluded from Phase 2")


def list_game_ids(datasets: tuple[str, ...] = DATASETS) -> list[str]:
    """All game_ids present under data/standardized/ for the given datasets, sorted."""
    out = []
    for ds in datasets:
        _check_not_excluded(ds)
        out += [p.name for p in (STD_ROOT / ds).glob("*") if p.is_dir() and (p / "metadata.json").exists()]
    return sorted(out)


def game_dir(game_id: str) -> Path:
    """data/standardized/<dataset>/<game_id>/ for a game_id; raises if not found or ambiguous."""
    _check_not_excluded(game_id)
    hits = [STD_ROOT / ds / game_id for ds in DATASETS if (STD_ROOT / ds / game_id / "metadata.json").exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"{game_id}: found {len(hits)} standardized folders under {STD_ROOT}")
    return hits[0]


def _check_columns(df: pd.DataFrame, table: str, path: Path) -> None:
    missing = [c for c in schema.TABLES[table]["required"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing} (docs/DATA_FORMAT.md)")


def load_match(game_id: str, tracking_columns: list[str] | None = None) -> Match:
    """Load all files of one standardized match.

    tracking_columns: optional subset of tracking.parquet columns to read (saves memory;
    the required schema columns are always added).
    """
    gdir = game_dir(game_id)
    meta = json.loads((gdir / "metadata.json").read_text(encoding="utf-8"))
    missing_meta = [k for k in schema.METADATA["required"] if k not in meta]
    if missing_meta:
        raise ValueError(f"{gdir}/metadata.json: missing required fields {missing_meta}")
    for f in schema.REQUIRED_FILES:
        if not (gdir / f).exists():
            raise FileNotFoundError(f"{gdir}: required file {f} missing")

    players = pd.read_csv(gdir / "players.csv", dtype={"source_player_id": str, "player_id": str, "team_id": str})
    _check_columns(players, "players.csv", gdir)
    cols = None
    if tracking_columns is not None:
        req = list(schema.TABLES["tracking.parquet"]["required"])
        cols = req + [c for c in tracking_columns if c not in req]
    tracking = pd.read_parquet(gdir / "tracking.parquet", columns=cols)
    _check_columns(tracking, "tracking.parquet", gdir)

    def opt(fn: str) -> pd.DataFrame | None:
        p = gdir / fn
        if not p.exists():
            return None
        df = pd.read_parquet(p) if fn.endswith(".parquet") else pd.read_csv(p, dtype={"source_event_id": str})
        _check_columns(df, fn, gdir)
        return df

    return Match(
        game_id=meta["game_id"], dataset=gdir.parent.name, metadata=meta, players=players,
        tracking=tracking, ball=opt("ball.parquet"), events=opt("events.csv"),
        possession=opt("possession.csv"), anomalies=opt("anomalies.csv"),
        rate_hz=float(meta["tracking_fps_original"]),
    )


def frame_index(timestamp, fps: float) -> np.ndarray:
    """Integer frame index within a period on the native grid: round(timestamp * fps).

    The schema's timestamp is seconds since the period's first tracking frame, so
    index 0 is that frame (not necessarily the kick-off).
    """
    return np.rint(np.asarray(timestamp, dtype=float) * fps).astype(np.int64)
