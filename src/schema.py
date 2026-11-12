"""The standardized game format (docs/DATA_FORMAT.md) as Python constants.

Used by every converter in ``src/converters/`` and by ``scripts/validate_dataset.py``.
The document is authoritative: change it first (with approval), then mirror the
change here.

Column kinds: ``string``, ``int``, ``float``, ``bool``.
"""

from __future__ import annotations

TRACKING_TYPES = frozenset({"stadium_optical", "video_cv", "wearable_sensor", "broadcast", "unknown"})
QUALITY_FLAGS = frozenset({"measured", "estimated", "interpolated"})
POSSESSION_SOURCES = frozenset({"provided", "derived"})
ID_SCOPES = frozenset({"global", "game"})
ANOMALY_TYPES = frozenset({"position_jump", "frozen_position"})

# anomalies.csv definitions (derived from tracking.parquet, which is never modified)
ANOMALY_JUMP_SPEED = 50.0   # m/s implied between consecutive frames -> position_jump
ANOMALY_FROZEN_MIN_S = 1.0  # identical x and y for at least this long -> frozen_position

# A team may show one extra player only on a substitution boundary frame: one player's
# last frame, another's first, at identical coordinates (Metrica keeps such an overlap).
SUB_OVERLAP_TOLERANCE_M = 0.01

# metadata "periods" entries: required and preferred keys
PERIOD_REQUIRED = {"period": (int,), "home_attacks_positive_x": (bool,)}
# kickoff_offset_s: seconds from the period's first tracking frame to the kick-off as the source
# defines it; the physical kick-off is not estimated. May be negative.
PERIOD_PREFERRED = {"kickoff_offset_s": (int, float)}
PERIOD_OPTIONAL = {"period_start_basis": (str,)}
# What a period's first tracking frame is: the source's official start of the period, or
# simply where the tracking begins (no official meaning).
PERIOD_START_BASES = frozenset({"source_official_start", "first_tracked_frame"})

COORDINATE_SYSTEM = {
    "origin": "pitch_centre",
    "units": "m",
    "x": "along pitch length",
    "y": "across pitch width",
    "y_positive": "left of +x direction (standard maths axes)",
    "direction_normalized": False,
}

REQUIRED_FILES = ("metadata.json", "players.csv", "tracking.parquet")
OPTIONAL_FILES = ("ball.parquet", "events.csv", "possession.csv", "anomalies.csv")

# metadata.json: field -> accepted Python types
METADATA = {
    "required": {
        "game_id": (str,),
        "source_dataset": (str,),
        "source_game_id": (str,),
        "tracking_fps_original": (int, float),
        "home_team_id": (str,),
        "away_team_id": (str,),
        "tracked_team_ids": (list,),
        "tracking_type": (str,),
        "coordinate_system": (dict,),
        "periods": (list,),
        "id_scope": (str,),
    },
    "preferred": {
        "competition": (str,),
        "season": (str,),
        "date": (str,),
        "home_team": (str,),
        "away_team": (str,),
        "pitch_length_m": (int, float),
        "pitch_width_m": (int, float),
        "tracking_provider": (str,),
        "source_url": (str,),
        "license": (str,),
        "citation": (str,),
        "notes": (list,),
    },
    "optional": {
        "score": (str,),
        "venue": (str,),
        # Source-side processing before delivery (we never resample or smooth).
        # tracking_fps_original stays the delivered rate.
        "source_capture_fps": (int, float),
        "resampling": (dict,),
        "smoothing": (str,),
    },
}

# table -> {"required"|"preferred"|"optional": {column: kind}}, plus the columns
# that are required to exist but may be empty.
TABLES = {
    "players.csv": {
        "required": {"player_id": "string", "team_id": "string"},
        "preferred": {"source_player_id": "string", "name": "string", "jersey_number": "int",
                      "position": "string", "starting": "bool"},
        "optional": {},
        "nullable": set(),
    },
    "tracking.parquet": {
        "required": {"game_id": "string", "period": "int", "timestamp": "float",
                     "player_id": "string", "team_id": "string", "x": "float", "y": "float"},
        "preferred": {"speed": "float", "quality_flag": "string"},
        "optional": {"frame": "int", "acceleration": "float", "orientation": "float"},
        "nullable": set(),
    },
    "ball.parquet": {
        "required": {"game_id": "string", "period": "int", "timestamp": "float", "x": "float", "y": "float"},
        "preferred": {"z": "float", "in_play": "bool"},
        "optional": {"frame": "int", "speed": "float", "possession_team_id": "string",
                     "quality_flag": "string"},
        # A tracked ball always has x and y; its height or in-play state may be unknown.
        # Frames with no tracked ball still have no row.
        "nullable": {"z", "in_play"},
    },
    "events.csv": {
        "required": {"period": "int", "timestamp": "float", "event_type": "string",
                     "team_id": "string", "player_id": "string"},
        "preferred": {"source_event_type": "string", "x": "float", "y": "float"},
        "optional": {"outcome": "string", "end_x": "float", "end_y": "float",
                     "source_event_id": "string", "frame": "int", "source_event_qualifiers": "string"},
        "nullable": {"team_id", "player_id"},
    },
    "anomalies.csv": {
        "required": {"anomaly_type": "string", "period": "int", "player_id": "string",
                     "start_time": "float", "end_time": "float"},
        "preferred": {"start_frame": "int", "end_frame": "int", "jump_m": "float",
                      "implied_speed_ms": "float", "duration_s": "float"},
        "optional": {"source": "string"},
        "nullable": set(),
    },
    "possession.csv": {
        "required": {"period": "int", "start_time": "float", "end_time": "float", "team_id": "string"},
        "preferred": {},
        "optional": {"source": "string"},
        "nullable": set(),
    },
}

TRACKING_SORT = ("period", "timestamp", "player_id")


def columns(table: str) -> list[str]:
    """All schema columns of a table, in document order."""
    spec = TABLES[table]
    return [*spec["required"], *spec["preferred"], *spec["optional"]]
