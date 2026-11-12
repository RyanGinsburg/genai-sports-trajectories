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

COORDINATE_SYSTEM = {
    "origin": "pitch_centre",
    "units": "m",
    "x": "along pitch length",
    "y": "across pitch width",
    "y_positive": "left of +x direction (standard maths axes)",
    "direction_normalized": False,
}

REQUIRED_FILES = ("metadata.json", "players.csv", "tracking.parquet")
OPTIONAL_FILES = ("ball.parquet", "events.csv", "possession.csv")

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
        "nullable": set(),
    },
    "events.csv": {
        "required": {"period": "int", "timestamp": "float", "event_type": "string",
                     "team_id": "string", "player_id": "string"},
        "preferred": {"source_event_type": "string", "x": "float", "y": "float"},
        "optional": {"outcome": "string", "end_x": "float", "end_y": "float",
                     "source_event_id": "string", "frame": "int", "source_event_qualifiers": "string"},
        "nullable": {"team_id", "player_id"},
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
