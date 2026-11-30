"""IDSSE-only allowlist for everything that can reach a Track A training file.

CLAUDE.md: Metrica and WCSF are never prepared for upload; DataStadium is excluded
entirely. The allowlist is the intersection of ALLOWED below and
configs/split.json["upload_allowed_datasets"], so loosening one of them alone does nothing.
"""

from __future__ import annotations

from src.common.splits import load_manifest

ALLOWED = frozenset({"idsse"})
FORBIDDEN = ("metrica", "wcsf", "datastadium")   # substrings, checked case-insensitively


class NotAllowedError(AssertionError):
    pass


def allowed_datasets() -> frozenset[str]:
    return ALLOWED & frozenset(load_manifest().get("upload_allowed_datasets", []))


def dataset_of(game_id: str) -> str:
    """Dataset folder name from a game_id prefix (idsse_DFL-MAT-... -> idsse)."""
    return game_id.split("_", 1)[0].lower()


def assert_allowed(game_id: str, dataset: str | None = None) -> None:
    """Raise NotAllowedError unless both the game_id prefix and the dataset are allowed."""
    gid = str(game_id)
    low = gid.lower() + " " + str(dataset or "").lower()
    if any(f in low for f in FORBIDDEN):
        raise NotAllowedError(f"{gid!r} (dataset {dataset!r}) is excluded from Track A")
    ok = allowed_datasets()
    ds_prefix = dataset_of(gid)
    if ds_prefix not in ok or (dataset is not None and dataset not in ok):
        raise NotAllowedError(f"{gid!r} (dataset {dataset!r}) is not in the Track A allowlist {sorted(ok)}")


def assert_record_allowed(rec: dict) -> None:
    """A training/sample record must carry game_id and dataset, both allowed."""
    if "game_id" not in rec or "dataset" not in rec:
        raise NotAllowedError(f"record {rec.get('id')!r} lacks game_id/dataset")
    assert_allowed(rec["game_id"], rec["dataset"])
