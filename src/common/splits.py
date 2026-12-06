"""Match-level split manifest (configs/split.json) and leave-one-match-out folds.

    .venv/bin/python -m src.common.splits        # prints clip counts per split and preset

Views:
  idsse_only  train = 5 IDSSE, val = J03WOH, test = J03WMX               (Track A)
  all11       train = 5 IDSSE + Metrica G1, G2 + WCSF, val = J03WOH,
              test = J03WMX + Metrica G3                                 (Track B)
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from src.common.load import DATASETS, REPO_ROOT, STD_ROOT, game_dir, list_game_ids

SPLIT_PATH = REPO_ROOT / "configs" / "split.json"
SPLITS = ("train", "val", "test")


def load_manifest(path: Path = SPLIT_PATH) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(m)
    return m


def validate_manifest(m: dict, check_files: bool = True) -> None:
    """Every view: no match in two splits, no duplicates, every game_id exists, and the
    idsse_only view holds only datasets in upload_allowed_datasets.

    A game_id is checked on disk only if its dataset folder exists: the public repo ships
    IDSSE only (Metrica and WCSF can't be redistributed), so their matches are skipped there."""
    allowed = set(m.get("upload_allowed_datasets", []))
    for view, v in m["views"].items():
        seen: dict[str, str] = {}
        for sp in SPLITS:
            ids = v[sp]
            assert len(ids) == len(set(ids)), f"{view}/{sp}: duplicate game_ids"
            for g in ids:
                assert g not in seen, f"{view}: {g} is in both {seen[g]} and {sp}"
                seen[g] = sp
                if check_files and _dataset_present(g):
                    game_dir(g)          # raises if the match is not in data/standardized/
        if view == "idsse_only":
            bad = [g for g in seen if not any(g.startswith(ds + "_") for ds in allowed)]
            assert not bad, f"idsse_only contains non-uploadable matches {bad}"


def _dataset_present(game_id: str) -> bool:
    ds = next((d for d in DATASETS if game_id.startswith(d + "_")), None)
    return ds is None or (STD_ROOT / ds).is_dir()


def view(name: str, path: Path = SPLIT_PATH) -> dict[str, list[str]]:
    """{"train": [...], "val": [...], "test": [...]} for a view."""
    v = load_manifest(path)["views"][name]
    return {sp: list(v[sp]) for sp in SPLITS}


def split_of(game_id: str, view_name: str, path: Path = SPLIT_PATH) -> str | None:
    """'train' / 'val' / 'test', or None if the match is not in the view."""
    v = view(view_name, path)
    return next((sp for sp in SPLITS if game_id in v[sp]), None)


def leave_one_match_out(game_ids: list[str] | None = None, val_game: str | None = None
                        ) -> Iterator[tuple[str, dict[str, list[str]]]]:
    """Yield (test_game_id, {"train", "val", "test"}) folds: each match is the test set once.

    game_ids: default = all matches of the all11 view. val_game (optional) is held out of
    train in every fold where it is not the test match; in its own fold val is empty.
    """
    if game_ids is None:
        v = view("all11")
        game_ids = sorted(v["train"] + v["val"] + v["test"])
    for g in game_ids:
        val = [val_game] if val_game is not None and val_game != g else []
        train = [x for x in game_ids if x != g and x not in val]
        fold = {"train": train, "val": val, "test": [g]}
        assert not (set(train) & set(val) | set(train) & {g} | set(val) & {g})
        yield g, fold


def clip_count_table(presets: tuple[str, ...] = ("gen_20s_2p5hz", "pred_7s_5hz"),
                     views: tuple[str, ...] = ("idsse_only", "all11"), split_strides: bool = True,
                     **overrides):
    """(table, per_match) DataFrames of usable clip counts per (preset, view, split).

    split_strides=True: train uses the preset's train_stride_s (overlap), val/test its
    stride_s (no overlap). False: every split uses stride_s (the audit's no-overlap counts).
    """
    import pandas as pd

    from src.common.load import load_match
    from src.common.windows import count_windows, frame_flags, preset_params

    rows = []
    for gid in list_game_ids():
        m = load_match(gid, tracking_columns=["player_id", "team_id"])
        ff = frame_flags(m)
        cache = {}
        for p in presets:
            for vn in views:
                sp = split_of(gid, vn)
                if sp is None:
                    continue
                key = (p, sp if split_strides else None)
                if key not in cache:
                    cache[key] = count_windows(m, **{**preset_params(*key), **overrides}, _ff=ff)
                c = cache[key]
                rows.append({"preset": p, "view": vn, "split": sp, "dataset": m.dataset, "game_id": gid,
                             "windows": c.windows, "usable": c.usable})
    df = pd.DataFrame(rows)
    tab = df.pivot_table(index=["preset", "view", "split"], columns="dataset", values="usable",
                         aggfunc="sum", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    order = {s: i for i, s in enumerate(SPLITS)}
    tab = tab.reset_index().sort_values(["preset", "view", "split"], key=lambda s: s.map(order) if s.name == "split" else s)
    return tab.reset_index(drop=True), df


def main() -> None:
    import pandas as pd
    tab, per_match = clip_count_table()
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("usable clips per split (train: train_stride_s overlap; val/test: no overlap; audit filters on)")
        print(tab.to_string(index=False))
        print("\nper match")
        print(per_match[per_match.view == "all11"].pivot_table(index=["game_id", "split"], columns="preset", values="usable")
              .to_string())


if __name__ == "__main__":
    main()
