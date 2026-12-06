"""src/common/splits.py + configs/split.json.

    .venv/bin/python tests/test_common_splits.py
"""

from __future__ import annotations

import copy
import sys

from common_fixtures import need_games, run
from src.common.load import list_game_ids
from src.common.splits import leave_one_match_out, load_manifest, split_of, validate_manifest, view

WMX, WOH = "idsse_DFL-MAT-J03WMX", "idsse_DFL-MAT-J03WOH"


def test_views_match_spec():
    io, a = view("idsse_only"), view("all11")
    idsse = [g for g in list_game_ids() if g.startswith("idsse_")]
    assert io["val"] == [WOH] and io["test"] == [WMX]
    assert sorted(io["train"]) == sorted(set(idsse) - {WMX, WOH}) and len(io["train"]) == 5
    need_games(*a["train"], *a["test"])                                     # all11 needs Metrica + WCSF
    assert a["val"] == [WOH] and sorted(a["test"]) == sorted([WMX, "metrica_sample_game_3"])
    assert sorted(a["train"]) == sorted(io["train"] + ["metrica_sample_game_1", "metrica_sample_game_2",
                                                       "wcsf_groningen_match1"])
    assert sorted(a["train"] + a["val"] + a["test"]) == list_game_ids()      # all 11, once each
    assert split_of(WMX, "all11") == "test" and split_of("metrica_sample_game_1", "idsse_only") is None


def test_overlap_and_upload_assertions():
    m = load_manifest()
    bad = copy.deepcopy(m)
    bad["views"]["all11"]["train"].append(WMX)
    try:
        validate_manifest(bad, check_files=False)
        raise RuntimeError("overlap not caught")
    except AssertionError:
        pass
    bad = copy.deepcopy(m)
    bad["views"]["idsse_only"]["train"].append("metrica_sample_game_1")
    try:
        validate_manifest(bad, check_files=False)
        raise RuntimeError("non-IDSSE match in idsse_only not caught")
    except AssertionError:
        pass
    bad = copy.deepcopy(m)
    bad["views"]["all11"]["train"].append("idsse_NOPE")
    try:
        validate_manifest(bad)
        raise RuntimeError("unknown game_id not caught")
    except FileNotFoundError:
        pass


def test_leave_one_match_out():
    v = view("all11")
    need_games(*v["train"], *v["val"], *v["test"])
    folds = list(leave_one_match_out())
    assert len(folds) == 11 and sorted(g for g, _ in folds) == list_game_ids()
    for g, f in folds:
        assert f["test"] == [g] and g not in f["train"] and len(f["train"]) == 10 and f["val"] == []
    for g, f in leave_one_match_out(val_game=WOH):
        assert WOH not in f["train"]
        assert (f["val"] == [WOH]) == (g != WOH)
        assert len(f["train"]) == (10 if g == WOH else 9)


if __name__ == "__main__":
    sys.exit(run([test_views_match_spec, test_overlap_and_upload_assertions, test_leave_one_match_out]))
