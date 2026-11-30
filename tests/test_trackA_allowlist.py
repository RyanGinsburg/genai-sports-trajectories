"""Track A IDSSE-only allowlist (src/trackA/allowlist.py).

    .venv/bin/python tests/test_trackA_allowlist.py
"""

from __future__ import annotations

import sys

from common_fixtures import run, synthetic_match
from src.common import splits
from src.trackA.allowlist import ALLOWED, NotAllowedError, allowed_datasets, assert_allowed, assert_record_allowed
from src.trackA.clips import VIEW, clips_from_match, split_games

BAD = ["metrica_sample_game_1", "metrica_sample_game_3", "wcsf_groningen_match1", "datastadium_2019091001",
       "DataStadium_x", "idsse_but_metrica", "syn_match", ""]


def _raises(fn, *a):
    try:
        fn(*a)
    except NotAllowedError:
        return True
    return False


def test_allowlist_is_idsse_only():
    assert ALLOWED == frozenset({"idsse"})
    assert allowed_datasets() == frozenset({"idsse"})
    assert splits.load_manifest()["upload_allowed_datasets"] == ["idsse"]


def test_forbidden_ids_raise():
    for g in BAD:
        assert _raises(assert_allowed, g), g
    assert _raises(assert_allowed, "idsse_DFL-MAT-J03WMX", "metrica")      # dataset field must agree
    assert _raises(assert_allowed, "idsse_DFL-MAT-J03WMX", "wcsf_groningen")
    assert_allowed("idsse_DFL-MAT-J03WMX", "idsse")


def test_records_need_allowed_ids():
    assert_record_allowed({"id": "a", "game_id": "idsse_DFL-MAT-J03WMX", "dataset": "idsse"})
    for rec in ({"id": "b", "game_id": "metrica_sample_game_1", "dataset": "metrica"},
                {"id": "c", "game_id": "idsse_DFL-MAT-J03WMX", "dataset": "wcsf_groningen"},
                {"id": "d", "game_id": "idsse_DFL-MAT-J03WMX"}):
        assert _raises(assert_record_allowed, rec), rec


def test_every_track_a_split_is_idsse():
    v = splits.view(VIEW)
    for sp in ("train", "val", "test"):
        games = split_games(sp)
        assert games == v[sp] and games and all(g.startswith("idsse_") for g in games), (sp, games)


def test_clip_builder_rejects_other_datasets():
    m = synthetic_match(fps=10, n_frames=200)                      # dataset "syn"
    assert _raises(clips_from_match, m, "train")
    m2 = m.copy(game_id="metrica_sample_game_1", dataset="metrica")
    assert _raises(clips_from_match, m2, "train")


if __name__ == "__main__":
    sys.exit(run([test_allowlist_is_idsse_only, test_forbidden_ids_raise, test_records_need_allowed_ids,
                  test_every_track_a_split_is_idsse, test_clip_builder_rejects_other_datasets]))
