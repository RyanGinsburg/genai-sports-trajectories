"""src/common/load.py on the real standardized corpus.

    .venv/bin/python tests/test_common_load.py
"""

from __future__ import annotations

import sys

from common_fixtures import need_games, run
from src import schema
from src.common.load import list_game_ids, load_match, game_dir

EXPECTED = {
    "idsse_DFL-MAT-J03WMX", "idsse_DFL-MAT-J03WN1", "idsse_DFL-MAT-J03WOH", "idsse_DFL-MAT-J03WOY",
    "idsse_DFL-MAT-J03WPY", "idsse_DFL-MAT-J03WQQ", "idsse_DFL-MAT-J03WR9",
    "metrica_sample_game_1", "metrica_sample_game_2", "metrica_sample_game_3", "wcsf_groningen_match1",
}


def test_eleven_matches():
    need_games(*EXPECTED)
    assert set(list_game_ids()) == EXPECTED, list_game_ids()


def test_seven_idsse_matches():
    assert set(list_game_ids(("idsse",))) == {g for g in EXPECTED if g.startswith("idsse_")}, list_game_ids()


def test_load_all_tables():
    """Every match present in this checkout (the public repo has the 7 IDSSE matches only)."""
    for gid in sorted(set(EXPECTED) & set(list_game_ids())):
        m = load_match(gid, tracking_columns=["quality_flag"])
        assert m.game_id == gid and m.rate_hz == m.fps
        for c in schema.TABLES["tracking.parquet"]["required"]:
            assert c in m.tracking, (gid, c)
        assert m.fps == (10.0 if m.dataset == "wcsf_groningen" else 25.0), (gid, m.fps)
        assert m.ball is not None and m.anomalies is not None
        assert (m.events is None) == (m.dataset == "wcsf_groningen"), gid
        assert (m.possession is None) == (m.dataset == "metrica"), gid
        assert set(m.tracking.period.unique()) == {1, 2}


def test_datastadium_refused():
    try:
        game_dir("datastadium_anything")
    except ValueError:
        return
    raise AssertionError("DataStadium game_id was not refused")


def test_missing_game_raises():
    try:
        load_match("idsse_DOES-NOT-EXIST")
    except FileNotFoundError:
        return
    raise AssertionError("missing game did not raise")


if __name__ == "__main__":
    sys.exit(run([test_seven_idsse_matches, test_eleven_matches, test_load_all_tables, test_datastadium_refused, test_missing_game_raises]))
