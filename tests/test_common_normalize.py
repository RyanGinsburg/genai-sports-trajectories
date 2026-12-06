"""src/common/normalize.py: home attacks +x everywhere; undetermined -> flag, not a guess.

    .venv/bin/python tests/test_common_normalize.py
"""

from __future__ import annotations

import copy
import sys

import numpy as np

from common_fixtures import need_games, run, synthetic_match
from src.common.load import list_game_ids, load_match
from src.common.normalize import Y_SIGN_UNCONFIRMED_DATASETS, attack_direction, normalize_match, random_mirror


def test_synthetic_rotation():
    m = synthetic_match()
    n, info = normalize_match(m)
    assert info.determined and info.home_sign == {1: 1, 2: -1}
    p2 = m.tracking.period == 2
    assert np.allclose(n.tracking.x[p2], -m.tracking.x[p2]) and np.allclose(n.tracking.y[p2], -m.tracking.y[p2])
    assert np.allclose(n.tracking.x[~p2], m.tracking.x[~p2])
    assert np.allclose(n.ball.x[n.ball.period == 2], -m.ball.x[m.ball.period == 2])
    assert n.direction_normalized and not m.direction_normalized


def test_undetermined_returns_flag():
    m = synthetic_match()
    m.metadata = copy.deepcopy(m.metadata)
    del m.metadata["periods"][1]["home_attacks_positive_x"]
    n, info = normalize_match(m)
    assert not info.determined and n is m and "missing" in info.reason
    m2 = synthetic_match(home_attacks_pos_x=(True, False))
    m2.metadata = copy.deepcopy(m2.metadata)
    m2.metadata["periods"][0]["home_attacks_positive_x"] = False      # contradicts the data
    n2, info2 = normalize_match(m2)
    assert not info2.determined and n2 is m2 and "disagrees" in info2.reason


def test_real_matches_home_attacks_plus_x():
    for gid in list_game_ids():
        m = load_match(gid, tracking_columns=[])
        n, info = normalize_match(m)
        assert info.determined, (gid, info.reason)
        for p in (1, 2):
            t = n.tracking[n.tracking.period == p]
            assert t[t.team_id == n.home_team_id].x.mean() < t[t.team_id == n.away_team_id].x.mean(), (gid, p)
        assert info.y_sign_confirmed == (m.dataset not in Y_SIGN_UNCONFIRMED_DATASETS), gid


def test_wcsf_y_sign_flag_matches_notes():
    need_games("wcsf_groningen_match1")
    m = load_match("wcsf_groningen_match1", tracking_columns=[])
    assert any("y sign unconfirmed" in s.lower() for s in m.metadata["notes"])
    assert attack_direction(m).y_sign_confirmed is False


def test_rotation_keeps_handedness():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=2), rng.normal(size=2)
    cross = a[0] * b[1] - a[1] * b[0]
    assert np.isclose((-a[0]) * (-b[1]) - (-a[1]) * (-b[0]), cross)


def test_random_mirror():
    xy = np.arange(12, dtype=float).reshape(3, 2, 2)
    flipped, out = random_mirror(np.random.default_rng(1), xy, p=1.0)
    assert flipped and np.array_equal(out[..., 0], xy[..., 0]) and np.array_equal(out[..., 1], -xy[..., 1])
    flipped, out = random_mirror(np.random.default_rng(1), xy, p=0.0)
    assert not flipped and out is xy


if __name__ == "__main__":
    sys.exit(run([test_synthetic_rotation, test_undetermined_returns_flag, test_real_matches_home_attacks_plus_x,
                  test_wcsf_y_sign_flag_matches_notes, test_rotation_keeps_handedness, test_random_mirror]))
