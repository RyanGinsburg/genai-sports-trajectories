"""Clip descriptors and train-only percentile thresholds (src/trackA/descriptors.py, captions.py).

    .venv/bin/python tests/test_trackA_descriptors.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_fixtures import REPO_ROOT, run
from src.trackA.captions import RULES, load_thresholds
from src.trackA.clips import clips_from_match, load_normalized
from src.trackA.descriptors import MatchContext, changes, crossings, describe, possession_proxy


def still(T=50):
    xy = np.zeros((T, 22, 2))
    xy[:, :11, 0] = np.linspace(-40, -5, 11)        # home on its own half
    xy[:, 11:, 0] = np.linspace(40, 5, 11)
    xy[:, :, 1] = np.tile(np.linspace(-20, 20, 11), 2)
    return xy


def test_counts_and_crossings():
    assert crossings(np.array([-5, -0.5, 0.5, 5, 0.9, -2, np.nan, 3])) == 3       # -5→5, 5→-2, -2→3 (band +-1 m)
    assert crossings(np.array([-0.9, 0.9, -0.9])) == 0
    assert changes(np.array([1, 1, np.nan, 0, 0, 1])) == 2


def test_speed_shape_territory_synthetic():
    xy = still()
    xy[:, 5, 0] += np.arange(50) * 0.4               # one player at 1 m/s (0.4 m per 0.4 s step)
    ball = np.tile([30.0, 0.0], (50, 1))             # ball in the home attacking third all clip
    d = describe(xy, ball, 2.5)
    assert abs(d["speed_mean"] - 1 / 22) < 1e-9 and abs(d["speed_home"] - 1 / 11) < 1e-9
    assert d["att3_home"] == 1.0 and d["att3_away"] == 0.0 and d["pressure_team"] == "home" and d["half_max"] == 1.0
    # home outfield = slots 1..10: x from -36.5 to -5 (+ moving slot 5), y from -16 to 20
    assert d["width_home"] == 36.0 and d["half_cross"] == 0
    assert d["possession_source"] == "proxy" and d["shot"] is None


def test_possession_proxy():
    xy = still(6)
    ball = np.array([[0, 60]] + [list(xy[1, 3])] * 2 + [list(xy[3, 15])] * 3, float)
    p = possession_proxy(xy, ball)
    assert np.isnan(p[0]) and list(p[1:]) == [1, 1, 0, 0, 0]
    d = describe(xy, ball, 2.5, possession=np.array([np.nan, 1, 1, 1, 0, 0.0]))
    assert d["poss_changes"] == 1 and d["poss_changes_proxy"] == 1 and d["possession_source"] == "data"


def test_real_possession_and_shots_lookup():
    m = load_normalized("idsse_DFL-MAT-J03WMX")
    ctx = MatchContext(m)
    clips = clips_from_match(m, "test")
    b = m.ball
    for c in clips[:5]:
        pos = ctx.possession(c)
        k = 17
        t = c.t_start + k / c.rate_hz
        row = b[(b.period == c.period) & np.isclose(b.timestamp, t, atol=1e-3)]
        assert len(row) == 1, (c.clip_id, t)
        assert pos[k] == (1.0 if row.possession_team_id.iloc[0] == m.home_team_id else 0.0)
    n_shot = sum(len(ctx.shots_in(c)) > 0 for c in clips)
    assert 0 < n_shot < len(clips)
    assert ctx.shots.goal.sum() == 2                  # J03WMX: two SuccessfulShot events (score 1:2)


def test_thresholds_fitted_on_train_only():
    th = load_thresholds()
    assert th["fitted_on"] == "train" and th["view"] == "idsse_only" and th["n_train_clips"] == 770
    assert th["train_games"] == ["idsse_DFL-MAT-J03WN1", "idsse_DFL-MAT-J03WOY", "idsse_DFL-MAT-J03WPY",
                                 "idsse_DFL-MAT-J03WQQ", "idsse_DFL-MAT-J03WR9"]
    cache = REPO_ROOT / "data" / "processed" / "trackA" / "descriptors_train.parquet"
    if cache.exists():                                # written by fit_caption_thresholds.py
        tr = pd.read_parquet(cache)
        assert len(tr) == 770 and set(tr.split) == {"train"}
        for lab, conds in RULES.items():
            for (col, op, pct), c in zip(conds, th["labels"][lab]["conditions"]):
                assert abs(np.percentile(tr[col].dropna(), pct) - c["value"]) < 1e-5, (lab, col)
                assert c["op"] == op and c["percentile"] == pct


if __name__ == "__main__":
    sys.exit(run([test_counts_and_crossings, test_speed_shape_territory_synthetic, test_possession_proxy,
                  test_real_possession_and_shots_lookup, test_thresholds_fitted_on_train_only]))
