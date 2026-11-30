"""Track B, Gate B1: folds, tokenizers, masks, masked baselines, window cache.

    .venv/bin/python tests/test_trackB_b1.py
"""

from __future__ import annotations

import sys

import numpy as np

from common_fixtures import run
from src.common import baselines as cb
from src.common.load import list_game_ids
from src.trackB import baselines as tb
from src.trackB import masking, tokenize
from src.trackB.folds import lomo_folds, provider


def test_folds_same_provider_val():
    ids = list_game_ids()
    folds = lomo_folds()
    assert [f["test"] for f in folds] == ids and len(folds) == 11
    for f in folds:
        assert f["test"] not in f["train"] and f["val"] not in f["train"] and len(f["train"]) == 9
        if provider(f["test"]) != "wcsf_groningen":
            assert provider(f["val"]) == provider(f["test"]) and f["val"] != f["test"]
        else:
            assert f["val"] == "idsse_DFL-MAT-J03WMX"
    vals = [f["val"] for f in folds if f["provider"] != "wcsf_groningen"]
    assert sorted(vals) == sorted(g for g in ids if not g.startswith("wcsf"))   # each once


def test_grid_roundtrip_bounds():
    rng = np.random.default_rng(0)
    xy = np.stack([rng.uniform(-55.9, 55.9, 20000), rng.uniform(-37.9, 37.9, 20000)], -1)
    for r in tokenize.GRID_RESOLUTIONS:
        g = tokenize.Grid(r)
        assert (g.nx, g.ny) == (int(112 / r), int(76 / r))
        bx, by, c = g.encode(xy)
        assert not c.any()
        err = np.abs(g.centre(bx, by) - xy)
        assert err.max() <= r / 2 + 1e-9
        # mean distance to the centre of a uniform point in a square ~ 0.383 r
        assert abs(np.hypot(*err.T).mean() / r - 0.3826) < 0.01
    bx, by, c = tokenize.Grid(1.0).encode(np.array([[60.0, 0.0], [0.0, -40.0], [55.9, 37.9]]))
    assert c.tolist() == [True, True, False] and bx[0] == 111 and by[1] == 0


def test_disp_feedback_bounded():
    rng = np.random.default_rng(1)
    steps = rng.normal(0, 0.8, (500, 25, 2)).clip(-2.4, 2.4)
    anchor = rng.uniform(-40, 40, (500, 2))
    fut = anchor[:, None, :] + np.cumsum(steps, axis=1)
    tok, rec, clip = tokenize.disp_encode_feedback(anchor, fut)
    assert not clip.any() and tok.min() >= 0 and tok.max() < tokenize.DISP_BINS
    assert np.abs(rec - fut).max() <= 0.05 + 1e-9
    assert np.allclose(tokenize.disp_decode(anchor, tok), rec)
    # a clipped step is caught up afterwards
    a = np.zeros(2)
    f = np.array([[3.0, 0.0], [3.0, 0.0], [3.0, 0.0]])
    tok, rec, clip = tokenize.disp_encode_feedback(a, f)
    assert clip[0, 0] and np.abs(rec[-1] - f[-1]).max() <= 0.05 + 1e-9


def test_masks():
    m0 = masking.eval_masks(3, 50, "r0")
    assert m0.all() and m0.shape == (50, 10, 22)
    for c in masking.CONDITIONS[1:]:
        a, b = masking.eval_masks(3, 200, c), masking.eval_masks(3, 200, c)
        assert (a == b).all(), "eval masks must be reproducible"
        assert a.any(axis=1).all(), "every player keeps one observed frame"
        assert not (a == masking.eval_masks(4, 200, c)).all()
    for c, r in masking.RATES.items():
        if r:
            share = 1 - masking.eval_masks(0, 2000, c).mean()
            assert abs(share - r) < 0.01, (c, share)
    d = masking.eval_masks(0, 2000, "drop1s")
    miss = (~d).sum(axis=1)                        # per (window, player)
    assert set(np.unique(miss)) <= {0, 5} and abs((miss == 5).mean() - 0.5) < 0.02
    rng = np.random.default_rng(7)
    tm = np.stack([masking.train_mask(rng) for _ in range(4000)])
    none = tm.all(axis=(1, 2)).mean()
    assert abs(none - 0.25) < 0.03, none                # the 0% component of the mixture
    assert tm.any(axis=1).all()


def test_masked_baselines_equal_common_at_r0():
    rng = np.random.default_rng(2)
    hist = rng.normal(0, 10, (40, 10, 22, 2))
    obs = np.ones((40, 10, 22), bool)
    assert np.allclose(tb.masked_constant_velocity(hist, obs, 25, 5.0), cb.constant_velocity(hist, 25, 5.0))
    assert np.allclose(tb.masked_stand_still(hist, obs, 25), cb.stand_still(hist, 25))


def test_masked_baseline_cases():
    T, rate = 10, 5.0
    t = np.arange(T) / rate
    hist = np.zeros((1, T, 3, 2))
    hist[0, :, :, 0] = 2.0 * t[:, None]           # 2 m/s along x for all 3 agents
    obs = np.ones((1, T, 3), bool)
    obs[0, 7:, 0] = False                         # agent 0: anchor at frame 6
    obs[0, :, 1] = False
    obs[0, 4, 1] = True                           # agent 1: single observation -> v = 0
    obs[0, 3:, 2] = False                         # agent 2: anchor 2, fallback t_b = 0
    p = tb.masked_constant_velocity(hist, obs, 5, rate)
    true_x = 2.0 * (np.arange(T, T + 5) / rate)
    assert np.allclose(p[0, :, 0, 0], true_x)     # exact on linear motion from an earlier anchor
    assert np.allclose(p[0, :, 2, 0], true_x)
    assert np.allclose(p[0, :, 1, 0], hist[0, 4, 1, 0])
    s = tb.masked_stand_still(hist, obs, 5)
    assert np.allclose(s[0, :, 0, 0], hist[0, 6, 0, 0])


def test_window_cache_one_match():
    from src.trackB.data import load_windows
    d = load_windows("idsse_DFL-MAT-J03WMX", "test")
    assert d["xy"].shape == (413, 35, 22, 2) and int(d["usable"]) == 413
    assert np.isfinite(d["xy"]).all() and np.isfinite(d["ball"]).all()
    assert bool(d["y_sign_confirmed"]) and str(d["order_method"]) == "gk_label+jersey"


def test_speed_filter():
    from src.trackB.data import fast_windows, track_b_windows
    xy = np.zeros((3, 35, 22, 2), np.float32)
    xy[1, 20, 5, 0] = 2.9                         # 2.9 m in 0.2 s = 14.5 m/s: kept
    xy[1, 21:, 5, 0] = 2.9
    xy[2, 20:, 7, 1] = 3.1                        # 15.5 m/s: excluded
    assert fast_windows(xy, 5.0).tolist() == [False, False, True]
    d = track_b_windows("metrica_sample_game_2", "test")
    assert int(d["n_before_speed_filter"]) == 321 and len(d["xy"]) == 321 - int(d["n_fast"]) > 0
    assert len(d["period"]) == len(d["xy"]) == len(d["order_guessed"])
    assert not fast_windows(d["xy"], 5.0).any()


if __name__ == "__main__":
    sys.exit(run([test_folds_same_provider_val, test_grid_roundtrip_bounds, test_disp_feedback_bounded,
                  test_masks, test_masked_baselines_equal_common_at_r0, test_masked_baseline_cases,
                  test_window_cache_one_match, test_speed_filter]))
