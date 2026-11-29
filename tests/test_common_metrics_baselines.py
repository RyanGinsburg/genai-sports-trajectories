"""src/common/metrics.py and src/common/baselines.py on hand-checkable arrays.

    .venv/bin/python tests/test_common_metrics_baselines.py
"""

from __future__ import annotations

import sys

import numpy as np

from common_fixtures import run
from src.common import baselines, metrics


def test_ade_fde_known_values():
    true = np.zeros((1, 3, 2, 2))
    pred = true.copy()
    pred[0, :, 0, 0] = [1, 2, 3]          # agent 0: errors 1, 2, 3 -> ADE 2, FDE 3
    pred[0, :, 1, 1] = [0, 0, 4]          # agent 1: errors 0, 0, 4 -> ADE 4/3, FDE 4
    assert np.isclose(metrics.ade(pred, true), (2 + 4 / 3) / 2)
    assert np.isclose(metrics.fde(pred, true), 3.5)
    r = metrics.ade_fde_at(pred, true, [1, 3])
    assert np.isclose(r[1][0], 0.5) and np.isclose(r[1][1], 0.5) and np.isclose(r[3][1], 3.5)


def test_mask_and_nan():
    true = np.zeros((1, 2, 2, 2))
    pred = np.ones((1, 2, 2, 2))
    mask = np.array([[[True, False], [True, False]]])     # agent 1 never counts
    assert np.isclose(metrics.ade(pred, true, mask), np.sqrt(2))
    t2 = true.copy()
    t2[0, 1, 0] = np.nan                                  # missing ground truth -> excluded by default
    assert np.isclose(metrics.fde(pred, t2), np.sqrt(2))  # only agent 1 has a final frame
    p2 = pred.copy()
    p2[0, 0, 0] = np.nan
    try:
        metrics.ade(p2, true)
    except ValueError:
        return
    raise AssertionError("NaN prediction on a counted sample was not refused")


def test_constant_velocity_exact_on_linear_motion():
    rate = 5.0
    t = np.arange(10 + 25) / rate
    xy = np.stack([3.0 + 2.0 * t, -1.0 + 0.5 * t], axis=-1)[None, :, None, :]   # (1, 35, 1, 2)
    hist, fut = xy[:, :10], xy[:, 10:]
    pred = baselines.constant_velocity(hist, 25, rate)
    assert pred.shape == fut.shape and np.allclose(pred, fut)
    assert metrics.ade(pred, fut) < 1e-9
    still = baselines.stand_still(hist, 25)
    assert np.allclose(still, hist[:, -1:]) and np.isclose(metrics.fde(still, fut),
                                                           np.hypot(2.0, 0.5) * 25 / rate)


def test_off_grid_raises():
    hist = np.zeros((1, 10, 1, 2))
    for rate, vw in ((2.5, 1.0), (5.0, 0.3)):
        try:
            baselines.constant_velocity(hist, 5, rate, vel_window_s=vw)
        except ValueError:
            continue
        raise AssertionError(f"{vw} s at {rate} Hz did not raise")
    try:
        baselines.constant_velocity(np.zeros((1, 5, 1, 2)), 5, 5.0)   # needs > 5 input frames
    except ValueError:
        return
    raise AssertionError("too-short history accepted")


if __name__ == "__main__":
    sys.exit(run([test_ade_fde_known_values, test_mask_and_nan, test_constant_velocity_exact_on_linear_motion,
                  test_off_grid_raises]))
