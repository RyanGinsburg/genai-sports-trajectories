"""Kinematic baselines (no learning). Arrays: history (..., T_in, P, 2) at rate_hz.

constant_velocity: v = (p[-1] - p[-1 - k]) / vel_window_s with k = vel_window_s * rate_hz
                   (the last 1 s of the input by default); prediction j (1-based) is
                   p[-1] + v * j / rate_hz.
stand_still:       every predicted frame = p[-1].
Missing inputs propagate as NaN. Off-grid windows raise ValueError (e.g. 1 s at 2.5 Hz).
"""

from __future__ import annotations

import numpy as np

from src.common.resample import frames_for


def constant_velocity(history: np.ndarray, horizon_frames: int, rate_hz: float,
                      vel_window_s: float = 1.0) -> np.ndarray:
    h = np.asarray(history, dtype=float)
    k = frames_for(vel_window_s, rate_hz)
    if k < 1 or k >= h.shape[-3]:
        raise ValueError(f"velocity window {k} frames needs more than {k} input frames (have {h.shape[-3]})")
    p0 = h[..., -1, :, :]
    v = (p0 - h[..., -1 - k, :, :]) / vel_window_s
    j = np.arange(1, horizon_frames + 1) / rate_hz
    return p0[..., None, :, :] + v[..., None, :, :] * j[:, None, None]


def stand_still(history: np.ndarray, horizon_frames: int) -> np.ndarray:
    h = np.asarray(history, dtype=float)
    p0 = h[..., -1:, :, :]
    return np.repeat(p0, horizon_frames, axis=-3)
