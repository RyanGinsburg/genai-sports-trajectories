"""Kinematic baselines on masked history (design §6). At r0 they equal src.common.baselines.

history (..., T, P, 2), observed (..., T, P) bool. Anchor t_a = last observed frame.
Constant velocity: v from p[t_a] and the latest observed frame <= t_a - k (k = 1 s of
frames), else the earliest observed frame < t_a; one observation -> v = 0. Prediction for
horizon frame j (1-based, absolute index T-1+j) = p[t_a] + v * (T-1+j - t_a) / rate_hz.
"""

from __future__ import annotations

import numpy as np

from src.common.resample import frames_for


def anchor_frames(observed: np.ndarray, k: int):
    """(t_a, t_b) per (..., P); t_b = -1 when there is no second observation."""
    obs = np.asarray(observed, bool)
    T = obs.shape[-2]
    if not obs.any(axis=-2).all():
        raise ValueError("every agent needs at least one observed history frame")
    idx = np.arange(T).reshape((T, 1))
    t_a = (T - 1) - np.argmax(obs[..., ::-1, :], axis=-2)
    c1 = obs & (idx <= t_a[..., None, :] - k)
    tb1 = np.where(c1.any(axis=-2), np.max(np.where(c1, idx, -1), axis=-2), -1)
    c2 = obs & (idx < t_a[..., None, :])
    tb2 = np.where(c2.any(axis=-2), np.min(np.where(c2, idx, T), axis=-2), -1)
    return t_a, np.where(tb1 >= 0, tb1, tb2)


def _take(h, t):
    return np.take_along_axis(h, t[..., None, :, None], axis=-3)[..., 0, :, :]


def masked_constant_velocity(history, observed, horizon_frames: int, rate_hz: float,
                             vel_window_s: float = 1.0) -> np.ndarray:
    h = np.asarray(history, dtype=float)
    T = h.shape[-3]
    k = frames_for(vel_window_s, rate_hz)
    t_a, t_b = anchor_frames(observed, k)
    p_a = _take(h, t_a)
    p_b = _take(h, np.maximum(t_b, 0))
    dt = np.maximum(t_a - t_b, 1)[..., None] / rate_hz
    v = np.where((t_b >= 0)[..., None], (p_a - p_b) / dt, 0.0)
    j = np.arange(1, horizon_frames + 1)
    steps = (T - 1 + j[:, None] - t_a[..., None, :]) / rate_hz          # (..., H, P)
    return p_a[..., None, :, :] + v[..., None, :, :] * steps[..., None]


def masked_stand_still(history, observed, horizon_frames: int) -> np.ndarray:
    h = np.asarray(history, dtype=float)
    t_a, _ = anchor_frames(observed, 1)
    p_a = _take(h, t_a)
    return np.repeat(p_a[..., None, :, :], horizon_frames, axis=-3)
