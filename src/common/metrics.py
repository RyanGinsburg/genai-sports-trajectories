"""ADE / FDE in metres.

Arrays: pred, true (..., T, P, 2) with T predicted frames and P agents (players or
ball); mask (..., T, P) bool marks ground-truth samples that count (default: true is
not NaN). The leading axes are usually windows.

Per agent (one window, one player): ADE_i = mean displacement over its counted frames;
FDE_i = displacement at the final frame (only if the final frame counts).
Reported ADE / FDE = mean of ADE_i / FDE_i over agents ("averaged over players"),
pooling all windows. With every agent fully present this equals the mean over all
(window, frame, player) errors, i.e. the feasibility audit's definition.
"""

from __future__ import annotations

import numpy as np


def displacement(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Euclidean error per sample, shape (..., T, P)."""
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    if pred.shape != true.shape or pred.shape[-1] != 2:
        raise ValueError(f"pred {pred.shape} and true {true.shape} must match and end in 2")
    return np.linalg.norm(pred - true, axis=-1)


def _mask(true: np.ndarray, mask) -> np.ndarray:
    m = ~np.isnan(np.asarray(true, dtype=float)[..., 0]) if mask is None else np.asarray(mask, bool)
    return m


def _check(err: np.ndarray, m: np.ndarray) -> None:
    if np.isnan(err[m]).any():
        raise ValueError("prediction is NaN on a counted sample; mask it out explicitly")


def ade_per_agent(pred, true, mask=None) -> np.ndarray:
    """(..., P) mean error over counted frames; NaN where an agent has no counted frame."""
    err = displacement(pred, true)
    m = _mask(true, mask)
    _check(err, m)
    n = m.sum(axis=-2)
    s = np.where(m, err, 0.0).sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def fde_per_agent(pred, true, mask=None) -> np.ndarray:
    """(..., P) error at the final frame; NaN where the final frame does not count."""
    err = displacement(pred, true)[..., -1, :]
    m = _mask(true, mask)[..., -1, :]
    _check(err, m)
    return np.where(m, err, np.nan)


def ade(pred, true, mask=None) -> float:
    a = ade_per_agent(pred, true, mask)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def fde(pred, true, mask=None) -> float:
    f = fde_per_agent(pred, true, mask)
    return float(np.nanmean(f)) if np.isfinite(f).any() else float("nan")


def ade_fde_at(pred, true, horizon_frames, mask=None) -> dict[int, tuple[float, float]]:
    """{h: (ADE, FDE)} for prefixes of the prediction: frames 1..h of the horizon."""
    out = {}
    for h in horizon_frames:
        if not 1 <= h <= np.asarray(pred).shape[-3]:
            raise ValueError(f"horizon {h} outside 1..{np.asarray(pred).shape[-3]}")
        mk = None if mask is None else np.asarray(mask)[..., :h, :]
        out[h] = (ade(pred[..., :h, :, :], true[..., :h, :, :], mk), fde(pred[..., :h, :, :], true[..., :h, :, :], mk))
    return out
