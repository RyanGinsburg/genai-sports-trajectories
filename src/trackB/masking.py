"""Missing-data masks for the 22 players x 10 history frames (design §5).

A mask is a bool array (..., T, P): True = observed. The ball is never masked.
Evaluation masks are reproducible per (fold, window, condition) and identical for every
family and seed; training masks come from the run's generator (mixture including 0%).
"""

from __future__ import annotations

import numpy as np

CONDITIONS = ("r0", "r10", "r25", "r50", "drop1s")
RATES = {"r0": 0.0, "r10": 0.10, "r25": 0.25, "r50": 0.50}
EVAL_SEED = 20261129
DROP_FRAMES = 5          # 1 s at 5 Hz
DROP_P = 0.5
T_IN, N_PLAYERS = 10, 22

# training mixture: P(no masking), P(i.i.d. rate ~ U(0, TRAIN_RATE_MAX)), P(drop1s)
TRAIN_MIX = (0.25, 0.50, 0.25)
TRAIN_RATE_MAX = 0.6


def _ensure_one(rng: np.random.Generator, obs: np.ndarray) -> np.ndarray:
    """Every player keeps at least one observed frame (unmask one random frame if needed)."""
    empty = np.flatnonzero(~obs.any(axis=0))
    for p in empty:
        obs[rng.integers(obs.shape[0]), p] = True
    return obs


def _iid(rng, rate, T, P):
    return rng.random((T, P)) >= rate


def _drop(rng, T, P):
    obs = np.ones((T, P), bool)
    for p in range(P):
        if rng.random() < DROP_P:
            s = int(rng.integers(0, T - DROP_FRAMES + 1))
            obs[s:s + DROP_FRAMES, p] = False
    return obs


def condition_mask(rng: np.random.Generator, cond: str, T: int = T_IN, P: int = N_PLAYERS) -> np.ndarray:
    if cond == "r0":
        return np.ones((T, P), bool)
    if cond in RATES:
        obs = _iid(rng, RATES[cond], T, P)
    elif cond == "drop1s":
        obs = _drop(rng, T, P)
    else:
        raise ValueError(f"unknown condition {cond!r}")
    return _ensure_one(rng, obs)


def eval_masks(fold: int, n_windows: int, cond: str, T: int = T_IN, P: int = N_PLAYERS) -> np.ndarray:
    """(W, T, P) masks, window w drawn from default_rng([EVAL_SEED, fold, w, condition index])."""
    ci = CONDITIONS.index(cond)
    out = np.ones((n_windows, T, P), bool)
    if cond == "r0":
        return out
    for w in range(n_windows):
        out[w] = condition_mask(np.random.default_rng([EVAL_SEED, fold, w, ci]), cond, T, P)
    return out


def train_mask(rng: np.random.Generator, T: int = T_IN, P: int = N_PLAYERS) -> np.ndarray:
    """One training mask from the mixture: 0% (p=0.25), i.i.d. U(0, 0.6) (p=0.5), drop1s (p=0.25)."""
    u = rng.random()
    if u < TRAIN_MIX[0]:
        return np.ones((T, P), bool)
    if u < TRAIN_MIX[0] + TRAIN_MIX[1]:
        return _ensure_one(rng, _iid(rng, rng.uniform(0.0, TRAIN_RATE_MAX), T, P))
    return _ensure_one(rng, _drop(rng, T, P))
