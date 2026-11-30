"""Movement tokenizers (design §4). Positions in metres.

Grid(r):   absolute pitch cells of side r over x in [-56, 56], y in [-38, 38], factorized per
           axis: token = (bx, by). Out-of-range values clip to the edge bins.
Displacement tokens: per-frame step (0.2 s) per axis, bins of 0.1 m over [-2.55, 2.55]
           (51 bins, index 25 = zero). Targets use error-feedback quantization from an anchor,
           so the reconstruction error stays <= 0.05 m per axis unless a step clips.
"""

from __future__ import annotations

import numpy as np

X_MIN, X_MAX = -56.0, 56.0
Y_MIN, Y_MAX = -38.0, 38.0
GRID_RESOLUTIONS = (0.5, 1.0, 2.0, 4.0)
DISP_BIN = 0.1
DISP_HALF = 25                      # bins -25..25 -> 51 bins, |step| <= 2.55 m covered
DISP_BINS = 2 * DISP_HALF + 1


class Grid:
    def __init__(self, r: float):
        self.r = float(r)
        nx, ny = (X_MAX - X_MIN) / r, (Y_MAX - Y_MIN) / r
        if abs(nx - round(nx)) > 1e-9 or abs(ny - round(ny)) > 1e-9:
            raise ValueError(f"cell {r} m does not tile the grid")
        self.nx, self.ny = int(round(nx)), int(round(ny))

    @property
    def vocab(self) -> int:
        return self.nx + self.ny

    def encode(self, xy: np.ndarray):
        """(..., 2) -> bx (...), by (...), clipped (...) bool (either axis out of range)."""
        xy = np.asarray(xy, dtype=np.float64)
        fx = np.floor((xy[..., 0] - X_MIN) / self.r).astype(np.int64)
        fy = np.floor((xy[..., 1] - Y_MIN) / self.r).astype(np.int64)
        clipped = (fx < 0) | (fx >= self.nx) | (fy < 0) | (fy >= self.ny)
        return np.clip(fx, 0, self.nx - 1), np.clip(fy, 0, self.ny - 1), clipped

    def centre(self, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
        return np.stack([X_MIN + (np.asarray(bx) + 0.5) * self.r, Y_MIN + (np.asarray(by) + 0.5) * self.r], axis=-1)

    def roundtrip(self, xy: np.ndarray) -> np.ndarray:
        bx, by, _ = self.encode(xy)
        return self.centre(bx, by)


def disp_quantize(d: np.ndarray):
    """Per-axis step (..., 2) in metres -> token index (..., 2) in 0..50, clipped (..., 2) bool."""
    k = np.rint(np.asarray(d, dtype=np.float64) / DISP_BIN).astype(np.int64)
    clipped = np.abs(k) > DISP_HALF
    return np.clip(k, -DISP_HALF, DISP_HALF) + DISP_HALF, clipped


def disp_centre(tok: np.ndarray) -> np.ndarray:
    return (np.asarray(tok) - DISP_HALF) * DISP_BIN


def disp_encode_feedback(anchor: np.ndarray, future: np.ndarray):
    """Error-feedback encoding of a trajectory after an anchor.

    anchor (..., 2) at frame t_a; future (..., H, 2) = frames t_a+1 .. t_a+H.
    Returns tokens (..., H, 2), reconstruction (..., H, 2), clipped (..., H, 2) bool.
    """
    a = np.asarray(anchor, dtype=np.float64)
    f = np.asarray(future, dtype=np.float64)
    H = f.shape[-2]
    toks = np.empty(f.shape, np.int64)
    rec = np.empty(f.shape, np.float64)
    clip = np.empty(f.shape, bool)
    p = a.copy()
    for t in range(H):
        tok, c = disp_quantize(f[..., t, :] - p)
        p = p + disp_centre(tok)
        toks[..., t, :], rec[..., t, :], clip[..., t, :] = tok, p, c
    return toks, rec, clip


def disp_decode(anchor: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Cumulative sum of the token centres from the anchor: (..., 2), (..., H, 2) -> (..., H, 2)."""
    return np.asarray(anchor, dtype=np.float64)[..., None, :] + np.cumsum(disp_centre(tokens), axis=-2)
