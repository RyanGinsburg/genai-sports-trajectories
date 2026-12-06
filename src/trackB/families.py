"""Representation families (design §4): input features, targets, loss masks and decoding.

Agents: 22 players (slots 0..21) + ball (slot 22). Frames: 10 history + 25 future = 35.
`prepare` works in numpy (metres in, features out); `decode` works in torch and returns the
25 future frames of the 22 players in metres. All families decode one-shot.
"""

from __future__ import annotations

import numpy as np
import torch

from src.trackB import tokenize

FAMILIES = ("A-abs", "A-disp", "G0.5", "G1", "G2", "G4", "D")
P1_FAMILIES = ("A-abs", "A-disp", "G1", "D")
SCALE_ABS = 52.5                 # m, pitch half-length (isotropic)
SCALE_DISP = tokenize.DISP_HALF * tokenize.DISP_BIN + 0.05   # 2.55 m, half-range of the Δ tokens
T_IN, T_FUT = 10, 25
T = T_IN + T_FUT
N_PLAYERS = 22
N_AGENTS = N_PLAYERS + 1
STATE_OBSERVED, STATE_MISSING, STATE_FUTURE = 0, 1, 2
DISP_MASK = tokenize.DISP_BINS   # 51


def kind(family: str) -> str:
    if family == "A-abs":
        return "abs_cont"
    if family == "A-disp":
        return "disp_cont"
    if family == "D":
        return "disp_tok"
    if family.startswith("G"):
        return "grid"
    raise ValueError(f"unknown family {family!r}")


def grid_of(family: str) -> tokenize.Grid:
    return tokenize.Grid(float(family[1:]))


def is_discrete(family: str) -> bool:
    return kind(family) in ("grid", "disp_tok")


def _base(xy, ball, obs):
    B = len(xy)
    pos = np.concatenate([np.asarray(xy, np.float64), np.asarray(ball, np.float64)[:, :, None, :]], axis=2)
    observed = np.zeros((B, T, N_AGENTS), bool)
    observed[:, :T_IN, :N_PLAYERS] = obs
    observed[:, :T_IN, N_PLAYERS] = True
    state = np.full((B, T, N_AGENTS), STATE_FUTURE, np.int64)
    state[:, :T_IN] = np.where(observed[:, :T_IN], STATE_OBSERVED, STATE_MISSING)
    if not obs.any(axis=1).all():
        raise ValueError("every player needs one observed history frame")
    t_a = (T_IN - 1) - np.argmax(obs[:, ::-1, :], axis=1)                     # (B, P)
    loss_mask = np.arange(T)[None, :, None] > t_a[:, None, :]                  # (B, T, P)
    anchor = np.take_along_axis(pos[:, :, :N_PLAYERS], t_a[:, None, :, None], axis=1)[:, 0]   # (B, P, 2)
    return pos, observed, state, t_a, loss_mask, anchor


def prepare(family: str, xy: np.ndarray, ball: np.ndarray, obs: np.ndarray) -> dict[str, np.ndarray]:
    """xy (B, 35, 22, 2) m, ball (B, 35, 2) m, obs (B, 10, 22) bool -> numpy feature/target dict."""
    k = kind(family)
    pos, observed, state, t_a, loss_mask, anchor = _base(xy, ball, obs)
    out = {"state": state, "loss_mask": loss_mask, "t_a": t_a, "anchor": anchor.astype(np.float32),
           "truth": np.asarray(xy, np.float32)[:, T_IN:]}
    m = ~observed
    if k in ("abs_cont", "disp_cont", "disp_tok"):
        a = np.where(observed[..., None], pos / SCALE_ABS, 0.0)
        out["abs"] = np.concatenate([a, m[..., None]], axis=-1).astype(np.float32)
    if k in ("disp_cont", "disp_tok"):
        step = np.zeros_like(pos)
        step[:, 1:] = pos[:, 1:] - pos[:, :-1]
        avail = np.zeros_like(observed)
        avail[:, 1:] = observed[:, 1:] & observed[:, :-1]
        if k == "disp_cont":
            dv = np.where(avail[..., None], step / SCALE_DISP, 0.0)
            out["disp"] = np.concatenate([dv, ~avail[..., None]], axis=-1).astype(np.float32)
        else:
            tok, _ = tokenize.disp_quantize(step)
            out["dx"] = np.where(avail, tok[..., 0], DISP_MASK)
            out["dy"] = np.where(avail, tok[..., 1], DISP_MASK)
    if k == "grid":
        g = grid_of(family)
        bx, by, _ = g.encode(pos)
        out["bx"] = np.where(observed, bx, g.nx)
        out["by"] = np.where(observed, by, g.ny)
    # targets (players only)
    pp = pos[:, :, :N_PLAYERS]
    if k == "abs_cont":
        out["tgt"] = (pp / SCALE_ABS).astype(np.float32)
    elif k == "disp_cont":
        st = np.zeros_like(pp)
        st[:, 1:] = pp[:, 1:] - pp[:, :-1]
        out["tgt"] = (st / SCALE_DISP).astype(np.float32)
    elif k == "grid":
        bx, by, _ = grid_of(family).encode(pp)
        out["tx"], out["ty"] = bx, by
    else:                                   # error-feedback Δ tokens from the anchor
        B = len(pp)
        tx = np.zeros((B, T, N_PLAYERS), np.int64)
        ty = np.zeros_like(tx)
        p_hat = pp[:, 0].copy()
        for t in range(T):
            tok, _ = tokenize.disp_quantize(pp[:, t] - p_hat)
            new = p_hat + tokenize.disp_centre(tok)
            p_hat = np.where((t <= t_a)[..., None], pp[:, t], new)
            tx[:, t], ty[:, t] = tok[..., 0], tok[..., 1]
        out["tx"], out["ty"] = tx, ty
    return out


def to_torch(batch: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}


def loss(family: str, out: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked mean over loss frames t_a+1..34: L1 per axis (continuous) or CE(x) + CE(y)."""
    m = b["loss_mask"].float()
    n = m.sum().clamp_min(1.0)
    if not is_discrete(family):
        return ((out["out"] - b["tgt"]).abs().sum(-1) * m).sum() / (2 * n)
    ce = torch.nn.functional.cross_entropy
    lx = ce(out["lx"].flatten(0, 2), b["tx"].flatten(), reduction="none").view_as(m)
    ly = ce(out["ly"].flatten(0, 2), b["ty"].flatten(), reduction="none").view_as(m)
    return ((lx + ly) * m).sum() / n


def _centres(family: str, n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    if kind(family) == "grid":
        g = grid_of(family)
        cx = tokenize.X_MIN + (torch.arange(g.nx, device=device) + 0.5) * g.r
        cy = tokenize.Y_MIN + (torch.arange(g.ny, device=device) + 0.5) * g.r
        return cx, cy
    c = (torch.arange(tokenize.DISP_BINS, device=device) - tokenize.DISP_HALF) * tokenize.DISP_BIN
    return c, c


@torch.no_grad()
def decode(family: str, out: dict[str, torch.Tensor], b: dict[str, torch.Tensor], mode: str = "argmax") -> torch.Tensor:
    """(B, 25, 22, 2) metres for the future frames. mode: 'argmax' or 'expected' (token families)."""
    k = kind(family)
    if k == "abs_cont":
        return out["out"][:, T_IN:] * SCALE_ABS
    if k == "disp_cont":
        steps = out["out"] * SCALE_DISP
    else:
        cx, cy = _centres(family, 0, out["lx"].device)
        if mode == "argmax":
            vx, vy = cx[out["lx"].argmax(-1)], cy[out["ly"].argmax(-1)]
        elif mode == "expected":
            vx = out["lx"].softmax(-1) @ cx
            vy = out["ly"].softmax(-1) @ cy
        else:
            raise ValueError(mode)
        v = torch.stack([vx, vy], dim=-1)
        if k == "grid":
            return v[:, T_IN:]
        steps = v
    m = b["loss_mask"].unsqueeze(-1).to(steps.dtype)                 # frames after the anchor
    pred = b["anchor"].unsqueeze(1) + torch.cumsum(steps * m, dim=1)
    return pred[:, T_IN:]
