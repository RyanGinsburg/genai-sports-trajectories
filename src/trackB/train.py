"""Training utilities (design §7): device, seeds, sampler, optimizer, schedule, steps, eval.

Device: MPS when available (with PYTORCH_ENABLE_MPS_FALLBACK=1 for unsupported ops), else
CPU. The sampler draws train windows uniformly with replacement, applies
normalize.random_mirror (train only) and the training mask mixture; all randomness comes
from one numpy Generator seeded by the run seed, so data order, flips and masks are the
same for every family at a given seed.
"""

from __future__ import annotations

import math
import os
import random

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.common.normalize import random_mirror  # noqa: E402
from src.trackB import families as F  # noqa: E402
from src.trackB import masking  # noqa: E402
from src.trackB.model import ModelConfig, TrajModel  # noqa: E402

DEFAULTS = {"batch": 64, "steps": 20_000, "warmup": 1_000, "lr": 3e-4, "betas": (0.9, 0.98),
            "weight_decay": 0.01, "grad_clip": 1.0}


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class Sampler:
    """Uniform sampling with replacement over pooled windows (xy (N, 35, 22, 2), ball (N, 35, 2))."""

    def __init__(self, xy: np.ndarray, ball: np.ndarray, seed: int, masking_on: bool = True, mirror: bool = True):
        self.xy, self.ball = xy, ball
        self.rng = np.random.default_rng([seed, 1729])
        self.masking_on, self.mirror = masking_on, mirror

    def batch(self, family: str, B: int) -> dict[str, np.ndarray]:
        idx = self.rng.integers(len(self.xy), size=B)
        xy = self.xy[idx].astype(np.float64)
        ball = self.ball[idx].astype(np.float64)
        if self.mirror:
            for i in range(B):
                flipped, a, b = random_mirror(self.rng, xy[i], ball[i])
                if flipped:
                    xy[i], ball[i] = a, b
        if self.masking_on:
            obs = np.stack([masking.train_mask(self.rng) for _ in range(B)])
        else:
            obs = np.ones((B, F.T_IN, F.N_PLAYERS), bool)
        return F.prepare(family, xy, ball, obs)


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas=(0.9, 0.98)):
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=betas)


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warm-up to peak, then cosine decay to 0 at `total`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_model(family: str, device, **cfg) -> TrajModel:
    """TrajModel for a family; cfg overrides ModelConfig fields (d_model, layers, heads, ffn,
    dropout, precision)."""
    return TrajModel(ModelConfig(family=family, **cfg)).to(device)


def train_step(model, opt, family: str, batch_np: dict, device, lr: float, grad_clip: float) -> float:
    """One optimizer step. Precision is part of the model config (ModelConfig.precision)."""
    for g in opt.param_groups:
        g["lr"] = lr
    b = F.to_torch(batch_np, device)
    model.train()
    loss = F.loss(family, model(b), b)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def predict(model, family: str, xy: np.ndarray, ball: np.ndarray, obs: np.ndarray, device,
            batch: int = 128, mode: str = "argmax") -> np.ndarray:
    """(W, 25, 22, 2) metres for windows xy (W, 35, 22, 2) with history masks obs (W, 10, 22)."""
    model.eval()
    out = []
    for s in range(0, len(xy), batch):
        b = F.to_torch(F.prepare(family, xy[s:s + batch], ball[s:s + batch], obs[s:s + batch]), device)
        out.append(F.decode(family, model(b), b, mode).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, F.T_FUT, F.N_PLAYERS, 2), np.float32)
