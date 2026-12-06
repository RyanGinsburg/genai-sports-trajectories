"""Shared Transformer for all families (design §3). Only the input embedding and the final
head depend on the family.

Grid of 23 agents x 35 frames, d_model 192, 4 layers (time attention + agent attention +
FFN, pre-LN), 6 heads, FFN 768. Shared embeddings: frame, agent slot, state. Shared output
trunk: LayerNorm -> Linear(d, d) -> GELU. Token families tie input embeddings and output
classifiers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from src.trackB import families as F
from src.trackB import tokenize


@dataclass(frozen=True)
class ModelConfig:
    family: str
    d_model: int = 192
    layers: int = 4
    heads: int = 6
    ffn: int = 768
    dropout: float = 0.1
    # "fp32", or "bf16-backbone": the shared blocks run under bf16 autocast while input
    # embeddings, the output trunk and the heads stay fp32 in every family (bf16 would
    # round scaled continuous coordinates to ~0.2 m, a hidden quantization of A-abs/A-disp).
    precision: str = "fp32"

    def as_dict(self) -> dict:
        return asdict(self)


class SelfAttention(nn.Module):
    """Multi-head self-attention: fused QKV projection + scaled_dot_product_attention + output
    projection. Same parameters and math as nn.MultiheadAttention (3d^2+3d and d^2+d), but
    about 3x faster on MPS (benchmarked in B2: no internal transposes)."""

    def __init__(self, d: int, heads: int, p: float):
        super().__init__()
        self.h, self.p = heads, p
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # (N, L, d)
        N, L, d = x.shape
        q, k, v = self.qkv(x).view(N, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(N, L, d))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, p: float):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.time_attn = SelfAttention(d, heads, p)
        self.agent_attn = SelfAttention(d, heads, p)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(p), nn.Linear(ffn, d))
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, T, A, d)
        B, T, A, d = x.shape
        y = self.n1(x).transpose(1, 2).reshape(B * A, T, d)
        y = self.time_attn(y).reshape(B, A, T, d).transpose(1, 2)
        x = x + self.drop(y)
        y = self.n2(x).reshape(B * T, A, d)
        y = self.agent_attn(y).reshape(B, T, A, d)
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.n3(x)))


class TrajModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.kind = F.kind(cfg.family)
        self.frame_emb = nn.Embedding(F.T, d)
        self.slot_emb = nn.Embedding(F.N_AGENTS, d)
        self.state_emb = nn.Embedding(3, d)
        if self.kind in ("abs_cont", "disp_cont", "disp_tok"):
            self.pos_in = nn.Linear(3, d)                          # absolute channel P(x, y, m)
        if self.kind == "disp_cont":
            self.disp_in = nn.Linear(3, d)
        if self.kind in ("abs_cont", "disp_cont"):
            self.head = nn.Linear(d, 2)
        if self.kind == "grid":
            g = F.grid_of(cfg.family)
            self.nx, self.ny = g.nx, g.ny
            self.ex, self.ey = nn.Embedding(g.nx + 1, d), nn.Embedding(g.ny + 1, d)   # last id = MASK
        if self.kind == "disp_tok":
            self.nx = self.ny = tokenize.DISP_BINS
            self.ex, self.ey = nn.Embedding(self.nx + 1, d), nn.Embedding(self.ny + 1, d)
        if F.is_discrete(cfg.family):
            self.bias_x = nn.Parameter(torch.zeros(self.nx))
            self.bias_y = nn.Parameter(torch.zeros(self.ny))
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.ffn, cfg.dropout) for _ in range(cfg.layers))
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def embed(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        k = self.kind
        if k == "grid":
            e = self.ex(b["bx"]) + self.ey(b["by"])
        else:
            e = self.pos_in(b["abs"])
            if k == "disp_cont":
                e = e + self.disp_in(b["disp"])
            elif k == "disp_tok":
                e = e + self.ex(b["dx"]) + self.ey(b["dy"])
        dev = e.device
        e = e + self.frame_emb(torch.arange(F.T, device=dev))[None, :, None]
        e = e + self.slot_emb(torch.arange(F.N_AGENTS, device=dev))[None, None]
        return e + self.state_emb(b["state"])

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.cfg.precision not in ("fp32", "bf16-backbone"):
            raise ValueError(f"unknown precision {self.cfg.precision!r}")
        dev = next(self.parameters()).device.type
        with torch.autocast(device_type=dev, enabled=False):
            x = self.embed(b)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=self.cfg.precision == "bf16-backbone"):
            for blk in self.blocks:
                x = blk(x)
        x = x.float()
        with torch.autocast(device_type=dev, enabled=False):
            return self._heads(x)

    def _heads(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(x[:, :, : F.N_PLAYERS])                    # (B, T, P, d), fp32
        if not F.is_discrete(self.cfg.family):
            return {"out": self.head(h)}
        lx = h @ self.ex.weight[: self.nx].T + self.bias_x        # tied classifiers
        ly = h @ self.ey.weight[: self.ny].T + self.bias_y
        return {"lx": lx, "ly": ly}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
