"""Track B, Gate B2: model shapes, parameter parity, losses and decoding (CPU, fast).

    .venv/bin/python tests/test_trackB_model.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from common_fixtures import run
from src.trackB import families as F
from src.trackB import tokenize
from src.trackB.data import track_b_windows
from src.trackB.model import ModelConfig, TrajModel, n_params

CPU = torch.device("cpu")


def _windows(n=6):
    d = track_b_windows("idsse_DFL-MAT-J03WMX", "test")
    return d["xy"][:n].astype(np.float64), d["ball"][:n].astype(np.float64)


def test_shapes_all_families():
    xy, ball = _windows(3)
    obs = np.ones((3, 10, 22), bool)
    obs[0, 7:, 4] = False
    for fam in F.FAMILIES:
        torch.manual_seed(0)
        m = TrajModel(ModelConfig(family=fam))
        b = F.to_torch(F.prepare(fam, xy, ball, obs), CPU)
        out = m(b)
        if F.is_discrete(fam):
            nx, ny = (m.nx, m.ny)
            assert out["lx"].shape == (3, 35, 22, nx) and out["ly"].shape == (3, 35, 22, ny), fam
        else:
            assert out["out"].shape == (3, 35, 22, 2), fam
        loss = F.loss(fam, out, b)
        assert torch.isfinite(loss), fam
        loss.backward()
        for mode in (("argmax", "expected") if F.is_discrete(fam) else ("argmax",)):
            assert F.decode(fam, out, b, mode).shape == (3, 25, 22, 2), (fam, mode)


def test_parameter_parity():
    counts = {f: n_params(TrajModel(ModelConfig(family=f))) for f in F.FAMILIES}
    base = counts["A-abs"]
    for f, c in counts.items():
        print(f"    {f:<6} {c:>10,}  {100 * (c - base) / base:+.2f}%")
        assert abs(c - base) / base < 0.05, (f, c, base)


def test_only_embedding_and_head_differ():
    shared = None
    for f in F.FAMILIES:
        m = TrajModel(ModelConfig(family=f))
        names = {n for n, _ in m.named_parameters() if n.startswith(("blocks.", "trunk.", "frame_emb", "slot_emb", "state_emb"))}
        shapes = {n: tuple(p.shape) for n, p in m.named_parameters() if n in names}
        shared = shapes if shared is None else shared
        assert shapes == shared, f


def _oracle(fam, b, prep):
    """Outputs that put all mass on the true target."""
    if not F.is_discrete(fam):
        return {"out": torch.from_numpy(prep["tgt"])}
    m = TrajModel(ModelConfig(family=fam))
    lx = torch.nn.functional.one_hot(torch.from_numpy(prep["tx"]), m.nx).float() * 50
    ly = torch.nn.functional.one_hot(torch.from_numpy(prep["ty"]), m.ny).float() * 50
    return {"lx": lx, "ly": ly}


def test_decode_of_targets():
    """Decoding the targets reproduces the truth (continuous) or the oracle floor (tokens),
    also with masked history (anchor before frame 9)."""
    xy, ball = _windows(6)
    rng = np.random.default_rng(0)
    for masked in (False, True):
        obs = np.ones((6, 10, 22), bool)
        if masked:
            obs = rng.random((6, 10, 22)) > 0.5
            obs[:, 0] = True
        truth = xy[:, 10:]
        for fam in F.FAMILIES:
            prep = F.prepare(fam, xy, ball, obs)
            b = F.to_torch(prep, CPU)
            pred = F.decode(fam, _oracle(fam, b, prep), b).double().numpy()
            err = np.abs(pred - truth).max()
            if fam in ("A-abs", "A-disp"):
                assert err < 1e-3, (fam, masked, err)
            elif fam == "D":
                assert err <= 0.05 + 1e-4, (fam, masked, err)          # error-feedback bound
            else:
                g = tokenize.Grid(float(fam[1:]))
                assert np.allclose(pred, g.roundtrip(truth), atol=1e-4), fam
                assert err <= g.r / 2 + 1e-4, fam


def test_masked_inputs_hidden():
    """Masked and future frames carry no position information into any family's features."""
    xy, ball = _windows(2)
    obs = np.ones((2, 10, 22), bool)
    obs[:, 5:, 3] = False
    xy2 = xy.copy()
    xy2[:, 5:, 3] += 7.0                    # change only masked history + future of player 3
    for fam in F.FAMILIES:
        a, b = F.prepare(fam, xy, ball, obs), F.prepare(fam, xy2, ball, obs)
        for k in ("abs", "disp", "bx", "by", "dx", "dy"):
            if k in a:
                assert np.array_equal(a[k], b[k]), (fam, k)


if __name__ == "__main__":
    sys.exit(run([test_shapes_all_families, test_parameter_parity, test_only_embedding_and_head_differ,
                  test_decode_of_targets, test_masked_inputs_hidden]))
