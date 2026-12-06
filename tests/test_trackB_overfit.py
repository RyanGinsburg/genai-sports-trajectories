"""Track B, Gate B2: tiny-overfit test (MPS; slow, minutes per family).

    .venv/bin/python tests/test_trackB_overfit.py [--config C2] [--families A-abs G1 ...]

32 fixed windows (J03WMX), no masking, no mirroring, dropout 0, weight decay 0, lr 1e-3
(100 warm-up steps, then constant), batch = the 32 windows, up to 3,000 steps, checked
every 250 steps. Pass: ADE@5s on the 32 windows <= 0.10 m for continuous families; for
token families ADE@5s minus the oracle quantization floor of the same windows <= 0.10 m
(a token family cannot go below its floor with argmax decoding).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import common_fixtures  # noqa: F401  (repo root on sys.path)
from src.common import metrics
from src.trackB import families as F
from src.trackB import tokenize
from src.trackB import train as T
from src.trackB.data import track_b_windows

CONFIGS = {"C0": {}, "C2": {"d_model": 128, "heads": 4, "ffn": 512, "precision": "bf16-backbone"}}
N_WIN, MAX_STEPS, CHECK, TOL = 32, 3000, 250, 0.10


def floor_of(family: str, xy: np.ndarray) -> float:
    fut = xy[:, F.T_IN:]
    if F.kind(family) == "grid":
        return metrics.ade(F.grid_of(family).roundtrip(fut), fut)
    if family == "D":
        _, rec, _ = tokenize.disp_encode_feedback(xy[:, F.T_IN - 1], np.moveaxis(fut, 1, 2))
        return metrics.ade(np.moveaxis(rec, 2, 1), fut)
    return 0.0


def overfit(family: str, cfg: dict, dev) -> dict:
    d = track_b_windows("idsse_DFL-MAT-J03WMX", "test")
    xy, ball = d["xy"][:N_WIN].astype(np.float64), d["ball"][:N_WIN].astype(np.float64)
    obs = np.ones((N_WIN, F.T_IN, F.N_PLAYERS), bool)
    T.set_seed(0)
    model = T.build_model(family, dev, **{**cfg, "dropout": 0.0})
    opt = T.make_optimizer(model, 1e-3, 0.0)
    prep = F.prepare(family, xy, ball, obs)
    floor = floor_of(family, xy)
    t0, ade, step = time.time(), float("nan"), 0
    for step in range(1, MAX_STEPS + 1):
        lr = 1e-3 * min(1.0, step / 100)
        loss = T.train_step(model, opt, family, prep, dev, lr, 1.0)
        if step % CHECK == 0:
            ade = metrics.ade(T.predict(model, family, xy, ball, obs, dev), xy[:, F.T_IN:])
            print(f"    {family:<6} step {step:>4}: loss {loss:.4f}, ADE@5s {ade:.3f} m, floor {floor:.3f} m, "
                  f"{time.time() - t0:.0f} s", flush=True)
            if ade - floor <= TOL:
                break
    return {"family": family, "steps": step, "ade": ade, "floor": floor, "excess": ade - floor,
            "passed": ade - floor <= TOL, "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C2", choices=list(CONFIGS))
    ap.add_argument("--families", nargs="+", default=list(F.FAMILIES))
    a = ap.parse_args()
    dev = T.get_device()
    print(f"tiny overfit, config {a.config} {CONFIGS[a.config]}, device {dev}")
    failed = 0
    for fam in a.families:
        r = overfit(fam, CONFIGS[a.config], dev)
        tag = "PASS" if r["passed"] else "FAIL"
        failed += not r["passed"]
        print(f"{tag} overfit_{fam}: ADE@5s {r['ade']:.3f} m, floor {r['floor']:.3f} m, excess {r['excess']:.3f} m "
              f"after {r['steps']} steps ({r['seconds']:.0f} s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
