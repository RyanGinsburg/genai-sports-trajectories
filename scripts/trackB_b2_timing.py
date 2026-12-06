"""Track B, Gate B2: training-step timing on MPS and compute estimates for the plan.

    .venv/bin/python scripts/trackB_b2_timing.py [--families A-abs A-disp G1 D] [--steps 30]

Uses fold 1's real train windows (the largest fold), the real sampler (uniform windows,
mirror flips, training mask mixture) and batch 64. Times fp32 and bf16 autocast. Writes
results/track_b/b2_timing.csv and prints the estimated hours for P1 (and P2/P3).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.common.load import REPO_ROOT  # noqa: E402
from src.trackB import families as F  # noqa: E402
from src.trackB import masking  # noqa: E402
from src.trackB import train as T  # noqa: E402
from src.trackB.data import track_b_windows  # noqa: E402
from src.trackB.folds import lomo_folds  # noqa: E402

CONFIGS = {   # name -> ModelConfig overrides (C0 = design)
    "C0 d192 L4 fp32": {},
    "C1 d192 L4 bf16-backbone": {"precision": "bf16-backbone"},
    "C2 d128 L4 bf16-backbone": {"d_model": 128, "heads": 4, "ffn": 512, "precision": "bf16-backbone"},
    "C3 d128 L4 fp32": {"d_model": 128, "heads": 4, "ffn": 512},
}


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(F.P1_FAMILIES))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=T.DEFAULTS["batch"])
    a = ap.parse_args()
    dev = T.get_device()
    fold = lomo_folds()[1]
    tr = [track_b_windows(g, "train") for g in fold["train"]]
    xy = np.concatenate([d["xy"] for d in tr])
    ball = np.concatenate([d["ball"] for d in tr])
    ev = [track_b_windows(g, "test") for g in (fold["val"], fold["test"])]
    exy = np.concatenate([d["xy"] for d in ev]).astype(np.float64)
    eball = np.concatenate([d["ball"] for d in ev]).astype(np.float64)
    load = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.strip()
    print(f"device {dev}, torch {torch.__version__}, fold 1 train windows {len(xy):,}, eval windows {len(exy)}, "
          f"load {load}", flush=True)
    rows = []
    for fam in a.families:
        for cname in a.configs:
            T.set_seed(0)
            model = T.build_model(fam, dev, **CONFIGS[cname])
            n_par = sum(p.numel() for p in model.parameters())
            opt = T.make_optimizer(model, 3e-4, 0.01)
            samp = T.Sampler(xy, ball, seed=0)
            for _ in range(5):
                T.train_step(model, opt, fam, samp.batch(fam, a.batch), dev, 3e-4, 1.0)
            sync(dev)
            t_data = 0.0
            t0 = time.time()
            for _ in range(a.steps):
                s = time.time()
                b = samp.batch(fam, a.batch)
                t_data += time.time() - s
                T.train_step(model, opt, fam, b, dev, 3e-4, 1.0)
            sync(dev)
            step_s = (time.time() - t0) / a.steps
            # one full evaluation pass: val + test windows x 5 conditions (+ expected decode for tokens)
            t0 = time.time()
            for cond in masking.CONDITIONS:
                obs = masking.eval_masks(1, len(exy), cond)
                for mode in (("argmax", "expected") if F.is_discrete(fam) else ("argmax",)):
                    T.predict(model, fam, exy, eball, obs, dev, mode=mode)
            sync(dev)
            eval_s = time.time() - t0
            load_now = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.strip()
            rows.append({"family": fam, "config": cname, "params": n_par, "batch": a.batch, "timed_steps": a.steps,
                         "step_s": step_s, "steps_per_s": 1 / step_s, "data_s_per_step": t_data / a.steps,
                         "eval_pass_s": eval_s, "load_avg": load_now})
            print(f"{fam:<6} {cname}: {1 / step_s:5.2f} steps/s ({step_s * 1000:.0f} ms/step, data "
                  f"{t_data / a.steps * 1000:.0f} ms), eval pass {eval_s:.1f} s", flush=True)
            del model, opt
            if dev.type == "mps":
                torch.mps.empty_cache()
    df = pd.DataFrame(rows)
    out = REPO_ROOT / "results" / "track_b" / "b2_timing.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
