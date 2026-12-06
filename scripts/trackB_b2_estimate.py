"""Track B, Gate B2: compute estimates for the plan from the measured timing (b2_timing.csv).

    .venv/bin/python scripts/trackB_b2_estimate.py

Trainings: each family = LR grid (3, one reused as its fold-1 seed-0 run) + 11 folds x 3
seeds = 35. P1 = 4 families = 140; P2 = 3 grid families = 105; P3 = no-mask ablation
(A-abs, G1) 66 + WCSF phase retrain 6 = 72. P2 grids use G1's step time, P3 the mean of
A-abs and G1. Evaluation per run: one full pass on val + test (5 conditions, both decodes),
scaled from the fold-1 pass (359 windows) to the mean fold (val + test windows), plus a
val-r0 learning-curve check every 1k steps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.load import REPO_ROOT  # noqa: E402

RES = REPO_ROOT / "results" / "track_b"
STEPS = (20_000, 10_000, 5_000, 3_000)
TRAININGS = {"P1": 140, "P2": 105, "P3": 72}


def main() -> None:
    t = pd.read_csv(RES / "b2_timing.csv")
    folds = pd.read_csv(RES / "b1_folds.csv")
    eval_windows = float((folds.val_windows + folds.test_windows).mean())
    rows = []
    for cfg, g in t.groupby("config", sort=False):
        s = g.set_index("family")
        step = {"P1": s.step_s.mean(), "P2": s.loc["G1", "step_s"], "P3": s.loc[["A-abs", "G1"], "step_s"].mean()}
        ev = s.eval_pass_s.mean() * eval_windows / 359
        for S in STEPS:
            row = {"config": cfg, "steps": S, "params_A_abs": int(s.loc["A-abs", "params"]),
                   "P1_step_ms": round(1000 * step["P1"])}
            for p, n in TRAININGS.items():
                per_run = S * step[p] + ev + (S // 1000) * ev / 10
                row[f"{p}_hours_per_run"] = round(per_run / 3600, 2)
                row[f"{p}_hours"] = round(n * per_run / 3600, 1)
            row["P1_days"] = round(row["P1_hours"] / 24, 1)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "b2_estimates.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"mean eval windows per fold (val + test): {eval_windows:.0f}")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
