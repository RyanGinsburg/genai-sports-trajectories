"""Reproduce the feasibility audit's numbers with src/common (STEP 6 check; reads only).

    .venv/bin/python scripts/common_verify_audit.py

1. Constant velocity / constant position on J03WMX at native 25 Hz, the audit's setup
   (E6): anchors every 2 s from t0 = 1 s, velocity from t0 - 1 s, horizons 1/2/5/10 s,
   agents present on every frame of [t0 - 1 s, t0 + 10 s] in one period.
2. Usable clip counts, gen_20s_2p5hz (20 s, no overlap): per match (E2.2), total 888 and
   606 / 88 / 194 by split (E2.4); and train with the preset's 50% overlap (train_stride_s
   = 10 s): 1,205 = IDSSE 770 / Metrica 234 / WCSF 201 (E2.4).
Prints each reproduced value next to the report's and flags differences above 5%.
Exit 1 if any value differs by more than 5%.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import baselines, metrics  # noqa: E402
from src.common.load import load_match  # noqa: E402
from src.common.splits import clip_count_table  # noqa: E402
from src.common.windows import extract_windows  # noqa: E402

# docs/feasibility_report.md, E6 (players, all anchors) and E2.2 / E2.4
REPORT_CV = {1: (0.37, 0.82), 2: (0.92, 2.13), 5: (3.21, 7.51), 10: (7.94, 17.80)}
REPORT_STILL = {1: (0.94, 1.79), 2: (1.80, 3.46), 5: (4.12, 7.62), 10: (7.17, 12.43)}
REPORT_PAIRS = 63922
REPORT_CLIPS = {"idsse_DFL-MAT-J03WMX": 115, "idsse_DFL-MAT-J03WN1": 5, "idsse_DFL-MAT-J03WOH": 88,
                "idsse_DFL-MAT-J03WOY": 94, "idsse_DFL-MAT-J03WPY": 90, "idsse_DFL-MAT-J03WQQ": 90,
                "idsse_DFL-MAT-J03WR9": 114, "metrica_sample_game_1": 54, "metrica_sample_game_2": 61,
                "metrica_sample_game_3": 79, "wcsf_groningen_match1": 98}
REPORT_SPLIT = {"train": 606, "val": 88, "test": 194}
REPORT_TRAIN_50 = {"idsse": 770, "metrica": 234, "wcsf_groningen": 201, "total": 1205}
TOL = 0.05


def cmp(label: str, got: float, want: float, bad: list) -> None:
    rel = abs(got - want) / abs(want) if want else abs(got)
    flag = "OK" if rel <= TOL else "MISMATCH"
    if rel > TOL:
        bad.append(label)
    print(f"  {label:<38} got {got:>9.3f}  report {want:>9.2f}  diff {100 * rel:5.2f}%  {flag}")


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    bad: list[str] = []
    fps = 25
    m = load_match("idsse_DFL-MAT-J03WMX", tracking_columns=[])
    w = extract_windows(m, rate_hz=fps, input_s=1.04, horizon_s=10.0, stride_s=2.0, filters=["boundary"])
    full = w.valid.all(axis=1)
    mask = np.broadcast_to(full[:, None, :], w.targets.shape[:-1])
    print(f"1. J03WMX @ 25 Hz: {w.counts.windows} anchors, {len(w)} within one period, "
          f"{int(full.sum()):,} player pairs")
    cmp("player pairs", full.sum(), REPORT_PAIRS, bad)
    for name, pred, ref in (("const_velocity", baselines.constant_velocity(w.inputs, 250, fps), REPORT_CV),
                            ("const_position", baselines.stand_still(w.inputs, 250), REPORT_STILL)):
        p = np.where(mask[..., None], pred, 0.0)
        t = np.where(mask[..., None], w.targets, 0.0)
        res = metrics.ade_fde_at(p, t, [h * fps for h in ref], mask)
        for h, (ade, fde) in zip(ref, res.values()):
            cmp(f"{name} ADE {h} s", ade, ref[h][0], bad)
            cmp(f"{name} FDE {h} s", fde, ref[h][1], bad)

    print("2. gen_20s_2p5hz usable clips (20 s, no overlap)")
    _, per = clip_count_table(presets=("gen_20s_2p5hz",), views=("all11",), split_strides=False)
    for gid, want in REPORT_CLIPS.items():
        cmp(gid, int(per.loc[per.game_id == gid, "usable"].iloc[0]), want, bad)
    cmp("total, all 11", int(per.usable.sum()), 888, bad)
    for sp, want in REPORT_SPLIT.items():
        cmp(f"all11 {sp}", int(per.loc[per.split == sp, "usable"].sum()), want, bad)
    print("3. gen_20s_2p5hz train with train_stride_s = 10 s (50% overlap)")
    _, per50 = clip_count_table(presets=("gen_20s_2p5hz",), views=("all11",))
    tr = per50[per50.split == "train"]
    for ds, want in REPORT_TRAIN_50.items():
        got = int(tr.usable.sum()) if ds == "total" else int(tr.loc[tr.dataset == ds, "usable"].sum())
        cmp(f"all11 train 50% {ds}", got, want, bad)
    print("RESULT:", "all within 5%" if not bad else f"MISMATCHES: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
