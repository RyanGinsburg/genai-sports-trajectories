"""Compute clip descriptors (IDSSE, gen_20s_2p5hz), fit percentile label thresholds on TRAIN only,
write configs/caption_thresholds.json, and report label counts per split.

    .venv/bin/python scripts/trackA/fit_caption_thresholds.py [--seed 0]

Descriptors are cached to data/processed/trackA/descriptors_<split>.parquet (git-ignored).
Train uses overlapping windows (train_stride_s = 10 s, 770 clips); val/test do not overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA.captions import LABEL_ORDER, RULES, THRESHOLDS_PATH, caption, labels_for  # noqa: E402
from src.trackA.clips import PRESET, VIEW, clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import MatchContext, describe_clip  # noqa: E402

OUT = REPO_ROOT / "data" / "processed" / "trackA"
SPLITS = ("train", "val", "test")


def descriptors(split: str) -> pd.DataFrame:
    rows = []
    for g in split_games(split):
        m = load_normalized(g)
        ctx = MatchContext(m)
        rows += [describe_clip(c, ctx) for c in clips_from_match(m, split)]
    return pd.DataFrame(rows)


def load_or_compute(split: str, refresh: bool) -> pd.DataFrame:
    p = OUT / f"descriptors_{split}.parquet"
    if p.exists() and not refresh:
        return pd.read_parquet(p)
    df = descriptors(split)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return df


def fit(train: pd.DataFrame) -> dict:
    labels = {}
    for lab, conds in RULES.items():
        cs = []
        for col, op, pct in conds:
            v = float(np.percentile(train[col].dropna(), pct))
            cs.append({"descriptor": col, "op": op, "percentile": pct, "value": round(v, 6)})
        labels[lab] = {"conditions": cs}
    labels["shot"] = {"conditions": [], "rule": "a shot_at_goal event in the clip (not percentile-based)"}
    cols = ["poss_changes", "half_cross", "pressure", "speed_mean", "team_area", "carrier_opp_dist", "half_max"]
    dist = {c: {f"p{q}": round(float(np.percentile(train[c].dropna(), q)), 4) for q in (10, 20, 25, 50, 60, 75, 80, 90)}
            for c in cols}
    return {"version": 1, "fitted_on": "train", "view": VIEW, "preset": PRESET, "n_train_clips": int(len(train)),
            "train_games": split_games("train"), "percentile_method": "numpy linear",
            "definitions": "src/trackA/descriptors.py, src/trackA/captions.py", "labels": labels,
            "train_distribution": dist}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    d = {sp: load_or_compute(sp, a.refresh) for sp in SPLITS}
    th = fit(d["train"])
    THRESHOLDS_PATH.write_text(json.dumps(th, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {THRESHOLDS_PATH.relative_to(REPO_ROOT)} (fitted on {th['n_train_clips']} train clips)")
    for lab in RULES:
        print(f"  {lab:20s} " + " and ".join(f"{c['descriptor']} {c['op']} {c['value']:g} (p{c['percentile']})"
                                            for c in th["labels"][lab]["conditions"]))
    print("\nlabel counts per split (clips; share)")
    print("| label | " + " | ".join(f"{sp} (n={len(d[sp])})" for sp in SPLITS) + " |")
    print("|---|---|---|---|")
    lab_sets = {sp: [labels_for(r, th) for r in d[sp].to_dict("records")] for sp in SPLITS}
    for lab in LABEL_ORDER + ("(none)",):
        cells = []
        for sp in SPLITS:
            n = sum((lab in ls) if lab != "(none)" else (not ls) for ls in lab_sets[sp])
            cells.append(f"{n} ({100 * n / len(d[sp]):.0f}%)")
        print(f"| {lab} | " + " | ".join(cells) + " |")
    print("\n'back and forth' wording (end_to_end and turnovers_frequent) vs the audit's strict rule "
          "(poss_changes >= 3 and half_cross >= 3, at 2.5 Hz; counted only):")
    for sp in SPLITS:
        x = d[sp]
        nw = sum(("end_to_end" in ls and "turnovers_frequent" in ls) for ls in lab_sets[sp])
        n = int(((x.poss_changes >= 3) & (x.half_cross >= 3)).sum())
        print(f"  {sp}: wording {nw} of {len(x)} ({100 * nw / len(x):.1f}%); strict audit rule {n} ({100 * n / len(x):.1f}%)")
    print("\npossession proxy (nearest player <= 2 m, carried forward) vs data:")
    for sp in SPLITS:
        x = d[sp]
        r = np.corrcoef(x.poss_changes, x.poss_changes_proxy)[0, 1]
        print(f"  {sp}: sample agreement mean {x.proxy_agreement.mean():.3f}; change-count Pearson r {r:.3f}; "
              f"mean changes data {x.poss_changes.mean():.2f} vs proxy {x.poss_changes_proxy.mean():.2f}")
    print(f"\nexample captions (seed {a.seed}):")
    for r in d["train"].sample(3, random_state=a.seed).to_dict("records"):
        print(f"  {r['clip_id']}: {caption(r, labels_for(r, th), a.seed, r['clip_id'])}")


if __name__ == "__main__":
    main()
