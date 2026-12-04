"""Offline caption-steering analysis of sampled clips (no network).

    .venv/bin/python scripts/trackA/steer_analysis.py                       # delta-full defaults
    .venv/bin/python scripts/trackA/steer_analysis.py --samples data/processed/river/samples/<name>/samples.jsonl \
        --train data/processed/river/<format>_r0p5/mixed_train.jsonl

1. Training mix: caption vs continue examples, labels among caption examples, token shares.
2. Per caption ("steer") sample: the numbers stated in the caption's facts sentence vs the same
   numbers measured on the generated clip (and on the real clip the caption came from), as
   Spearman rank correlations over the fully valid samples; same-prompt sample spread.
3. Distributions: generated caption clips vs real test clips, and player speed over time.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "trackA"))
from src.trackA.clips import clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import MatchContext, describe, describe_clip  # noqa: E402
import evaluate as ev  # noqa: E402

RATE = 2.5
NUM = {"once": 1, "twice": 2}


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan"), len(a)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]), len(a)


def stated(cap: str) -> dict:
    d = {}
    m = re.search(r"Players averaged ([\d.]+) m/s", cap)
    d["speed_mean"] = float(m.group(1)) if m else np.nan
    if "Possession never changed" in cap:
        d["poss_changes"] = 0
    else:
        m = re.search(r"Possession changed (\d+ times|once|twice)", cap)
        d["poss_changes"] = (NUM.get(m.group(1)) or int(m.group(1).split()[0])) if m else np.nan
    if "the ball stayed in one half" in cap:
        d["half_cross"] = 0
    else:
        m = re.search(r"crossed midfield (\d+ times|once|twice)", cap)
        d["half_cross"] = (NUM.get(m.group(1)) or int(m.group(1).split()[0])) if m else np.nan
    m = re.search(r"(\d+)% of the time in the home team's attacking third and (\d+)%", cap)
    if m:
        d["att3_home"], d["att3_away"] = int(m.group(1)) / 100, int(m.group(2)) / 100
        d["pressure"] = max(d["att3_home"], d["att3_away"])
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="data/processed/river/samples/delta-full/samples.jsonl")
    ap.add_argument("--train", default="data/processed/river/delta_r0p5/mixed_train.jsonl")
    a = ap.parse_args(argv)
    samples_path, train_path = WT / a.samples, WT / a.train
    # ---- 1. training mix
    recs = [json.loads(l) for l in open(train_path)]
    modes = Counter(r["mode"] for r in recs)
    print(f"## 1. Training mix ({train_path.relative_to(WT)})")
    print(f"examples {len(recs)}: {dict(modes)}")
    cap = [r for r in recs if r["mode"] == "caption"]
    lab = Counter(l for r in cap for l in r["labels"])
    print("labels among caption examples:", dict(sorted(lab.items(), key=lambda x: -x[1])))
    print("caption examples with no label:", sum(not r["labels"] for r in cap))
    # token shares inside caption examples: description vs completion
    from src.trackA import tokenizer as tok
    dtok = [tok.count(r["caption"]) for r in cap[:60]]
    ctok = [sum(1 for w in r["weights"] if w > 0) for r in cap[:60]]
    print(f"caption examples (first 60): description ~{np.mean(dtok):.0f} tokens, "
          f"trained completion ~{np.mean(ctok):.0f} tokens")
    sp_train = [stated(r["caption"])["speed_mean"] for r in cap]
    print(f"stated speed in train captions: p10/p50/p90 {np.nanpercentile(sp_train, [10, 50, 90]).round(2)}")

    # ---- 2. per-sample stated vs generated vs real
    samples = ev.load_jsonl(samples_path)
    steer = [s for s in samples if s["kind"] == "steer"]
    real = {}
    for g in split_games("test"):
        m = load_normalized(g)
        ctx = MatchContext(m)
        for c in clips_from_match(m, "test"):
            real[c.clip_id] = (c, describe_clip(c, ctx))
    rows = []
    for s in steer:
        p = ev.parse_sample(s)
        n = s["n_expected_frames"]
        ok = p.report["validity_rate"] >= 1.0 and len(p.xy) >= n
        g = describe(p.xy[:n], p.ball[:n], RATE) if len(p.xy) >= 2 else None
        c, rd = real[s["clip_id"]]
        rows.append({"s": s, "ok": ok, "gen": g, "real": rd, "stated": stated(s["caption"]),
                     "validity": p.report["validity_rate"], "n_lines": len(p.xy)})
    okr = [r for r in rows if r["ok"] and r["gen"] is not None]
    print(f"\n## 2. Caption samples: {len(rows)}, fully valid {len(okr)}")
    for col, gcol in (("speed_mean", "speed_mean"), ("half_cross", "half_cross"),
                      ("poss_changes", "poss_changes_proxy"), ("pressure", "pressure")):
        st = [r["stated"].get(col, np.nan) for r in okr]
        ge = [r["gen"][gcol] for r in okr]
        rp = [r["real"][gcol] for r in okr]
        rho, n = spearman(st, ge)
        rho_r, _ = spearman(rp, ge)
        print(f"{col:13s} stated p50 {np.nanmedian(st):6.2f} | generated p50 {np.nanmedian(ge):6.2f} "
              f"[p10 {np.nanpercentile(ge, 10):.2f}, p90 {np.nanpercentile(ge, 90):.2f}] | "
              f"Spearman(stated, generated) {rho:+.2f} (n={n}); Spearman(real clip {gcol}, generated) {rho_r:+.2f}")
    # speed: error vs stated
    st = np.array([r["stated"]["speed_mean"] for r in okr])
    ge = np.array([r["gen"]["speed_mean"] for r in okr])
    print(f"speed: generated - stated, mean {np.mean(ge - st):+.2f} m/s; "
          f"|diff| < 0.3 m/s in {np.mean(np.abs(ge - st) < 0.3):.2f} of samples")
    # do the two samples of the same prompt look alike?
    by = {}
    for r in okr:
        by.setdefault(r["s"]["id"], []).append(r["gen"]["speed_mean"])
    pairs = [v for v in by.values() if len(v) == 2]
    if pairs:
        d = [abs(a - b) for a, b in pairs]
        print(f"same prompt, 2 samples: |speed difference| median {np.median(d):.2f} m/s (n={len(pairs)})")

    # ---- 3. distributions
    real_sp = np.array([d["speed_mean"] for _, d in real.values()])
    real_hc = np.array([d["half_cross"] for _, d in real.values()])
    print("\n## 3. Distributions")
    print(f"speed_mean real test clips p10/p50/p90 {np.percentile(real_sp, [10, 50, 90]).round(2)}; "
          f"generated caption clips {np.percentile(ge, [10, 50, 90]).round(2)}")
    ghc = np.array([r["gen"]["half_cross"] for r in okr])
    print(f"half_cross real p10/p50/p90 {np.percentile(real_hc, [10, 50, 90])}; generated {np.percentile(ghc, [10, 50, 90])}")
    # generated movement over time: is it front-loaded / does it fade?
    sp_t = []
    for r in okr:
        p = ev.parse_sample(r["s"])
        xy = p.xy[: r["s"]["n_expected_frames"]]
        v = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * RATE
        sp_t.append(np.nanmean(v, axis=1))
    sp_t = np.array([x[:49] for x in sp_t if len(x) >= 49])
    real_t = np.array([np.nanmean(np.linalg.norm(np.diff(c.xy, axis=0), axis=-1) * RATE, axis=1)[:49]
                       for c, _ in real.values()])
    for a, b in ((0, 10), (10, 25), (25, 49)):
        print(f"frames {a:2d}-{b:2d}: mean player speed generated {np.nanmean(sp_t[:, a:b]):.2f}, "
              f"real {np.nanmean(real_t[:, a:b]):.2f} m/s")
    # invalid samples: what goes wrong
    bad = [r for r in rows if not r["ok"]]
    print(f"\ninvalid caption samples: {len(bad)}; their validity rates {[round(r['validity'], 2) for r in bad]}")


if __name__ == "__main__":
    main()
