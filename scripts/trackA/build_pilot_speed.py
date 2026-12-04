"""Speed-only caption pilot (docs/TRACK_A_CAPTION_PLAN.md, option C): training file + eval prompts.

    .venv/bin/python scripts/trackA/build_pilot_speed.py        # build + print counts, tokens, cost, checks

8 s clips (20 frames at 2.5 Hz): preset gen_20s_2p5hz with input_s=8, stride_s=8 (all splits,
no overlap), idsse_only view of configs/split.json. One caption-mode example per clip (K = 1).
The prompt carries ONE conditioning signal, a tag line right before the frames:

    Task: generate a clip that matches the tags.
    <format instructions, header as in every Track A prompt>
    Tags: speed 2.9
    Clip, 8 s (20 frames):

No free-text description, so the pilot isolates whether the model can be steered at all.
The tag is the mean player speed (src/trackA/descriptors.describe, speed_mean: 22 players, 0.4 s
steps) measured on the positions the completion actually encodes (the 0.5 m grid text parsed
back), rounded to 0.1 m/s. Generated clips are measured with the same code, so tag and
measurement are directly comparable.

Output (git-ignored): data/processed/river/pilot_speed_r0p5/
  caption_{train,val,test}.jsonl + manifest_caption.json   (read by river_train.py --data-dir)
  eval_prompts.jsonl   held-out test-match prompts for river_sample.py --prompts:
    speed_asked  --n-asked test clips with their own tag (as stated)
    speed_dose   --n-dose of those clips with the tag set to each --dose-levels value
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "trackA"))
from build_training_file import git_head, tokenize_example, write_jsonl  # noqa: E402
from src.trackA import pricing, tokenizer as tok  # noqa: E402
from src.trackA.allowlist import assert_record_allowed  # noqa: E402
from src.trackA.clips import PRESET, VIEW, clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import describe  # noqa: E402
from src.trackA.examples import frames_text, instructions  # noqa: E402
from src.trackA.serialize import header, parse  # noqa: E402

SPLITS = ("train", "val", "test")
FMT, ROUNDING = "delta", 0.5
OVERRIDES = {"input_s": 8.0, "stride_s": 8.0}
OUT = REPO_ROOT / "data" / "processed" / "river" / "pilot_speed_r0p5"
TASK = "generate a clip that matches the tags."
_TAG = "Tags: speed {:.1f}\n"


def measured_speed(xy, ball, rate_hz: float) -> float:
    return float(describe(np.asarray(xy, float), np.asarray(ball, float), rate_hz)["speed_mean"])


def render_prompt(speed_tag: float, jerseys, n_frames: int, rate_hz: float) -> str:
    return (instructions(TASK, FMT, ROUNDING)
            + header(ROUNDING, FMT, jerseys, rate_hz, n_frames) + "\n"
            + _TAG.format(speed_tag)
            + f"Clip, {n_frames / rate_hz:g} s ({n_frames} frames):\n")


def clip_record(c, split: str) -> dict:
    completion = frames_text(c.xy, c.ball, FMT, ROUNDING)
    p = parse(completion, ROUNDING, FMT)
    if p.report["validity_rate"] != 1.0 or len(p.xy) != c.n_frames:
        raise SystemExit(f"{c.clip_id}: completion does not parse back cleanly")
    sp_grid = measured_speed(p.xy, p.ball, c.rate_hz)        # what the text encodes (the tag)
    sp_raw = measured_speed(c.xy, c.ball, c.rate_hz)         # before grid rounding (check only)
    tag = round(sp_grid, 1)
    prompt = render_prompt(tag, c.jerseys, c.n_frames, c.rate_hz)
    rec = {"id": f"{c.clip_id}|caption", "game_id": c.game_id, "dataset": c.dataset, "split": split,
           "mode": "caption", "format": FMT, "rounding": ROUNDING, "clip_id": c.clip_id,
           "caption": _TAG.format(tag).strip(), "labels": [], "speed_tag": tag, "speed_measured": sp_grid,
           "speed_raw": sp_raw, "jerseys": c.jerseys, "n_frames": c.n_frames, "rate_hz": c.rate_hz,
           "prompt": prompt, "completion": completion, "eos": tok.eos_token()}
    rec.update(tokenize_example(prompt, completion))
    return rec


def build_split(split: str) -> list[dict]:
    return [clip_record(c, split) for g in split_games(split)
            for c in clips_from_match(load_normalized(g), split, PRESET, **OVERRIDES)]


def eval_prompts(test: list[dict], n_asked: int, n_dose: int, levels: list[float], k: int, seed: int,
                 slack: float = 1.25) -> list[dict]:
    """Prompt records in river_sample.py's format (kind 'steer', pair speed_asked / speed_dose)."""
    rng = random.Random(f"{seed}|pilot|eval")
    asked = sorted(rng.sample(test, min(n_asked, len(test))), key=lambda r: r["clip_id"])
    dose = sorted(random.Random(f"{seed}|pilot|dose").sample(asked, min(n_dose, len(asked))),
                  key=lambda r: r["clip_id"])
    out = []
    for pair, items in (("speed_asked", [(r, r["speed_tag"]) for r in asked]),
                        ("speed_dose", [(r, v) for r in dose for v in levels])):
        for r, v in items:
            prompt = render_prompt(v, r["jerseys"], r["n_frames"], r["rate_hz"])
            out.append({"kind": "steer", "pair": pair, "side": f"{v:.1f}", "rule": None, "clip_id": r["clip_id"],
                        "game_id": r["game_id"], "dataset": r["dataset"], "split": "test", "in_frames": 0,
                        "n_expected_frames": r["n_frames"], "prompt": prompt, "caption": _TAG.format(v).strip(),
                        "labels": [], "requested_speed": v, "real_speed": r["speed_measured"],
                        "n_true_completion_tokens": r["n_completion"], "num_samples": k})
    mt = math.ceil(slack * max(r["n_completion"] for r in test))
    for i, r in enumerate(out):
        assert_record_allowed(r)
        r.update(id=f"steer|{r['pair']}|{r['side']}|{r['clip_id']}", index=i, format=FMT, rounding=ROUNDING,
                 n_prompt_tokens=tok.count(r["prompt"]), max_tokens=mt)
    if len({r["id"] for r in out}) != len(out):
        raise SystemExit("duplicate eval prompt ids")
    return out


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-asked", type=int, default=60, help="test clips prompted with their own speed tag")
    ap.add_argument("--n-dose", type=int, default=20, help="of those, clips prompted at every dose level")
    ap.add_argument("--dose-levels", default="1.7,2.4,3.4",
                    help="requested speeds (m/s) for the dose-response test (train p10/p50/p90)")
    ap.add_argument("--k", type=int, default=2, help="samples per eval prompt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1, help="only for the printed cost")
    ap.add_argument("--expect", default="1260,289,359", help="expected clip counts train,val,test ('' to skip)")
    a = ap.parse_args(argv)
    levels = [float(x) for x in a.dose_levels.split(",")]
    expect = dict(zip(SPLITS, map(int, a.expect.split(",")))) if a.expect else {}
    manifest = {"preset": PRESET, "overrides": OVERRIDES, "view": VIEW, "mode": "caption", "format": FMT,
                "rounding": ROUNDING, "pilot": "speed tag only, K = 1", "seed": a.seed,
                "tokenizer": {"model": tok.BASE_MODEL, "revision": tok.REVISION, "files_sha256": tok.file_hashes(),
                              "eos": tok.eos_token(), "eos_id": tok.eos_id()},
                "git_head": git_head(), "price_source": pricing.SOURCE, "price_read_on": pricing.READ_ON,
                "splits": {}}
    data = {}
    print(f"== speed-only pilot | {FMT} @ {ROUNDING:g} m | {PRESET} with {OVERRIDES} -> {OUT.relative_to(REPO_ROOT)}")
    print("| split | examples | tokens total | prompt / example | completion / example | max | boundary mismatches |")
    print("|---|---|---|---|---|---|---|")
    for sp in SPLITS:
        recs = build_split(sp)
        if sp in expect and len(recs) != expect[sp]:
            raise SystemExit(f"{sp}: {len(recs)} clips, expected {expect[sp]}")
        sha = write_jsonl(recs, OUT / f"caption_{sp}.jsonl")
        n = np.array([r["n_total"] for r in recs])
        manifest["splits"][sp] = {"file": str((OUT / f"caption_{sp}.jsonl").relative_to(REPO_ROOT)), "sha256": sha,
                                  "n_examples": len(recs), "modes": {"caption": len(recs), "continue": 0},
                                  "tokens_total": int(n.sum()),
                                  "tokens_completion": int(sum(r["n_completion"] for r in recs)),
                                  "tokens_per_example_mean": float(n.mean()), "tokens_per_example_max": int(n.max()),
                                  "boundary_mismatches": sum(not r["boundary_ok"] for r in recs)}
        s = manifest["splits"][sp]
        print(f"| {sp} | {len(recs)} | {s['tokens_total']:,} | {np.mean([r['n_prompt'] for r in recs]):.0f} | "
              f"{np.mean([r['n_completion'] for r in recs]):.0f} | {s['tokens_per_example_max']:,} | "
              f"{s['boundary_mismatches']} |")
        data[sp] = recs
    tr = manifest["splits"]["train"]["tokens_total"]
    manifest["cost_usd"] = {"per_epoch": pricing.train_cost(tr),
                            "basis": "all train tokens (prompt + completion) x training price"}
    (OUT / "manifest_caption.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"cost      train ${pricing.train_cost(tr):.2f} per epoch "
          f"({tr:,} tokens x ${pricing.PRICES[tok.BASE_MODEL]['train']}/1M); {a.epochs} epoch(s) "
          f"${a.epochs * pricing.train_cost(tr):.2f} before validation passes (see river_train.py dry run)")

    # ---- checks: the tag varies across clips and equals the measured speed of the target text
    print("\n== tag checks")
    for sp in SPLITS:
        tags = np.array([r["speed_tag"] for r in data[sp]])
        meas = np.array([r["speed_measured"] for r in data[sp]])
        raw = np.array([r["speed_raw"] for r in data[sp]])
        rep = np.array([measured_speed(*_reparse(r), r["rate_hz"]) for r in data[sp]])
        print(f"{sp:5s} tag p10/p50/p90 {np.percentile(tags, [10, 50, 90]).round(2)}, min {tags.min():.1f}, "
              f"max {tags.max():.1f}, {len(np.unique(tags))} distinct values; "
              f"|tag - measured| max {np.abs(tags - meas).max():.3f}; re-measured from the completion text: "
              f"max diff {np.abs(rep - meas).max():.1e}; grid vs raw positions: "
              f"mean {np.mean(meas - raw):+.3f} m/s, Spearman {spearman(meas, raw):.3f}")
        if np.abs(tags - meas).max() > 0.05 + 1e-9 or np.abs(rep - meas).max() > 1e-9:
            raise SystemExit(f"{sp}: tag does not match the measured speed")
        if len(np.unique(tags)) < 5:
            raise SystemExit(f"{sp}: the tag barely varies")
    ex = data["train"][0]
    print(f"\nexample {ex['id']}: {ex['n_prompt']} prompt + {ex['n_completion']} completion tokens; prompt tail:")
    print("\n".join("    " + x[:110] for x in ex["prompt"].splitlines()[-4:]))

    # ---- held-out eval prompts (test match only)
    ev = eval_prompts(data["test"], a.n_asked, a.n_dose, levels, a.k, a.seed)
    write_jsonl_plain(ev, OUT / "eval_prompts.jsonl")
    pin = sum(r["n_prompt_tokens"] * r["num_samples"] for r in ev)
    pout = sum(r["max_tokens"] * r["num_samples"] for r in ev)
    tr_tags = np.array([r["speed_tag"] for r in data["train"]])
    print(f"\n== eval prompts (test match J03WMX only) -> {(OUT / 'eval_prompts.jsonl').relative_to(REPO_ROOT)}")
    print(f"speed_asked {sum(r['pair'] == 'speed_asked' for r in ev)} prompts, speed_dose "
          f"{sum(r['pair'] == 'speed_dose' for r in ev)} prompts ({a.n_dose} clips x levels {levels}); "
          f"x{a.k} samples = {len(ev) * a.k} samples")
    print(f"dose levels as train percentiles: "
          + ", ".join(f"{v:.1f} -> p{100 * np.mean(tr_tags < v):.0f}" for v in levels))
    print(f"sampling cost at most ${pricing.sample_cost(pin, pout, tok.BASE_MODEL):.2f} "
          f"(prompt {pin:,} tokens, output at most {pout:,}: max_tokens {ev[0]['max_tokens']:,})")
    return 0


def _reparse(r: dict):
    p = parse(r["completion"], r["rounding"], r["format"])
    return p.xy, p.ball


def write_jsonl_plain(recs: list[dict], path: Path) -> None:
    for r in recs:
        assert_record_allowed(r)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
