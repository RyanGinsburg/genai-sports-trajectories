"""Multi-tag caption retrain ("back-and-forth" prompts): training file, eval prompts, tag survey.

    .venv/bin/python scripts/trackA/build_multitag.py              # build + print tag survey, tokens, cost
    .venv/bin/python scripts/trackA/build_multitag.py --survey-only  # distributions only, writes nothing

Plan and pass criteria: docs/TRACK_A_CAPTION_PLAN.md, "Multi-tag retrain". Local only; no network.

20 s clips (50 frames at 2.5 Hz), preset gen_20s_2p5hz as in the delta model (train stride 10 s,
val/test 20 s), idsse_only view. One caption-mode example per clip. The prompt carries one tag
line right before the frames, as in the speed pilot:

    Task: generate a clip that matches the tags.
    <format instructions, header as in every Track A prompt>
    Tags: speed 2.4, ball halfway crossings 2
    Clip, 20 s (50 frames):

Both tags are measured with src/trackA/descriptors.describe on the positions the completion
encodes (the 0.5 m grid text parsed back), so generated clips are measured with the same code:
  speed     speed_mean: mean player speed over 22 players and 0.4 s steps, rounded to 0.1 m/s
  crossings half_cross: ball crossings of the halfway line (x = 0) with a +-1 m hysteresis band

The survey also reports possession changes (IDSSE possession data vs the positions-only proxy)
and two continuous ball measures, to justify the tag choice. 8 s clips are surveyed for comparison.

Output (git-ignored): data/processed/river/multitag_r0p5/
  caption_{train,val,test}.jsonl + manifest_caption.json   (read by river_train.py --data-dir)
  eval_prompts.jsonl   held-out test-match prompts for river_sample.py --prompts:
    asked       --n-asked test clips with their own two tags (as stated, both tags)
    speed_dose  --n-dose of those clips, speed set to each --speed-levels value, crossings own
    cross_dose  the same clips, crossings set to each --cross-levels value, speed own
"""

from __future__ import annotations

import argparse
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
from src.trackA.descriptors import MatchContext, describe  # noqa: E402
from src.trackA.examples import frames_text, instructions  # noqa: E402
from src.trackA.serialize import header, parse  # noqa: E402

SPLITS = ("train", "val", "test")
FMT, ROUNDING = "delta", 0.5
OUT = REPO_ROOT / "data" / "processed" / "river" / "multitag_r0p5"
TASK = "generate a clip that matches the tags."
TAGS = ("speed", "crossings")
_TAG = "Tags: speed {:.1f}, ball halfway crossings {:d}\n"
LENGTHS = {"20s": {}, "8s": {"input_s": 8.0, "stride_s": 8.0}}


def measure(xy, ball, rate_hz: float) -> dict:
    d = describe(np.asarray(xy, float), np.asarray(ball, float), rate_hz)
    return {"speed": float(d["speed_mean"]), "crossings": int(d["half_cross"])}


def tag_line(speed: float, crossings: int) -> str:
    return _TAG.format(speed, int(crossings))


def render_prompt(speed: float, crossings: int, jerseys, n_frames: int, rate_hz: float) -> str:
    return (instructions(TASK, FMT, ROUNDING)
            + header(ROUNDING, FMT, jerseys, rate_hz, n_frames) + "\n"
            + tag_line(speed, crossings)
            + f"Clip, {n_frames / rate_hz:g} s ({n_frames} frames):\n")


def survey_row(c, ctx: MatchContext, length: str, split: str) -> dict:
    """Candidate tags on the grid-parsed positions (what the model sees and what it would emit)."""
    p = parse(frames_text(c.xy, c.ball, FMT, ROUNDING), ROUNDING, FMT)
    d = describe(p.xy, p.ball, c.rate_hz, ctx.possession(c))
    bx = p.ball[:, 0]
    v = bx[~np.isnan(bx)]
    return {"length": length, "split": split, "clip_id": c.clip_id, "speed": d["speed_mean"],
            "crossings": d["half_cross"], "poss_data": d["poss_changes"], "poss_proxy": d["poss_changes_proxy"],
            "proxy_agreement": d["proxy_agreement"],
            "ball_x_range": float(v.max() - v.min()) if v.size else float("nan"),
            "ball_x_travel": float(np.abs(np.diff(v)).sum()) if v.size > 1 else float("nan")}


def clip_record(c, split: str) -> dict:
    completion = frames_text(c.xy, c.ball, FMT, ROUNDING)
    p = parse(completion, ROUNDING, FMT)
    if p.report["validity_rate"] != 1.0 or len(p.xy) != c.n_frames:
        raise SystemExit(f"{c.clip_id}: completion does not parse back cleanly")
    m = measure(p.xy, p.ball, c.rate_hz)
    speed, cross = round(m["speed"], 1), m["crossings"]
    prompt = render_prompt(speed, cross, c.jerseys, c.n_frames, c.rate_hz)
    rec = {"id": f"{c.clip_id}|caption", "game_id": c.game_id, "dataset": c.dataset, "split": split,
           "mode": "caption", "format": FMT, "rounding": ROUNDING, "clip_id": c.clip_id,
           "caption": tag_line(speed, cross).strip(), "labels": [], "speed_tag": speed, "cross_tag": cross,
           "speed_measured": m["speed"], "jerseys": c.jerseys, "n_frames": c.n_frames, "rate_hz": c.rate_hz,
           "prompt": prompt, "completion": completion, "eos": tok.eos_token()}
    rec.update(tokenize_example(prompt, completion))
    return rec


def eval_prompts(test: list[dict], n_asked: int, n_dose: int, speed_levels: list[float], cross_levels: list[int],
                 k: int, seed: int, slack: float = 1.25) -> list[dict]:
    """Prompt records in river_sample.py's format (kind 'steer'; pair asked / speed_dose / cross_dose)."""
    asked = sorted(random.Random(f"{seed}|multitag|eval").sample(test, min(n_asked, len(test))),
                   key=lambda r: r["clip_id"])
    dose = sorted(random.Random(f"{seed}|multitag|dose").sample(asked, min(n_dose, len(asked))),
                  key=lambda r: r["clip_id"])
    items = [("asked", r, r["speed_tag"], r["cross_tag"]) for r in asked]
    items += [("speed_dose", r, v, r["cross_tag"]) for r in dose for v in speed_levels]
    items += [("cross_dose", r, r["speed_tag"], c) for r in dose for c in cross_levels]
    mt = math.ceil(slack * max(r["n_completion"] for r in test))
    out = []
    for i, (pair, r, sp, cr) in enumerate(items):
        side = f"{sp:.1f}" if pair == "speed_dose" else (str(cr) if pair == "cross_dose" else "own")
        rec = {"kind": "steer", "pair": pair, "side": side, "rule": None, "clip_id": r["clip_id"],
               "game_id": r["game_id"], "dataset": r["dataset"], "split": "test", "in_frames": 0,
               "n_expected_frames": r["n_frames"], "prompt": render_prompt(sp, cr, r["jerseys"], r["n_frames"],
                                                                         r["rate_hz"]),
               "caption": tag_line(sp, cr).strip(), "labels": [],
               "requested": {"speed": sp, "crossings": cr},
               "real": {"speed": r["speed_measured"], "crossings": r["cross_tag"]},
               "n_true_completion_tokens": r["n_completion"], "num_samples": k,
               "id": f"steer|{pair}|{side}|{r['clip_id']}", "index": i, "format": FMT, "rounding": ROUNDING,
               "max_tokens": mt}
        assert_record_allowed(rec)
        rec["n_prompt_tokens"] = tok.count(rec["prompt"])
        out.append(rec)
    if len({r["id"] for r in out}) != len(out):
        raise SystemExit("duplicate eval prompt ids")
    return out


# ---------------------------------------------------------------- survey printing

def _bands(x: np.ndarray, edges: tuple[float, float]) -> tuple[int, int, int]:
    lo, hi = edges
    return int((x < lo).sum()), int(((x >= lo) & (x < hi)).sum()), int((x >= hi).sum())


def print_survey(rows: list[dict]) -> dict:
    import pandas as pd  # noqa: PLC0415
    df = pd.DataFrame(rows)
    tr20 = df[(df.length == "20s") & (df.split == "train")]
    q = np.percentile(tr20.speed, [100 / 3, 200 / 3]).round(1)
    bands = {"speed": (float(q[0]), float(q[1])), "crossings": (1, 2), "poss_data": (1, 3), "poss_proxy": (1, 3),
             "ball_x_travel": tuple(np.percentile(tr20.ball_x_travel, [100 / 3, 200 / 3]).round(0))}
    labels = {"speed": f"< {bands['speed'][0]} / {bands['speed'][0]}-{bands['speed'][1]} / >= {bands['speed'][1]} m/s",
              "crossings": "0 / 1 / 2+", "poss_data": "0 / 1-2 / 3+", "poss_proxy": "0 / 1-2 / 3+",
              "ball_x_travel": f"< {bands['ball_x_travel'][0]:g} / mid / >= {bands['ball_x_travel'][1]:g} m"}
    print("\n== tag survey (grid-parsed positions; bands: speed and ball x travel = 20 s train tertiles)")
    print("| clips | split | n | tag | p10 / p50 / p90 | mean | low / medium / high (bands) |")
    print("|---|---|---|---|---|---|---|")
    for length in LENGTHS:
        for sp in SPLITS:
            d = df[(df.length == length) & (df.split == sp)]
            for t in ("speed", "crossings", "poss_data", "poss_proxy", "ball_x_travel"):
                x = d[t].to_numpy(float)
                lo, mid, hi = _bands(x, bands[t])
                p = np.percentile(x, [10, 50, 90])
                fmt = "{:.2f}" if t == "speed" else "{:.0f}"
                print(f"| {length} | {sp} | {len(d)} | {t} | {' / '.join(fmt.format(v) for v in p)} | "
                      f"{x.mean():.2f} | {lo} / {mid} / {hi} ({labels[t]}) |")
    for length in LENGTHS:
        t = df[(df.length == length) & (df.split == "train")]
        print(f"\n{length} train: possession changes, proxy vs IDSSE data: Spearman "
              f"{t[['poss_proxy', 'poss_data']].corr('spearman').iloc[0, 1]:.2f}, same count in "
              f"{(t.poss_proxy == t.poss_data).mean():.0%} of clips, mean {t.poss_proxy.mean():.2f} vs "
              f"{t.poss_data.mean():.2f}; per-sample possessor agreement {t.proxy_agreement.mean():.0%}")
        c = t[["speed", "crossings", "poss_data", "ball_x_travel"]].corr("spearman").round(2)
        print(f"{length} train Spearman between tags: speed-crossings {c.loc['speed', 'crossings']:+.2f}, "
              f"speed-possession {c.loc['speed', 'poss_data']:+.2f}, crossings-possession "
              f"{c.loc['crossings', 'poss_data']:+.2f}, crossings-ball x travel {c.loc['crossings', 'ball_x_travel']:+.2f}")
    return bands


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey-only", action="store_true", help="print the tag survey, write nothing")
    ap.add_argument("--n-asked", type=int, default=60)
    ap.add_argument("--n-dose", type=int, default=20)
    ap.add_argument("--speed-levels", default="1.9,2.4,3.0", help="20 s train p10 / p50 / p90")
    ap.add_argument("--cross-levels", default="0,1,3", help="20 s train: 32%% of clips 0, 35%% 1, 13%% 3+")
    ap.add_argument("--k", type=int, default=2, help="samples per eval prompt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3, help="only for the printed cost")
    ap.add_argument("--expect", default="770,88,115", help="expected 20 s clip counts train,val,test ('' to skip)")
    a = ap.parse_args(argv)

    rows = []
    for length, ov in LENGTHS.items():
        for sp in SPLITS:
            for g in split_games(sp):
                m = load_normalized(g)
                ctx = MatchContext(m)
                rows += [survey_row(c, ctx, length, sp) for c in clips_from_match(m, sp, PRESET, **ov)]
    print_survey(rows)
    if a.survey_only:
        return 0

    expect = dict(zip(SPLITS, map(int, a.expect.split(",")))) if a.expect else {}
    manifest = {"preset": PRESET, "overrides": {}, "view": VIEW, "mode": "caption", "format": FMT,
                "rounding": ROUNDING, "multitag": list(TAGS), "seed": a.seed,
                "tokenizer": {"model": tok.BASE_MODEL, "revision": tok.REVISION, "files_sha256": tok.file_hashes(),
                              "eos": tok.eos_token(), "eos_id": tok.eos_id()},
                "git_head": git_head(), "price_source": pricing.SOURCE, "price_read_on": pricing.READ_ON,
                "splits": {}}
    data = {}
    print(f"\n== multi-tag training file | {FMT} @ {ROUNDING:g} m | {PRESET} -> {OUT.relative_to(REPO_ROOT)}")
    print("| split | examples | tokens total | prompt / example | completion / example | max | boundary mismatches |")
    print("|---|---|---|---|---|---|---|")
    for sp in SPLITS:
        recs = [clip_record(c, sp) for g in split_games(sp) for c in clips_from_match(load_normalized(g), sp, PRESET)]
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
    print(f"cost      train ${pricing.train_cost(tr):.2f} per epoch; {a.epochs} epochs "
          f"${a.epochs * pricing.train_cost(tr):.2f} before validation passes (see river_train.py dry run)")

    print("\n== tag checks (tags re-measured from the completion text)")
    for sp in SPLITS:
        for r in data[sp]:
            p = parse(r["completion"], ROUNDING, FMT)
            m = measure(p.xy, p.ball, r["rate_hz"])
            if abs(m["speed"] - r["speed_tag"]) > 0.05 + 1e-9 or m["crossings"] != r["cross_tag"]:
                raise SystemExit(f"{r['id']}: tags do not match the completion")
        sp_t = np.array([r["speed_tag"] for r in data[sp]])
        cr_t = np.array([r["cross_tag"] for r in data[sp]])
        print(f"{sp:5s} OK: speed {len(np.unique(sp_t))} distinct values ({sp_t.min():.1f}-{sp_t.max():.1f}); "
              f"crossings {dict(zip(*np.unique(cr_t, return_counts=True)))}")
        if len(np.unique(sp_t)) < 5 or len(np.unique(cr_t)) < 3:
            raise SystemExit(f"{sp}: a tag barely varies")
    ex = data["train"][0]
    print(f"\nexample {ex['id']}: {ex['n_prompt']} prompt + {ex['n_completion']} completion tokens; prompt tail:")
    print("\n".join("    " + x[:110] for x in ex["prompt"].splitlines()[-3:]))

    ev = eval_prompts(data["test"], a.n_asked, a.n_dose, [float(x) for x in a.speed_levels.split(",")],
                      [int(x) for x in a.cross_levels.split(",")], a.k, a.seed)
    path = OUT / "eval_prompts.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in ev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pin = sum(r["n_prompt_tokens"] * r["num_samples"] for r in ev)
    pout = sum(r["max_tokens"] * r["num_samples"] for r in ev)
    exp_out = sum(r["n_true_completion_tokens"] * r["num_samples"] for r in ev)
    print(f"\n== eval prompts (test match J03WMX only) -> {path.relative_to(REPO_ROOT)}")
    for pair in ("asked", "speed_dose", "cross_dose"):
        n = sum(r["pair"] == pair for r in ev)
        print(f"{pair:10s} {n} prompts x {a.k} = {n * a.k} samples")
    print(f"sampling cost: at most ${pricing.sample_cost(pin, pout, tok.BASE_MODEL):.2f} (every sample runs to "
          f"max_tokens {ev[0]['max_tokens']:,}); expected about ${pricing.sample_cost(pin, exp_out, tok.BASE_MODEL):.2f} "
          f"(samples as long as the real clips)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
