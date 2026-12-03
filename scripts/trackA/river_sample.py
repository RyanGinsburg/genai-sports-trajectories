"""Sample the fine-tuned model on held-out IDSSE prompts. DRY RUN BY DEFAULT.

    # dry run: build prompts (test split), show planned calls and the cost; no network
    .venv/bin/python scripts/trackA/river_sample.py

    # offline fake models (no network): same output format as a real run
    .venv/bin/python scripts/trackA/river_sample.py --fake gt
    .venv/bin/python scripts/trackA/river_sample.py --fake cv

    # real run (the user only): checkpoint from river_train.py, key in RIVER_API_KEY
    .venv/bin/python scripts/trackA/river_sample.py --checkpoint river://... --run --max-usd 5

Prompts (src/trackA/examples.py, the same text as in training; test split, J03WMX):
  continue  every usable test clip: first --continue-in-s s observed, the rest generated
  steer     contrasting pairs of captions from real test clips that carry the label:
            turnovers (frequent vs few), end_to_end vs one_sided (sustained pressure without
            end_to_end), tempo (high vs slow); --steer-per-side clips per side
Output: data/processed/river/samples/<name>/prompts.jsonl (+ samples.jsonl with --run/--fake).
Calls: session.submit_sampling_batch(prompts, base_model, checkpoint, num_samples, max_tokens,
temperature, stop, seed), at most 128 samples per call (docs.river.ai/python-api).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA import pricing, tokenizer as tok  # noqa: E402
from src.trackA.allowlist import assert_record_allowed  # noqa: E402
from src.trackA.captions import caption, labels_for, load_thresholds  # noqa: E402
from src.trackA.clips import clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import MatchContext, describe_clip  # noqa: E402
from src.trackA.examples import frames_text, render_caption_prompt, render_continue  # noqa: E402
from src.trackA.fake_models import fake_text  # noqa: E402
from src.trackA.river_io import MAX_SAMPLES_PER_BATCH, Budget, api_key, drain_completions, import_river, make_logger  # noqa: E402

SAMPLES_ROOT = REPO_ROOT / "data" / "processed" / "river" / "samples"
PAIRS = {   # pair -> (side A label rule, side B label rule)
    "turnovers": (("turnovers_frequent",), ("turnovers_few",)),
    "end_to_end_vs_one_sided": (("end_to_end",), ("sustained_pressure", "-end_to_end")),
    "tempo": (("tempo_high",), ("tempo_slow",)),
}


def has(labels: list[str], rule: tuple[str, ...]) -> bool:
    return all((r[1:] not in labels) if r.startswith("-") else (r in labels) for r in rule)


def test_clips(split: str = "test"):
    th = load_thresholds()
    out = []
    for g in split_games(split):
        m = load_normalized(g)
        ctx = MatchContext(m)
        for c in clips_from_match(m, split):
            d = describe_clip(c, ctx)
            out.append((c, d, labels_for(d, th)))
    return out


def build_prompts(fmt: str, rounding: float, in_s: float, per_side: int, seed: int, split: str = "test",
                  k_continue: int = 1, k_steer: int = 2, slack: float = 1.25, n_continue: int = 0) -> list[dict]:
    """n_continue > 0: a seeded subset of that many continue clips (smoke runs, best-of-k)."""
    clips = test_clips(split)
    recs = []
    cont = clips
    if n_continue:
        cont = sorted(random.Random(f"{seed}|continue").sample(clips, min(n_continue, len(clips))),
                      key=lambda x: x[0].clip_id)
    for c, d, labs in cont:
        k = int(round(in_s * c.rate_hz))
        prompt, completion = render_continue(c, fmt, rounding, k)
        recs.append({"kind": "continue", "pair": None, "side": None, "clip_id": c.clip_id,
                     "game_id": c.game_id, "dataset": c.dataset, "split": split, "in_frames": k,
                     "n_expected_frames": c.n_frames - k, "prompt": prompt, "caption": None, "labels": labs,
                     "n_true_completion_tokens": tok.count(completion) + 1, "num_samples": k_continue})
    rng = random.Random(f"{seed}|steer")
    for pair, rules in PAIRS.items():
        for side, rule in zip("AB", rules):
            pool = [(c, d, labs) for c, d, labs in clips if has(labs, rule)]
            for c, d, labs in sorted(rng.sample(pool, min(per_side, len(pool))), key=lambda x: x[0].clip_id):
                cap = caption(d, labs, seed, c.clip_id)
                prompt = render_caption_prompt(cap, c.jerseys, fmt, rounding, c.n_frames, c.rate_hz)
                recs.append({"kind": "steer", "pair": pair, "side": side, "rule": list(rule), "clip_id": c.clip_id,
                             "game_id": c.game_id, "dataset": c.dataset, "split": split, "in_frames": 0,
                             "n_expected_frames": c.n_frames, "prompt": prompt, "caption": cap, "labels": labs,
                             "n_true_completion_tokens": tok.count(frames_text(c.xy, c.ball, fmt, rounding)) + 1,
                             "num_samples": k_steer})
    for i, r in enumerate(recs):
        assert_record_allowed(r)
        r.update(id=f"{r['kind']}|{r['pair'] or '-'}|{r['side'] or '-'}|{r['clip_id']}", index=i, format=fmt,
                 rounding=rounding, n_prompt_tokens=tok.count(r["prompt"]))
    for kind in ("continue", "steer"):
        rs = [r for r in recs if r["kind"] == kind]
        mt = math.ceil(slack * max(r["n_true_completion_tokens"] for r in rs)) if rs else 0
        for r in rs:
            r["max_tokens"] = mt
    return recs


def estimate(recs: list[dict], model: str) -> tuple[int, int, float]:
    pin = sum(r["n_prompt_tokens"] * r["num_samples"] for r in recs)
    pout = sum(r["max_tokens"] * r["num_samples"] for r in recs)
    return pin, pout, pricing.sample_cost(pin, pout, model)


def chunks(recs: list[dict]) -> list[list[dict]]:
    """Group prompts with the same (num_samples, max_tokens) into calls of <= 128 samples."""
    out, cur, key = [], [], None
    for r in recs:
        k = (r["num_samples"], r["max_tokens"])
        if cur and (k != key or (len(cur) + 1) * r["num_samples"] > MAX_SAMPLES_PER_BATCH):
            out.append(cur)
            cur = []
        cur.append(r)
        key = k
    if cur:
        out.append(cur)
    return out


def write_jsonl(recs: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", choices=("delta", "nolabel"), default="delta")
    ap.add_argument("--rounding", type=float, default=0.5)
    ap.add_argument("--continue-in-s", type=float, default=8.0)
    ap.add_argument("--steer-per-side", type=int, default=10)
    ap.add_argument("--k-continue", type=int, default=1, help="samples per continue prompt")
    ap.add_argument("--n-continue", type=int, default=0, help="continue prompts on a seeded subset of N test clips (0 = all 115)")
    ap.add_argument("--best-of-k", type=int, default=0, metavar="K",
                    help="best-of-k mode: K (3-5) samples per continue prompt on --n-continue clips (default 20); "
                         "evaluate.py then reports minADE next to the single-sample ADE")
    ap.add_argument("--k-steer", type=int, default=2, help="samples per steering prompt")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-model", default=tok.BASE_MODEL)
    ap.add_argument("--checkpoint", default=None, help="river:// path from river_train.py (inference checkpoint)")
    ap.add_argument("--project", default="trackA")
    ap.add_argument("--name", default=None, help="output folder name under data/processed/river/samples/")
    ap.add_argument("--fake", choices=("gt", "cv"), default=None, help="offline fake model instead of River")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-usd", type=float, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.run and a.fake:
        raise SystemExit("--run and --fake are exclusive")
    if a.run and a.max_usd is None:
        raise SystemExit("--run needs --max-usd (a hard spend cap in USD)")
    if a.run and not a.checkpoint:
        raise SystemExit("--run needs --checkpoint river://... (printed at the end of river_train.py)")
    if a.best_of_k:
        if not 3 <= a.best_of_k <= 5:
            raise SystemExit("--best-of-k must be 3, 4 or 5")
        a.k_continue = a.best_of_k
        a.n_continue = a.n_continue or 20
    recs = build_prompts(a.format, a.rounding, a.continue_in_s, a.steer_per_side, a.seed,
                         k_continue=a.k_continue, k_steer=a.k_steer, n_continue=a.n_continue)
    name = a.name or (f"fake-{a.fake}_{a.format}" if a.fake else f"{a.format}_{time.strftime('%Y%m%d-%H%M%S')}")
    out = SAMPLES_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(recs, out / "prompts.jsonl")
    pin, pout, cost = estimate(recs, a.base_model)
    n_cont = sum(r["kind"] == "continue" for r in recs)
    by_pair = {p: {s: sum(r["pair"] == p and r["side"] == s for r in recs) for s in "AB"} for p in PAIRS}
    cs = chunks(recs)
    print("FAKE MODEL " + a.fake if a.fake else ("RUN" if a.run else "DRY RUN (no network calls)"))
    print(f"prompts   {len(recs)}: continue {n_cont} (x{a.k_continue}), steer {by_pair} (x{a.k_steer}) -> {out.relative_to(REPO_ROOT)}/prompts.jsonl")
    mt = {k: next((r['max_tokens'] for r in recs if r['kind'] == k), 0) for k in ('continue', 'steer')}
    print(f"tokens    prompt {pin:,}; output at most {pout:,} (max_tokens continue {mt['continue']:,}, steer {mt['steer']:,}: "
          f"1.25 x the longest true completion)")
    print(f"cost      at most ${cost:.2f} (input ${pricing.PRICES[a.base_model]['sample_input']}/1M, output "
          f"${pricing.PRICES[a.base_model]['sample_output']}/1M; {pricing.SOURCE}, {pricing.READ_ON})")
    print(f"planned   {len(cs)} x session.submit_sampling_batch(prompts=<<= {MAX_SAMPLES_PER_BATCH} samples>, "
          f"base_model={a.base_model!r}, checkpoint={a.checkpoint or '<river://...>'!r}, num_samples=k, "
          f"max_tokens=..., temperature={a.temperature}, stop=[{tok.eos_token()!r}], seed={a.seed})")

    if a.fake:
        by_id = {c.clip_id: c for c, _, _ in test_clips()}
        samples = []
        for r in recs:
            text = fake_text(r, by_id[r["clip_id"]], a.fake)
            if text is None:
                continue
            for j in range(r["num_samples"]):
                samples.append({**{k: v for k, v in r.items() if k != "prompt"}, "sample_index": j, "text": text,
                                "n_output_tokens": tok.count(text), "stop_reason": "fake", "error": None,
                                "model": f"fake-{a.fake}"})
        write_jsonl(samples, out / "samples.jsonl")
        print(f"wrote {len(samples)} fake samples -> {(out / 'samples.jsonl').relative_to(REPO_ROOT)}")
        return 0
    if not a.run:
        return 0

    # ------------------------------------------------------------------ real run (user only)
    if cost > a.max_usd:
        raise SystemExit(f"worst-case ${cost:.2f} exceeds --max-usd {a.max_usd:.2f}; lower --k-* or --steer-per-side")
    key = api_key()
    river = import_river()
    log = make_logger("river_sample", out / "sample.log")
    budget = Budget(a.max_usd)
    samples = []
    from contextlib import closing  # noqa: PLC0415
    with closing(river.Client(api_key=key)) as client:
        models = client.get_capabilities()          # model names this key may use (docs: per account)
        if a.base_model not in models:
            raise SystemExit(f"{a.base_model} is not enabled for this API key; available: {sorted(models)}")
        with client.session(project=a.project) as session:
            for ci, ch in enumerate(cs, 1):
                worst = pricing.sample_cost(sum(r["n_prompt_tokens"] * r["num_samples"] for r in ch),
                                            sum(r["max_tokens"] * r["num_samples"] for r in ch), a.base_model)
                if not budget.can_spend(worst):
                    log.info("STOPPED before call %d/%d: spend cap ($%.2f spent, call worst case $%.2f)",
                             ci, len(cs), budget.spent, worst)
                    break
                pending = session.submit_sampling_batch(
                    prompts=[r["prompt"] for r in ch], base_model=a.base_model, checkpoint=a.checkpoint,
                    num_samples=ch[0]["num_samples"], max_tokens=ch[0]["max_tokens"], temperature=a.temperature,
                    stop=[tok.eos_token()], seed=a.seed)
                # River keeps running accepted requests even if waiting here fails; log their ids
                log.info("call %d/%d submitted: %d request ids %s", ci, len(cs),
                         len(pending.request_ids), ",".join(pending.request_ids))
                for comp in drain_completions(pending):
                    r = ch[comp.prompt_index]
                    s = comp.sample
                    n_out = len(s.tokens) if s is not None and s.tokens is not None else 0
                    budget.add(pricing.sample_cost(r["n_prompt_tokens"], n_out, a.base_model))
                    samples.append({**{k: v for k, v in r.items() if k != "prompt"}, "sample_index": comp.sample_index,
                                    "text": s.text if s is not None else "", "n_output_tokens": n_out,
                                    "stop_reason": getattr(s, "stop_reason", None) if s is not None else None,
                                    "error": None if comp.error is None else str(comp.error),
                                    "model": a.checkpoint})
                write_jsonl(samples, out / "samples.jsonl")
                log.info("call %d/%d done: %d samples so far, about $%.2f spent", ci, len(cs), len(samples), budget.spent)
    log.info("wrote %d samples -> %s. Evaluate: scripts/trackA/evaluate.py --samples %s", len(samples),
             out / "samples.jsonl", out / "samples.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
