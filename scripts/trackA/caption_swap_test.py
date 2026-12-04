"""Swapped-caption likelihood test: does the trained model use the caption at all? DRY RUN BY DEFAULT.

    # dry run: build the requests, print token counts and the cost; no network, no SDK import
    .venv/bin/python scripts/trackA/caption_swap_test.py
    .venv/bin/python scripts/trackA/caption_swap_test.py --dry-run --n 36

    # real run (the user only): key in RIVER_API_KEY
    .venv/bin/python scripts/trackA/caption_swap_test.py --run --max-usd 1

For held-out caption examples (default: data/processed/river/delta_r0p5/caption_test.jsonl, the
test match J03WMX, never trained on) the model's loss on the CLIP tokens only (weights 1 on the
completion + EOS, 0 on the prompt: the training datum, src/trackA/river_io.to_datum) is computed
under three prompts that differ only in the description line:

  a  correct   the clip's own caption (exactly the training-format prompt)
  b  swapped   the caption of a different held-out clip (seeded derangement; with --swap far,
               the donor whose stated speed differs most)
  c  none      the "Description: ..." line removed. NOTE: training never had a caption prompt
               without a description, so (c) is out of distribution; read it with care.

The completion tokens are identical across conditions, so the per-example difference b - a (and
c - a) compares like with like whatever River's loss normalisation is. If the model ignores
captions, b - a is about 0; if it uses them, b - a > 0 (the wrong caption makes the true clip less
likely). Reported: mean loss per condition, mean paired difference with a 95% bootstrap CI, the
share of examples with b > a, and per completion token (loss / weighted tokens, assuming River's
loss is a sum, which training logs suggest).

River calls (only with --run): create_model(base_model, LoraConfig(rank), checkpoint=<TRAINING
checkpoint>) -- forward() needs a live model, and an inference (sampler_weights) checkpoint
cannot be loaded for training -- then one model.forward([datum], loss_fn="cross_entropy") per
example and condition (batch of 1, so metrics["loss"] is that example's loss). Billing: forward is
billed as training tokens over the whole datum (prompt + completion; the 2026-12-03 Console showed
172,088 training tokens for a 32-clip validation forward). Client-side cap --max-usd.

Guards (real run): create_model + ONE probe forward (the smallest request) within --probe-timeout
(300 s); if it fails, nothing else is submitted. Then the other forwards one at a time inside one
client-side --batch-timeout (600 s); a timeout stops the run. No request is ever retried. Last, one
sampling request on the inference checkpoint (max_tokens 1, return_prompt_token_ids=True) checks
that River tokenizes the sampling text into the trained ids (--no-token-check to skip).
Outputs: data/processed/river/swap/<name>/ (requests.jsonl, results.jsonl, report.md, run.log).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA import pricing, tokenizer as tok  # noqa: E402
from src.trackA.allowlist import assert_record_allowed  # noqa: E402
from src.trackA.river_io import Budget, api_key, drain_completions, import_river, make_logger, to_datum  # noqa: E402

OUT_ROOT = REPO_ROOT / "data" / "processed" / "river" / "swap"
DEFAULT_DATA = "data/processed/river/delta_r0p5/caption_test.jsonl"
DEFAULT_CKPT = "river://150c45b2-361b-4e42-9a42-796255630e26/weights/delta-full-final"
DEFAULT_INF_CKPT = "river://150c45b2-361b-4e42-9a42-796255630e26/sampler_weights/delta-full-final-inf"
CONDITIONS = ("correct", "swapped", "none")
_DESC = re.compile(r"^Description: .*\n", re.M)
_SPEED = re.compile(r"Players averaged ([\d.]+) m/s")


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    for r in recs:
        assert_record_allowed(r)
        if r.get("mode") != "caption":
            raise SystemExit(f"{path}: {r['id']} is not a caption example")
    return recs


def stated_speed(caption: str) -> float:
    m = _SPEED.search(caption or "")
    return float(m.group(1)) if m else float("nan")


def pick(recs: list[dict], n: int, seed: int) -> list[dict]:
    if n <= 0 or n >= len(recs):
        return list(recs)
    return sorted(random.Random(f"{seed}|swap|pick").sample(recs, n), key=lambda r: r["id"])


def donors(recs: list[dict], seed: int, mode: str = "random") -> list[int]:
    """Index of the caption donor for each example: never itself, never an identical caption."""
    n = len(recs)
    if n < 2:
        raise SystemExit("need at least 2 examples to swap captions")
    if mode == "far":
        sp = [stated_speed(r["caption"]) for r in recs]
        return [max((j for j in range(n) if j != i and recs[j]["caption"] != recs[i]["caption"]),
                    key=lambda j: abs(sp[j] - sp[i]) if np.isfinite(sp[j] - sp[i]) else -1) for i in range(n)]
    rng = random.Random(f"{seed}|swap|derange")
    for _ in range(1000):
        perm = list(range(n))
        rng.shuffle(perm)
        if all(p != i and recs[p]["caption"] != recs[i]["caption"] for i, p in enumerate(perm)):
            return perm
    raise SystemExit("could not find a derangement with distinct captions")


def prompt_for(rec: dict, condition: str, donor: dict | None) -> str:
    p = rec["prompt"]
    line = f"Description: {rec['caption']}\n"
    if line not in p:
        raise SystemExit(f"{rec['id']}: description line not found in the prompt")
    if condition == "correct":
        return p
    if condition == "swapped":
        return p.replace(line, f"Description: {donor['caption']}\n", 1)
    if condition == "none":
        return p.replace(line, "", 1)
    raise ValueError(condition)


def build_requests(recs: list[dict], conditions: list[str], seed: int, swap: str) -> list[dict]:
    """One request per (example, condition); completion token ids taken unchanged from the record."""
    dn = donors(recs, seed, swap)
    out = []
    for i, r in enumerate(recs):
        comp_ids = r["input_ids"][r["n_prompt"]:]
        comp_w = r["weights"][r["n_prompt"]:]
        if tok.encode(r["prompt"]) != r["input_ids"][: r["n_prompt"]]:
            raise SystemExit(f"{r['id']}: the stored prompt does not re-tokenize to the trained ids")
        for cond in conditions:
            donor = recs[dn[i]] if cond == "swapped" else None
            prompt = prompt_for(r, cond, donor)
            p_ids = tok.encode(prompt)
            ids = p_ids + comp_ids
            out.append({"id": r["id"], "clip_id": r["clip_id"], "condition": cond,
                        "donor_id": donor["id"] if donor else None,
                        "stated_speed": stated_speed(r["caption"]),
                        "donor_stated_speed": stated_speed(donor["caption"]) if donor else None,
                        "prompt": prompt, "input_ids": ids, "weights": [0.0] * len(p_ids) + comp_w,
                        "n_prompt": len(p_ids), "n_completion": len(comp_ids),
                        "n_weighted": int(sum(1 for w in comp_w if w > 0)), "n_total": len(ids)})
    return out


def bootstrap_ci(x: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(results: list[dict], conditions: list[str]) -> dict:
    by = {}
    for r in results:
        if r.get("loss") is None:
            continue
        by.setdefault(r["id"], {})[r["condition"]] = r
    rep = {"n_examples_complete": 0, "conditions": {}, "paired": {}}
    complete = {k: v for k, v in by.items() if all(c in v for c in conditions)}
    rep["n_examples_complete"] = len(complete)
    for c in conditions:
        loss = np.array([v[c]["loss"] for v in complete.values()], float)
        per_tok = np.array([v[c]["loss"] / v[c]["n_weighted"] for v in complete.values()], float)
        rep["conditions"][c] = {"mean_loss": float(loss.mean()) if len(loss) else float("nan"),
                                "mean_loss_per_token": float(per_tok.mean()) if len(per_tok) else float("nan")}
    for c in conditions:
        if c == "correct":
            continue
        d = np.array([v[c]["loss"] - v["correct"]["loss"] for v in complete.values()], float)
        dt = np.array([(v[c]["loss"] - v["correct"]["loss"]) / v["correct"]["n_weighted"]
                       for v in complete.values()], float)
        lo, hi = bootstrap_ci(d)
        lot, hit = bootstrap_ci(dt)
        rep["paired"][f"{c}_minus_correct"] = {
            "mean": float(d.mean()) if len(d) else float("nan"), "ci95": [lo, hi],
            "mean_per_token": float(dt.mean()) if len(dt) else float("nan"), "ci95_per_token": [lot, hit],
            "share_positive": float((d > 0).mean()) if len(d) else float("nan"),
            "n_positive": int((d > 0).sum()), "n": int(len(d))}
    return rep


def report_md(rep: dict, meta: dict) -> str:
    L = [f"# Swapped-caption likelihood test: {meta['name']}", "",
         *([f"status: **{meta['status']}**; forwards ok {meta['n_forwards_ok']}, failed {len(meta['failures'])}; "
            f"about ${meta['spent_usd_estimate']:.2f} (client estimate)", ""] if "status" in meta else []),
         f"checkpoint {meta['checkpoint']}; data {meta['data']}; {rep['n_examples_complete']} examples "
         f"with all conditions; swap={meta['swap']}, seed={meta['seed']}", "",
         "| condition | mean loss | mean loss per completion token |", "|---|---|---|"]
    for c, v in rep["conditions"].items():
        L.append(f"| {c} | {v['mean_loss']:.2f} | {v['mean_loss_per_token']:.5f} |")
    L += ["", "| paired difference | mean [95% CI] | per token [95% CI] | examples > 0 | n |", "|---|---|---|---|---|"]
    for k, v in rep["paired"].items():
        L.append(f"| {k} | {v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | "
                 f"{v['mean_per_token']:+.5f} [{v['ci95_per_token'][0]:+.5f}, {v['ci95_per_token'][1]:+.5f}] | "
                 f"{v['n_positive']} | {v['n']} |")
    L += ["", "b - a > 0 with a CI above 0: the model uses the caption. A CI around 0: it ignores it.",
          "'none' is out of distribution (training always had a description line)."]
    for f in meta.get("failures", []):
        L.append(f"- failed: {f['stage']} {f['id']} ({f['condition']}): {f['kind']}, {f['error'][:200]}")
    if "token_check" in meta:
        L += ["", f"token-id check (River's tokenization of the sampling prompt vs the trained ids): "
                  f"{json.dumps(meta['token_check'])}"]
    return "\n".join(L) + "\n"


def write_jsonl(rows: list[dict], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA, help="held-out caption-mode training-format file")
    ap.add_argument("--n", type=int, default=36, help="examples (seeded subset; 0 = all)")
    ap.add_argument("--conditions", default="correct,swapped,none")
    ap.add_argument("--swap", choices=("random", "far"), default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT, help="TRAINING checkpoint (river://.../weights/<name>)")
    ap.add_argument("--base-model", default=tok.BASE_MODEL)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--project", default="trackA")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dry-run", action="store_true", help="explicit dry run (the default without --run)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-usd", type=float, default=None)
    ap.add_argument("--probe-timeout", type=float, default=300.0,
                    help="seconds for create_model + the single probe forward (also the token check); "
                         "on timeout nothing else is submitted")
    ap.add_argument("--batch-timeout", type=float, default=600.0,
                    help="client-side deadline in seconds for all forwards after the probe")
    ap.add_argument("--token-check-checkpoint", default=DEFAULT_INF_CKPT,
                    help="inference checkpoint for the one return_prompt_token_ids sampling request")
    ap.add_argument("--no-token-check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.run and a.dry_run:
        raise SystemExit("--run and --dry-run are exclusive")
    if a.run and a.max_usd is None:
        raise SystemExit("--run needs --max-usd (a hard spend cap in USD)")
    if "/sampler_weights/" in a.checkpoint:
        raise SystemExit("--checkpoint must be a training checkpoint (river://.../weights/<name>): "
                         "forward() runs on a live model created from it")
    conditions = [c.strip() for c in a.conditions.split(",") if c.strip()]
    if "correct" not in conditions or any(c not in CONDITIONS for c in conditions):
        raise SystemExit(f"--conditions must include 'correct' and use only {CONDITIONS}")
    data = REPO_ROOT / a.data
    recs = pick(load(data), a.n, a.seed)
    reqs = build_requests(recs, conditions, a.seed, a.swap)
    name = a.name or f"{data.parent.name}_{data.stem}_n{len(recs)}_{a.swap}"
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl([{k: v for k, v in r.items() if k not in ("input_ids", "weights")} for r in reqs],
                out / "requests.jsonl")
    tokens = sum(r["n_total"] for r in reqs)
    cost = pricing.train_cost(tokens, a.base_model)
    per_cond = {c: sum(r["n_total"] for r in reqs if r["condition"] == c) for c in conditions}
    print("RUN" if a.run else "DRY RUN (no network calls)")
    print(f"data      {data.relative_to(REPO_ROOT)}: {len(recs)} held-out caption examples (seed {a.seed}), "
          f"conditions {conditions}, swap {a.swap}")
    print(f"requests  {len(reqs)} x model.forward([1 datum], loss_fn='cross_entropy')")
    print(f"tokens    {tokens:,} in total ({', '.join(f'{c} {v:,}' for c, v in per_cond.items())}); "
          f"per example: prompt ~{np.mean([r['n_prompt'] for r in reqs]):.0f}, "
          f"completion {np.mean([r['n_completion'] for r in reqs]):.0f}")
    print(f"cost      ${cost:.2f} (all tokens x ${pricing.PRICES[a.base_model]['train']}/1M training price; "
          f"{pricing.SOURCE}, {pricing.READ_ON})")
    print(f"planned   model = session.create_model(base_model={a.base_model!r}, lora=LoraConfig(rank={a.lora_rank}), "
          f"checkpoint={a.checkpoint!r})")
    for r in reqs[: len(conditions)]:
        print(f"  e.g. {r['condition']:8s} {r['id']}: n_prompt {r['n_prompt']}, n_completion {r['n_completion']}, "
              f"weighted {r['n_weighted']}" + (f", donor {r['donor_id']}" if r["donor_id"] else ""))
        desc = _DESC.search(r["prompt"])
        print(f"       description line: {desc.group(0).strip()[:110] + '...' if desc else '(none)'}")
    print(f"output    {out.relative_to(REPO_ROOT)}/requests.jsonl")
    if not a.run:
        return 0

    # ------------------------------------------------------------------ real run (user only)
    if cost > a.max_usd:
        raise SystemExit(f"estimated ${cost:.2f} exceeds --max-usd {a.max_usd:.2f}; lower --n or --conditions")
    key = api_key()
    river = import_river()
    log = make_logger("caption_swap_test", out / "run.log")
    meta = {"name": name, "checkpoint": a.checkpoint, "data": str(data.relative_to(REPO_ROOT)), "swap": a.swap,
            "seed": a.seed, "probe_timeout_s": a.probe_timeout, "batch_timeout_s": a.batch_timeout}
    state = {"results": [], "failures": [], "status": "started", "token_check": {"status": "not run"},
             "budget": Budget(a.max_usd), "out": out}
    try:
        _real_run(a, river, key, reqs, conditions, log, state)
    finally:
        _finish(out, meta, conditions, state, log)
        if _HUNG:
            log.error("a call never returned (%s); exiting without closing the session", ", ".join(_HUNG))
            import logging, os  # noqa: E401, PLC0415
            logging.shutdown()
            sys.stdout.flush()
            os._exit(3)
    return 0 if state["status"] == "complete" else 2


def _timeout_types(river) -> tuple:
    return tuple({getattr(river, "RiverTimeoutError", TimeoutError), TimeoutError})


_HUNG: list[str] = []   # calls whose SDK timeout did not fire; the process then exits without closing the session


def _guarded(fn, timeout: float, what: str):
    """Run fn() with a client-side wall-clock deadline (backstop to the SDK's own timeout=)."""
    import threading  # noqa: PLC0415
    box = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = e
    t = threading.Thread(target=target, daemon=True, name=what)
    t.start()
    t.join(timeout + 30)
    if t.is_alive():
        _HUNG.append(what)
        raise TimeoutError(f"{what}: no answer within {timeout + 30:.0f} s (client-side deadline)")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _forward_row(r: dict, fr) -> dict:
    row = {k: v for k, v in r.items() if k not in ("input_ids", "weights", "prompt")}
    row["loss"] = float(fr.metrics["loss"])
    row["metrics"] = {k: float(v) for k, v in fr.metrics.items() if isinstance(v, (int, float))}
    lp = getattr(fr, "logprobs", None)
    if lp:
        arr = np.asarray(lp[0], float)
        w = np.asarray(r["weights"], float)
        if arr.shape == w.shape:
            row["nll_weighted_from_logprobs"] = float(-(arr * w).sum())
    return row


def _real_run(a, river, key, reqs, conditions, log, state) -> None:
    """Probe forward (stop if it fails) -> remaining forwards under one batch deadline -> token-id check.
    No retries anywhere: every request is submitted at most once."""
    timeouts = _timeout_types(river)
    budget, results, failures = state["budget"], state["results"], state["failures"]
    client = river.Client(api_key=key)
    try:
        models = client.get_capabilities()
        if a.base_model not in models:
            raise SystemExit(f"{a.base_model} is not enabled for this API key; available: {sorted(models)}")
        cm = client.session(project=a.project)
        session = cm.__enter__()
        try:
            _steps(a, river, session, reqs, log, state, timeouts, budget, results, failures)
        finally:
            if not _HUNG:           # closing a session with a hung call could block forever
                cm.__exit__(None, None, None)
    finally:
        if not _HUNG:
            client.close()


def _steps(a, river, session, reqs, log, state, timeouts, budget, results, failures) -> None:
    # 1. load the trained adapter (no tokens billed) and send ONE forward: the smallest request
    t0 = time.monotonic()
    state["status"] = "probe"
    probe = min((r for r in reqs if r["condition"] == "correct"), key=lambda r: r["n_total"])
    try:
        model = _guarded(lambda: session.create_model(
            base_model=a.base_model, lora=river.LoraConfig(rank=a.lora_rank), checkpoint=a.checkpoint,
            timeout=a.probe_timeout), a.probe_timeout, "create_model")
        log.info("model %s created from %s in %.0f s", getattr(model, "model_id", "?"), a.checkpoint,
                 time.monotonic() - t0)
        left = max(1.0, a.probe_timeout - (time.monotonic() - t0))
        log.info("probe: 1 forward (%s, %s, %d tokens), timeout %.0f s", probe["id"], probe["condition"],
                 probe["n_total"], left)
        budget.add(pricing.train_cost(probe["n_total"], a.base_model))
        fr = _guarded(lambda: model.forward([to_datum(probe)], loss_fn="cross_entropy", timeout=left),
                      left, "probe forward")
    except Exception as e:  # noqa: BLE001
        kind = "timeout" if isinstance(e, timeouts) else "error"
        failures.append({"id": probe["id"], "condition": probe["condition"], "stage": "probe",
                         "kind": kind, "error": f"{type(e).__name__}: {e}"[:500]})
        state["status"] = f"probe {kind}"
        log.error("STOPPED: the probe failed after %.0f s (%s: %s). Nothing else was submitted. "
                  "Check the River run page (worker, pending count) before trying again.",
                  time.monotonic() - t0, type(e).__name__, str(e)[:300])
        return
    dt = time.monotonic() - t0
    results.append(_forward_row(probe, fr))
    log.info("probe OK in %.0f s (loss %.2f). Remaining %d forwards, batch deadline %.0f s",
             dt, results[-1]["loss"], len(reqs) - 1, a.batch_timeout)

    # 2. the other forwards, one at a time, all inside one client-side deadline
    state["status"] = "batch"
    deadline = time.monotonic() + a.batch_timeout
    rest = [r for r in reqs if r is not probe]
    consecutive = 0
    for i, r in enumerate(rest, 1):
        left = deadline - time.monotonic()
        if left <= 0:
            state["status"] = "batch deadline"
            log.error("STOPPED: batch deadline (%.0f s) reached after %d/%d forwards; the rest were "
                      "not submitted", a.batch_timeout, i - 1, len(rest))
            return
        c = pricing.train_cost(r["n_total"], a.base_model)
        if not budget.can_spend(c):
            state["status"] = "spend cap"
            log.error("STOPPED before forward %d/%d: spend cap ($%.2f spent)", i, len(rest), budget.spent)
            return
        budget.add(c)       # counted even if it fails: a failed request may still be billed
        try:
            fr = _guarded(lambda: model.forward([to_datum(r)], loss_fn="cross_entropy", timeout=left),
                          left, f"forward {i}")
        except timeouts as e:
            failures.append({"id": r["id"], "condition": r["condition"], "stage": "batch",
                             "kind": "timeout", "error": f"{type(e).__name__}: {e}"[:500]})
            state["status"] = "batch deadline"
            log.error("STOPPED: forward %d/%d timed out (batch deadline); the rest were not submitted",
                      i, len(rest))
            return
        except Exception as e:  # noqa: BLE001
            failures.append({"id": r["id"], "condition": r["condition"], "stage": "batch",
                             "kind": "error", "error": f"{type(e).__name__}: {e}"[:500]})
            log.error("forward %d/%d failed (%s: %s); not retried", i, len(rest), type(e).__name__,
                      str(e)[:300])
            consecutive += 1
            if consecutive >= 3:
                state["status"] = "repeated errors"
                log.error("STOPPED: 3 failures in a row")
                return
            continue
        consecutive = 0
        results.append(_forward_row(r, fr))
        if i % 10 == 0 or i == len(rest):
            write_jsonl(results, state["out"] / "results.jsonl")
            log.info("%d/%d forwards, %.0f s left, about $%.2f spent", i + 1, len(reqs),
                     deadline - time.monotonic(), budget.spent)
    state["status"] = "complete"

    # 3. token-id check: one sampling request, 1 output token, on the inference checkpoint
    if a.no_token_check:
        state["token_check"] = {"status": "skipped (--no-token-check)"}
        return
    state["token_check"] = _token_check(a, session, probe, budget, log, timeouts)


def _token_check(a, session, probe: dict, budget, log, timeouts) -> dict:
    trained = probe["input_ids"][: probe["n_prompt"]]
    ckpt = a.token_check_checkpoint
    log.info("token check: 1 sampling request (max_tokens 1, return_prompt_token_ids) on %s, timeout %.0f s",
             ckpt, a.probe_timeout)
    budget.add(pricing.sample_cost(len(trained), 1, a.base_model))
    t0 = time.monotonic()
    try:
        def call():
            pending = session.submit_sampling_batch(
                prompts=[probe["prompt"]], base_model=a.base_model, checkpoint=ckpt, num_samples=1, max_tokens=1,
                temperature=1.0, stop=[tok.eos_token()], seed=a.seed, return_prompt_token_ids=True,
                timeout=a.probe_timeout)
            log.info("token check submitted: request ids %s", ",".join(getattr(pending, "request_ids", []) or []))
            return drain_completions(pending)
        comps = _guarded(call, a.probe_timeout, "token check")
    except Exception as e:  # noqa: BLE001
        kind = "timeout" if isinstance(e, timeouts) else "error"
        log.error("token check %s after %.0f s: %s: %s", kind, time.monotonic() - t0, type(e).__name__, str(e)[:300])
        return {"status": kind, "error": f"{type(e).__name__}: {e}"[:500]}
    s = comps[0].sample if comps else None
    if comps and comps[0].error is not None:
        return {"status": "error", "error": str(comps[0].error)[:500]}
    river_ids = list(getattr(s, "prompt_token_ids", None) or [])
    if not river_ids:
        return {"status": "not returned", "n_trained": len(trained)}
    out = {"status": "match" if river_ids == trained else "mismatch", "n_trained": len(trained),
           "n_river": len(river_ids), "prompt": probe["id"]}
    if river_ids != trained:
        k = next((j for j, (x, y) in enumerate(zip(river_ids, trained)) if x != y), min(len(river_ids), len(trained)))
        out.update(first_diff=k, river_around=river_ids[max(0, k - 3): k + 5], trained_around=trained[max(0, k - 3): k + 5],
                   river_text_around=tok.decode(river_ids[max(0, k - 3): k + 5]),
                   trained_text_around=tok.decode(trained[max(0, k - 3): k + 5]))
    log.info("token check: %s (River %d ids, trained %d ids)", out["status"], len(river_ids), len(trained))
    return out


def _finish(out: Path, meta: dict, conditions: list[str], state: dict, log) -> None:
    results = state["results"]
    write_jsonl(results, out / "results.jsonl")
    rep = summarize(results, conditions)
    meta = {**meta, "status": state["status"], "spent_usd_estimate": state["budget"].spent,
            "n_forwards_ok": len(results), "failures": state["failures"], "token_check": state["token_check"]}
    (out / "report.json").write_text(json.dumps({"meta": meta, **rep}, indent=1), encoding="utf-8")
    md = report_md(rep, meta)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    log.info("%s: %d forwards ok, %d failed, about $%.2f spent (estimate; check the Console Usage page) -> %s",
             state["status"], len(results), len(state["failures"]), state["budget"].spent, out / "report.md")


if __name__ == "__main__":
    sys.exit(main())
