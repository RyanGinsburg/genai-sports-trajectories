"""LoRA fine-tuning on River (Qwen/Qwen3.5-9B) from a Track A training file. DRY RUN BY DEFAULT.

    # dry run (no network, no key needed): validate files, show planned calls and cost
    .venv/bin/python scripts/trackA/river_train.py
    .venv/bin/python scripts/trackA/river_train.py --format nolabel

    # real run (the user only): needs RIVER_API_KEY in the environment, --run and --max-usd
    .venv/bin/python scripts/trackA/river_train.py --run --max-usd 25

Data: data/processed/river/<format>_r0p5/<mode>_{train,val}.jsonl + manifest_<mode>.json from
scripts/trackA/build_training_file.py (default: mixed, delta @ 0.5 m). Every record must pass
the IDSSE allowlist; the file sha256 must match the manifest.

Training loop, as in docs.river.ai/guides/sft/ (client-side; River has no upload/job API):
  session.create_model(base_model, lora=LoraConfig(rank)) -> for each step:
  model.forward_backward(batch, loss_fn="cross_entropy"); model.optim_step(lr, grad_clip_norm=...)
  every --eval-every steps: model.forward(val subset) for a validation loss (no gradients)
  every --save-every steps: model.save_weights(name, mode="training"); at the end also mode="inference"
Spend cap: every request's tokens are priced (src/trackA/pricing.py) and the run stops,
saving a checkpoint, before a step would push the spend over --max-usd.
The key is read from RIVER_API_KEY only and never printed or logged (RedactFilter).
"""

from __future__ import annotations

import argparse
import hashlib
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
from src.trackA.river_io import DATUM_FORMATS, Budget, api_key, import_river, make_logger, to_datum  # noqa: E402

RIVER_ROOT = REPO_ROOT / "data" / "processed" / "river"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(recs: list[dict], split: str, manifest: dict, path: Path, check_decode: bool = True) -> dict:
    """Raise on any problem; return stats."""
    m = manifest["splits"][split]
    if sha256(path) != m["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from the manifest (rebuild with build_training_file.py)")
    if len(recs) != m["n_examples"]:
        raise SystemExit(f"{path}: {len(recs)} records, manifest says {m['n_examples']}")
    eos = tok.eos_id()
    if manifest["tokenizer"]["eos_id"] != eos or manifest["tokenizer"]["revision"] != tok.REVISION:
        raise SystemExit("tokenizer in the manifest differs from src/trackA/tokenizer.py")
    for r in recs:
        assert_record_allowed(r)
        if r["dataset"] != "idsse" or r["split"] != split:
            raise SystemExit(f"{r['id']}: dataset {r['dataset']} / split {r['split']}")
        ids, w = r["input_ids"], r["weights"]
        n_p = r["n_prompt"]
        if len(ids) != len(w) or len(ids) != r["n_total"] or ids[-1] != eos:
            raise SystemExit(f"{r['id']}: bad lengths or missing EOS")
        if any(x != 0.0 for x in w[:n_p]) or any(x != 1.0 for x in w[n_p:]):
            raise SystemExit(f"{r['id']}: weights are not 0 on the prompt and 1 on the completion")
        if check_decode and tok.decode(ids) != r["prompt"] + r["completion"] + r["eos"]:
            raise SystemExit(f"{r['id']}: input_ids do not decode to prompt + completion + EOS")
    n = [r["n_total"] for r in recs]
    return {"n": len(recs), "tokens": sum(n), "max_len": max(n), "mean_len": sum(n) / len(n)}


def batches(n: int, batch: int, epochs: int, seed: int, start_epoch: int = 0) -> list[tuple[int, list[int]]]:
    """(epoch, indices) per step; each epoch is a seeded shuffle; the last batch may be smaller.
    start_epoch: index of the first epoch (a resumed run continues the shuffle sequence)."""
    out = []
    for e in range(start_epoch, start_epoch + epochs):
        idx = list(range(n))
        random.Random(f"{seed}|epoch{e}").shuffle(idx)
        out += [(e, idx[i:i + batch]) for i in range(0, n, batch)]
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", choices=("delta", "nolabel"), default="delta")
    ap.add_argument("--rounding", default="0p5")
    ap.add_argument("--mode", choices=("mixed", "caption", "continue"), default="mixed")
    ap.add_argument("--data-dir", type=Path, default=None, help="default data/processed/river/<format>_r<rounding>")
    ap.add_argument("--base-model", default=tok.BASE_MODEL)
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank (docs: default range 1-32)")
    ap.add_argument("--lr", type=float, default=2e-4, help="Adam learning rate (SFT guide example: 2e-4)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8, help="examples per forward_backward call")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--start-epoch", type=int, default=0,
                    help="0-based index of the first epoch, for resumed runs: epoch e uses the shuffle seeded "
                         "'<seed>|epoch<e>', so --resume ... --start-epoch 2 --epochs 1 trains what would have "
                         "been the third epoch of one continuous run")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = all; smoke runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50, help="steps between validation-loss passes (0 = off)")
    ap.add_argument("--eval-examples", type=int, default=32, help="val examples per validation pass")
    ap.add_argument("--save-every", type=int, default=100, help="steps between resumable checkpoints (0 = off)")
    ap.add_argument("--no-epoch-checkpoints", action="store_true",
                    help="don't save '<name>-epochN' (training) + '<name>-epochN-inf' (inference) at the end of "
                         "every epoch but the last (the last one is '-final' / '-final-inf')")
    ap.add_argument("--datum-format", choices=DATUM_FORMATS, default="sft_guide")
    ap.add_argument("--last-position-weight", type=float, choices=(0.0, 1.0), default=1.0,
                    help="weight of the final position (SFT guide code: 1.0; SFT-concepts table: 0)")
    ap.add_argument("--project", default="trackA")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", default=None, help="river:// checkpoint path to resume from (create_model checkpoint=)")
    ap.add_argument("--no-decode-check", action="store_true")
    ap.add_argument("--run", action="store_true", help="actually call River (needs --max-usd and RIVER_API_KEY)")
    ap.add_argument("--max-usd", type=float, default=None, help="hard spend cap for this run (required with --run)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.run and a.max_usd is None:
        raise SystemExit("--run needs --max-usd (a hard spend cap in USD)")
    dd = (REPO_ROOT / a.data_dir).resolve() if a.data_dir else RIVER_ROOT / f"{a.format}_r{a.rounding}"
    man_path = dd / f"manifest_{a.mode}.json"
    if not man_path.exists():
        raise SystemExit(f"{man_path} missing: run scripts/trackA/build_training_file.py --mode {a.mode} --format {a.format}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if manifest["format"] != a.format or manifest["mode"] != a.mode:
        raise SystemExit(f"{man_path}: format/mode {manifest['format']}/{manifest['mode']} do not match the flags")
    tr_path, va_path = dd / f"{a.mode}_train.jsonl", dd / f"{a.mode}_val.jsonl"
    train, val = load_jsonl(tr_path), load_jsonl(va_path)
    st_tr = validate(train, "train", manifest, tr_path, not a.no_decode_check)
    st_va = validate(val, "val", manifest, va_path, not a.no_decode_check)
    d0 = to_datum(train[0], a.datum_format, a.last_position_weight)          # format check before any call
    assert len(d0["input_ids"]) == len(d0["target_tokens"]) == len(d0["weights"])

    if a.start_epoch and not a.resume:
        raise SystemExit("--start-epoch needs --resume (it continues an earlier run)")
    plan = batches(len(train), a.batch, a.epochs, a.seed, a.start_epoch)
    if a.max_steps:
        plan = plan[: a.max_steps]
    n_steps = len(plan)
    # 1-based step numbers that end an epoch other than the last one -> epoch number (1-based)
    epoch_ends = {} if a.no_epoch_checkpoints else {
        s: plan[s - 1][0] + 1 for s in range(1, n_steps) if plan[s][0] != plan[s - 1][0]}
    n_evals = sum(1 for s in range(1, n_steps + 1) if s % a.eval_every == 0 or s == n_steps) if a.eval_every else 0
    plan_tokens = sum(train[i]["n_total"] for _, idx in plan for i in idx)
    eval_idx = random.Random(f"{a.seed}|eval").sample(range(len(val)), min(a.eval_examples, len(val)))
    eval_tokens = sum(val[i]["n_total"] for i in eval_idx)
    price = pricing.PRICES[a.base_model]["train"]
    cost_train = pricing.train_cost(plan_tokens, a.base_model)
    cost_eval = pricing.train_cost(eval_tokens * n_evals, a.base_model)
    est = cost_train + cost_eval
    name = a.run_name or f"{a.format}_{a.mode}_r{a.rank}_lr{a.lr:g}_e{a.epochs}_{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"{'RUN' if a.run else 'DRY RUN (no network calls; add --run --max-usd N to train)'}")
    print(f"data      {dd.relative_to(REPO_ROOT)}  mode {a.mode}  format {a.format}  "
          f"(manifest sha256 OK, allowlist OK, masks OK{'' if a.no_decode_check else ', decode OK'})")
    print(f"train     {st_tr['n']} examples, {st_tr['tokens']:,} tokens, mean {st_tr['mean_len']:,.0f}, max {st_tr['max_len']:,}")
    print(f"val       {st_va['n']} examples, {st_va['tokens']:,} tokens; {len(eval_idx)} per eval pass ({eval_tokens:,} tokens)")
    print(f"model     {a.base_model}, LoRA rank {a.rank}, lr {a.lr:g}, grad clip {a.grad_clip}, batch {a.batch}, "
          f"{a.epochs} epochs = {n_steps} steps{' (--max-steps)' if a.max_steps else ''}"
          f"{f' (epoch index {a.start_epoch} to {a.start_epoch + a.epochs - 1})' if a.start_epoch else ''}; datum {a.datum_format} (last-position weight {a.last_position_weight:g})")
    print(f"cost      train {plan_tokens:,} tokens ({n_steps} steps) x ${price}/1M = ${cost_train:.2f}; "
          f"eval {n_evals} x {eval_tokens:,} = ${cost_eval:.2f} (assumes forward is billed like training); "
          f"total ${est:.2f}. Source {pricing.SOURCE} ({pricing.READ_ON}); storage $0.10/GB/month not included")
    print("planned calls:")
    print(f"  client = river.Client(api_key=os.environ['{'RIVER_API_KEY'}'])")
    print(f"  client.get_capabilities()  -> stop unless {a.base_model!r} is enabled for the key")
    print(f"  session = client.session(project={a.project!r})")
    print(f"  model = session.create_model(base_model={a.base_model!r}, lora=river.LoraConfig(rank={a.rank})"
          + (f", checkpoint={a.resume!r})" if a.resume else ")"))
    print(f"  {n_steps} x [model.forward_backward(<{a.batch} datums>, loss_fn='cross_entropy'); "
          f"model.optim_step(lr={a.lr:g}, grad_clip_norm={a.grad_clip})]")
    if a.eval_every:
        print(f"  {n_evals} x model.forward(<{len(eval_idx)} val datums>, loss_fn='cross_entropy')")
    if a.save_every:
        print(f"  {n_steps // a.save_every} x model.save_weights('{name}-stepN', mode='training')")
    for s_end, e in sorted(epoch_ends.items()):
        print(f"  after step {s_end} (end of epoch {e}): model.save_weights('{name}-epoch{e}', mode='training'); "
              f"model.save_weights('{name}-epoch{e}-inf', mode='inference')")
    print(f"  model.save_weights('{name}-final', mode='training'); model.save_weights('{name}-final-inf', mode='inference')")
    if not a.run:
        return 0

    # ------------------------------------------------------------------ real run (user only)
    if est > a.max_usd:
        raise SystemExit(f"estimated ${est:.2f} exceeds --max-usd {a.max_usd:.2f}; lower --epochs or raise the cap")
    key = api_key()
    river = import_river()
    out = RIVER_ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    log = make_logger("river_train", out / "train.log")
    budget = Budget(a.max_usd)
    (out / "config.json").write_text(json.dumps({**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                                                 "manifest": str(man_path.relative_to(REPO_ROOT)),
                                                 "train_sha256": manifest["splits"]["train"]["sha256"],
                                                 "estimate_usd": est}, indent=1), encoding="utf-8")
    steps_log = (out / "steps.jsonl").open("a", encoding="utf-8")
    eval_batch = [to_datum(val[i], a.datum_format, a.last_position_weight) for i in eval_idx]
    eval_cost = pricing.train_cost(eval_tokens, a.base_model)
    ckpts = []
    from contextlib import closing  # noqa: PLC0415
    with closing(river.Client(api_key=key)) as client:
        models = client.get_capabilities()          # model names this key may use (docs: per account)
        if a.base_model not in models:
            raise SystemExit(f"{a.base_model} is not enabled for this API key; available: {sorted(models)}")
        with client.session(project=a.project) as session:
            kw = {"checkpoint": a.resume} if a.resume else {}
            model = session.create_model(base_model=a.base_model, lora=river.LoraConfig(rank=a.rank), **kw)
            log.info("model created: %s", getattr(model, "model_id", "?"))

            def save(tag: str, mode: str = "training"):
                c = model.save_weights(f"{name}-{tag}", mode=mode)
                ckpts.append({"tag": tag, "mode": mode, "path": c.path, "step": getattr(c, "step", None)})
                log.info("saved %s checkpoint %s: %s", mode, tag, c.path)
                (out / "checkpoints.json").write_text(json.dumps(ckpts, indent=1), encoding="utf-8")

            stopped = None
            for s, (epoch, idx) in enumerate(plan, 1):
                batch = [to_datum(train[i], a.datum_format, a.last_position_weight) for i in idx]
                cost = pricing.train_cost(sum(train[i]["n_total"] for i in idx), a.base_model)
                if not budget.can_spend(cost):
                    stopped = f"spend cap: ${budget.spent:.2f} spent, next step ${cost:.3f}, cap ${a.max_usd:.2f}"
                    break
                fb = model.forward_backward(batch, loss_fn="cross_entropy")
                model.optim_step(lr=a.lr, grad_clip_norm=a.grad_clip)
                budget.add(cost)
                rec = {"step": s, "epoch": epoch, "loss": float(fb.metrics["loss"]), "examples": len(idx),
                       "spent_usd": round(budget.spent, 4)}
                if a.eval_every and (s % a.eval_every == 0 or s == n_steps) and budget.can_spend(eval_cost):
                    ev = model.forward(eval_batch, loss_fn="cross_entropy")
                    budget.add(eval_cost)
                    rec["val_loss"] = float(ev.metrics["loss"])
                steps_log.write(json.dumps(rec) + "\n")
                steps_log.flush()
                log.info("step %d/%d epoch %d loss %.4f%s spent $%.2f", s, n_steps, epoch, rec["loss"],
                         f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "", budget.spent)
                if a.save_every and s % a.save_every == 0:
                    save(f"step{s}")
                if s in epoch_ends:
                    save(f"epoch{epoch_ends[s]}", "training")
                    save(f"epoch{epoch_ends[s]}-inf", "inference")
            if stopped:
                log.info("STOPPED: %s", stopped)
            save("final", "training")
            save("final-inf", "inference")
    steps_log.close()
    log.info("done. spent about $%.2f (client-side estimate). Sample with: scripts/trackA/river_sample.py "
             "--checkpoint %s --run --max-usd N", budget.spent, ckpts[-1]["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
