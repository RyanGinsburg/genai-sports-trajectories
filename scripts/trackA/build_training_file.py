"""Build Track A training files (IDSSE only) as JSONL text + token ids with the loss masked to the completion.

    .venv/bin/python scripts/trackA/build_training_file.py                       # mixed, delta @ 0.5 m (defaults)
    .venv/bin/python scripts/trackA/build_training_file.py --format nolabel      # mixed, nolabel @ 0.5 m
    .venv/bin/python scripts/trackA/build_training_file.py --mode caption        # caption only
    .venv/bin/python scripts/trackA/build_training_file.py --mode continue --continue-in-s 8

Clips: gen_20s_2p5hz windows of the idsse_only view of configs/split.json (train with
train_stride_s = 10 s, val/test with stride_s = 20 s, no overlap); the counts are asserted
(--expect, default 770,88,115). Every record passes the IDSSE allowlist before it is written.

Output (git-ignored): data/processed/river/<format>_r<rounding>/<mode>_<split>.jsonl and
manifest_<mode>.json. Each JSONL line:
  id, game_id, dataset, split, mode, format, rounding, clip_id, caption, labels,
  prompt, completion, eos, input_ids, weights, n_prompt, n_completion, n_total
input_ids = tokens(prompt) + tokens(completion) + [eos_id]; weights[i] = 1.0 where token i
belongs to the completion (incl. EOS), 0.0 on the prompt. Turning these into River's datum
fields happens in scripts/trackA/river_train.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA import pricing, tokenizer as tok  # noqa: E402
from src.trackA.allowlist import NotAllowedError, assert_record_allowed  # noqa: E402
from src.trackA.captions import caption, labels_for, load_thresholds  # noqa: E402
from src.trackA.clips import PRESET, VIEW, clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import MatchContext, describe_clip  # noqa: E402
from src.trackA.examples import FORMATS, MODES, render_caption, render_continue  # noqa: E402
from src.trackA.serialize import ROUNDINGS, parse  # noqa: E402

SPLITS = ("train", "val", "test")
OUT_ROOT = REPO_ROOT / "data" / "processed" / "river"


def out_dir(fmt: str, rounding: float) -> Path:
    return OUT_ROOT / f"{fmt}_r{str(rounding).replace('.', 'p')}"


def tokenize_example(prompt: str, completion: str) -> dict:
    p = tok.encode(prompt)
    c = tok.encode(completion)
    ids = p + c + [tok.eos_id()]
    return {"input_ids": ids, "weights": [0.0] * len(p) + [1.0] * (len(c) + 1),
            "n_prompt": len(p), "n_completion": len(c) + 1, "n_total": len(ids),
            "boundary_ok": tok.encode(prompt + completion) == p + c}


def build_records(split: str, mode: str, fmt: str, rounding: float, in_s: float, share: float, seed: int,
                  thresholds: dict) -> list[dict]:
    recs = []
    for g in split_games(split):
        m = load_normalized(g)
        ctx = MatchContext(m)
        for c in clips_from_match(m, split):
            mm = mode
            if mode == "mixed":
                mm = "caption" if random.Random(f"{seed}|mix|{c.clip_id}").random() < share else "continue"
            cap, labs = None, None
            if mm == "caption":
                d = describe_clip(c, ctx)
                labs = labels_for(d, thresholds)
                cap = caption(d, labs, seed, c.clip_id)
                prompt, completion = render_caption(c, cap, fmt, rounding)
            else:
                in_frames = int(round(in_s * c.rate_hz))
                if not 0 < in_frames < c.n_frames or abs(in_frames - in_s * c.rate_hz) > 1e-9:
                    raise ValueError(f"--continue-in-s {in_s} is not a whole number of frames inside the clip")
                prompt, completion = render_continue(c, fmt, rounding, in_frames)
            rec = {"id": f"{c.clip_id}|{mm}", "game_id": c.game_id, "dataset": c.dataset, "split": split,
                   "mode": mm, "format": fmt, "rounding": rounding, "clip_id": c.clip_id,
                   "caption": cap, "labels": labs, "prompt": prompt, "completion": completion,
                   "eos": tok.eos_token()}
            rec.update(tokenize_example(prompt, completion))
            recs.append(rec)
    return recs


def write_jsonl(recs: list[dict], path: Path) -> str:
    """Allowlist-checked writer. Returns the sha256 of the file."""
    for r in recs:
        assert_record_allowed(r)
        if r["dataset"] != "idsse":
            raise NotAllowedError(f"{r['id']}: dataset {r['dataset']!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            line = json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="mixed")
    ap.add_argument("--format", choices=FORMATS, default="delta")
    ap.add_argument("--rounding", type=float, choices=ROUNDINGS, default=0.5)
    ap.add_argument("--continue-in-s", type=float, default=8.0, help="real seconds in the prompt (rest is the completion)")
    ap.add_argument("--mixed-caption-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect", default="770,88,115", help="expected clip counts train,val,test ('' to skip)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    th = load_thresholds()
    expect = dict(zip(SPLITS, map(int, a.expect.split(",")))) if a.expect else {}
    od = out_dir(a.format, a.rounding)
    manifest = {"preset": PRESET, "view": VIEW, "mode": a.mode, "format": a.format, "rounding": a.rounding,
                "continue_in_s": a.continue_in_s, "mixed_caption_share": a.mixed_caption_share, "seed": a.seed,
                "tokenizer": {"model": tok.BASE_MODEL, "revision": tok.REVISION, "files_sha256": tok.file_hashes(),
                              "eos": tok.eos_token(), "eos_id": tok.eos_id()},
                "caption_thresholds_sha256": hashlib.sha256(
                    (REPO_ROOT / "configs" / "caption_thresholds.json").read_bytes()).hexdigest(),
                "git_head": git_head(), "price_source": pricing.SOURCE, "price_read_on": pricing.READ_ON,
                "splits": {}}
    first = None
    for sp in SPLITS:
        recs = build_records(sp, a.mode, a.format, a.rounding, a.continue_in_s, a.mixed_caption_share, a.seed, th)
        if sp in expect and len(recs) != expect[sp]:
            raise SystemExit(f"{sp}: {len(recs)} clips, expected {expect[sp]}")
        bad = [r["id"] for r in recs if not r["boundary_ok"]]
        # every completion must parse back with full validity
        nf = [r for r in recs if parse(r["completion"], a.rounding, a.format).report["validity_rate"] != 1.0]
        if nf:
            raise SystemExit(f"{sp}: {len(nf)} completions do not parse cleanly, e.g. {nf[0]['id']}")
        path = od / f"{a.mode}_{sp}.jsonl"
        sha = write_jsonl(recs, path)
        n = np.array([r["n_total"] for r in recs])
        nc = np.array([r["n_completion"] for r in recs])
        modes = {m: sum(r["mode"] == m for r in recs) for m in ("caption", "continue")}
        manifest["splits"][sp] = {"file": str(path.relative_to(REPO_ROOT)), "sha256": sha, "n_examples": len(recs),
                                  "modes": modes, "tokens_total": int(n.sum()), "tokens_completion": int(nc.sum()),
                                  "tokens_per_example_mean": float(n.mean()), "tokens_per_example_max": int(n.max()),
                                  "boundary_mismatches": len(bad)}
        first = first or recs[0]
    tr = manifest["splits"]["train"]["tokens_total"]
    manifest["cost_usd"] = {"per_epoch": pricing.train_cost(tr), "epochs_3": 3 * pricing.train_cost(tr),
                            "basis": "all train tokens (prompt + completion) x training price; conservative"}
    (od / f"manifest_{a.mode}.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    print(f"== {a.mode} | {a.format} @ {a.rounding:g} m -> {od.relative_to(REPO_ROOT)}")
    print("| split | examples | caption/continue | tokens total | completion tokens | mean/example | max | boundary mismatches |")
    print("|---|---|---|---|---|---|---|---|")
    for sp in SPLITS:
        s = manifest["splits"][sp]
        print(f"| {sp} | {s['n_examples']} | {s['modes']['caption']}/{s['modes']['continue']} | {s['tokens_total']:,} | "
              f"{s['tokens_completion']:,} | {s['tokens_per_example_mean']:,.0f} | {s['tokens_per_example_max']:,} | "
              f"{s['boundary_mismatches']} |")
    c = manifest["cost_usd"]
    print(f"cost (train, {pricing.PRICES[tok.BASE_MODEL]['train']} USD/1M, all tokens billed): "
          f"${c['per_epoch']:.2f} per epoch, ${c['epochs_3']:.2f} for 3 epochs")
    if not a.quiet:
        pl = first["prompt"].splitlines()
        cl = first["completion"].splitlines()
        short = lambda s: s if len(s) <= 150 else s[:150] + " ..."  # noqa: E731
        print(f"\nexample {first['id']} ({first['n_prompt']} prompt + {first['n_completion']} completion tokens)")
        print("--- prompt (first 8 lines, truncated) ---")
        print("\n".join(short(x) for x in pl[:8]) + (f"\n... ({len(pl)} lines)" if len(pl) > 8 else ""))
        print("--- completion (first 3 lines, truncated) ---")
        print("\n".join(short(x) for x in cl[:3]) + f"\n... ({len(cl)} lines) + {first['eos']}")


if __name__ == "__main__":
    main()
