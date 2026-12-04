# Track A: text-to-trajectory with a hosted LLM (River AI), IDSSE only

Branch `track-a/river` (worktree `../wt-track-a`). Phase 2, authorized 2026-11-29.
Base model `Qwen/Qwen3.5-9B` on River. Agents only **prepare** files and dry-run scripts.
Every call to River is made by the user, with `--run --max-usd`.

## Rules specific to this track

- **IDSSE only.** `src/trackA/allowlist.py` (`ALLOWED = {"idsse"}`, intersected with
  `configs/split.json` `upload_allowed_datasets`) runs in the clip builder, the training-file
  writer and the River scripts. Tests: `tests/test_trackA_allowlist.py`.
- **Secrets:** the River key is only ever in the environment variable `RIVER_API_KEY`. It is
  never written to a file, log or commit. `.env` is git-ignored.
- **Outputs** (all git-ignored): `data/processed/` (viewer JSON, token counts, training
  files), `data/figures/trackA/`, `data/cache/tokenizers/`, `reports/`.
- **Tests in this worktree:** the 44 tests that don't need `data/raw/`, plus `tests/test_trackA_*.py`.
  The 15 raw-archive tests (Metrica/WCSF y-axis and WCSF conversion) run only from the main
  checkout. **Before merging, run them there and confirm 59 pass** (user decision 2026-11-29;
  no `data/raw` symlink in this worktree).

## Setup (worktree)

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-trackA.txt
git config core.hooksPath .githooks
```

## Task list

Gate 1: viewer and text format
- [x] 0. Prereqs: main has the common base; 59/59 tests pass on main; worktree created; 44 + Track A tests pass in the worktree
- [x] 1. Viewer `viewer/index.html` + `scripts/export_viewer_json.py` (real windows)
- [x] 1b. Orientation PNGs `scripts/trackA/render_orientation_pngs.py` → `data/figures/trackA/` (for the user to check)
- [x] 2. Text format `docs/CLIP_TEXT_FORMAT.md`, `src/trackA/serialize.py` + tests
- [x] 3. Token counts with the Qwen3.5-9B tokenizer (`scripts/trackA/token_counts.py`), 1 m / 0.5 m + 3 compact variants
- [x] 4. Re-check every number in the Gate 1 summary against script output
- **STOP: Gate 1**

Gate 2: captions and training file
- [x] 4b. Gate 1 follow-ups: labeled format dropped from training; delta parse clamps to pitch + 5 m, resyncs at keyframes, reports drift per clip
- [x] 5. Descriptors (IDSSE, via common), percentile thresholds fitted on train → `configs/caption_thresholds.json`
- [x] 6. Captions: ≥ 5 phrasings per label + measured-facts sentence, seeded; label counts per split; "back and forth" count
- [x] 7. Spot-check pack: 30 viewer JSONs + `reports/caption_spotcheck.html`
- [x] 8. `scripts/trackA/build_training_file.py` (continue / caption / mixed; `--format delta|nolabel`, 0.5 m), 770 / 88 / 115, token counts, cost per format
- [x] 9. Re-check every number
- **STOP: Gate 2**

Gate 3: River scripts (dry run) and evaluation
- [x] 9b. Gate 2 follow-ups: mixed default; "back and forth" wording; caption/mixed files rebuilt; commit 6749f9c
- [x] 10. `scripts/trackA/river_train.py` (dry run default; `--run --max-usd`)
- [x] 11. `scripts/trackA/river_sample.py` (dry run default; `--fake gt|cv` offline)
- [x] 12. `scripts/trackA/evaluate.py` + fake models (ground truth, constant velocity)
- [x] 13. List the training-format conflicts in the River docs and the source trusted; ask if unresolved
- [x] 14. Re-check every number; give the exact training command
- **STOP: Gate 3**

Caption review
- [x] 15. `scripts/trackA/caption_review.py` → `reports/caption_review.html` (30 spot-check clips, seed 0, current wording); commit d4d96da
- [x] 16. Review by the user, all 30 clips: 0 wrong, 1 unsure (results under "Captions"); no threshold or training-file change

## Decisions

| Date | Decision |
|---|---|
| 2026-11-29 | Worktree without `data/raw`; the 15 raw-archive tests run from main before any merge |
| 2026-11-29 | Gate 1: drop the labeled format from training; delta parse clamps, resyncs, reports drift |
| 2026-11-29 | Gate 3: SFT-guide datum fields (`input_ids`, `target_tokens`, `weights`); `--last-position-weight 1.0` (the guide's code) |
| 2026-11-29 | Gate 2: clamp margin stays at 5 m; default mode mixed for delta@0.5 and nolabel@0.5; "back and forth" wording for end_to_end + frequent turnovers; steering compares generated clips with real-clip reference ranges under the same possession proxy |
| 2026-12-03 | Caption review passed (0 wrong, 1 unsure of 51 label rows): thresholds and training files stay as they are |

## Captions (Gate 2)

- Descriptors: `src/trackA/descriptors.py` (definitions in its docstring). They are computed on
  the 2.5 Hz samples, so generated clips can be measured the same way. Possession comes from
  `ball.possession_team_id` for real clips, and from a nearest-player proxy for generated clips.
- Labels and phrasings: `src/trackA/captions.py`. Thresholds are fitted on **train only** by
  `scripts/trackA/fit_caption_thresholds.py` and stored in `configs/caption_thresholds.json`.
  Ties at discrete percentiles are kept: for example `turnovers_few` = 0 changes, which is 31% of
  train clips, not 20%.
- A clip that is both `end_to_end` and `turnovers_frequent` gets one "back and forth" phrase
  instead of two separate ones (79 of 770 train clips). The audit's strict rule (≥ 3 possession
  changes and ≥ 3 midfield crossings: 35 of 770 train clips) is counted for reference only.
- Captions say "the home team" / "the away team" and never left/right, so they survive mirroring.
  Text is deterministic given `(seed, clip_id)`.
- Spot-check: `scripts/trackA/caption_spotcheck.py` → `data/processed/viewer/spotcheck/` +
  `reports/caption_spotcheck.html` (old pack, superseded by the caption review below).

### Caption review (recorded 2026-12-03)

Reviewed by the user in `reports/caption_review.html` (`scripts/trackA/caption_review.py`,
seed 0): **all 30 clips**, the same clips as the spot-check pack, with the current caption
wording. Each label was marked right / wrong / unsure.

| Label | Right | Wrong | Unsure |
|---|---|---|---|
| compact | 7 | 0 | 0 |
| end_to_end | 6 | 0 | 1 |
| no_label | 4 | 0 | 0 |
| shot | 2 | 0 | 0 |
| sustained_pressure | 5 | 0 | 0 |
| tempo_high | 10 | 0 | 0 |
| tempo_slow | 3 | 0 | 0 |
| turnovers_few | 9 | 0 | 0 |
| turnovers_frequent | 4 | 0 | 0 |
| **Total (51 label rows)** | **50** | **0** | **1** |

- Unsure: clip 5, `end_to_end`.
- A possession-count mismatch the user noticed earlier was in the old spot-check pack. It does
  not appear on the new page.
- Outcome: no thresholds changed and no training files rebuilt.

## Training files (Gate 2)

`scripts/trackA/build_training_file.py --mode continue|caption|mixed --format delta|nolabel
--rounding 0.5`. **Defaults: mixed, delta, 0.5 m.** The comparison run uses `--format nolabel`, also
mixed at 0.5 m, so that only the representation differs (Gate 2 decision). Output: `data/processed/river/<format>_r0p5/<mode>_<split>.jsonl` and
`manifest_<mode>.json` (sha256, token counts, cost, tokenizer hashes, git HEAD).

- Prompt and completion are raw text with no chat template (`src/trackA/examples.py`, shared
  with sampling). The completion ends with the EOS token `<|im_end|>`.
- `weights` is 1.0 on completion tokens (incl. EOS) and 0.0 on the prompt.
- Cost basis: all train tokens × the training price. This is conservative, because the docs
  don't say whether masked tokens are billed.

## River scripts (Gate 3)

Both scripts are **dry runs by default**: they validate, print the planned calls and the cost,
and make no network call. A real call needs `--run`, `--max-usd N` and `RIVER_API_KEY` in the
environment.

- `river_client` is imported only under `--run`.
- The first real call is `client.get_capabilities()`, which stops if the base model isn't
  enabled for the key.
- The spend cap is enforced client-side: River documents no spend-cap API.
  - Training: each step is priced before it runs, and the run stops (saving a checkpoint)
    before it would cross the cap.
  - Sampling: each call is priced at its worst case (`max_tokens`) before it is sent.
- Logs go through `RedactFilter` (the key and anything shaped like `rv_...`).
- Outputs: `data/processed/river/runs/<name>/` (config, steps.jsonl, train.log,
  checkpoints.json) and `data/processed/river/samples/<name>/` (prompts.jsonl, samples.jsonl).

**Before installing:** check the package name against the quickstart on docs.river.ai
(read 2026-11-29: `pip install river-client`, imported as `river_client`) **and** on PyPI
(the project page should link back to river.ai / docs.river.ai). A wrong or look-alike name
could install someone else's code into the venv that holds the API key.

**SDK version actually used: `river-client` 0.24.0** (installed 2026-12-03; the docs reference was
generated from 0.17.1). In 0.24.0 `PendingSamplingBatch.as_completed()` is an **async**
generator, so the 0.17.1-style `for comp in pending.as_completed()` raises `TypeError:
'async_generator' object is not iterable`. `river_io.drain_completions` handles both. A
request River has accepted keeps running (and is billed) even if waiting for it fails locally, so
`river_sample.py` logs the request ids of each call right after submitting. Training
(`forward_backward`, `optim_step`, `forward`, `save_weights`) worked unchanged on 0.24.0.

**Sampling is resumable** (added 2026-12-03): calls of at most `--chunk-samples` samples
(default 16), `samples.jsonl` saved after each call, and re-running the same command skips the
prompts already done. Each call has a fixed `idempotency_key` (from the run name, checkpoint,
seed, settings and prompt ids), so a re-run after an interruption should re-attach to requests
River already accepted instead of paying again. That is what the SDK describes; not yet
confirmed on River. `--call-timeout` (default 900 s) turns a call that never returns into error
rows, which a re-run retries; `--retry-tag` forces new keys; `--fresh` ignores old samples.

**Inference capacity (seen 2026-12-03):** the smoke run sampled 7 min after training and
worked. The full delta run's sampling, started 17 min after training, stayed `pending`: the
Console showed "Worker: None" for the run and Live capacity "Inference · Waiting for worker
capacity". Nothing was generated or billed for those requests. Before sampling, check Live
capacity → Inference in the Console.

```bash
# once, in the worktree
.venv/bin/pip install river-client           # docs reference generated from river-client 0.17.1
export RIVER_API_KEY=...                     # in the shell only, never in a file

# training (default: mixed, delta @ 0.5 m, rank 32, lr 2e-4, batch 8, 3 epochs = 291 steps)
.venv/bin/python scripts/trackA/river_train.py                                  # dry run
.venv/bin/python scripts/trackA/river_train.py --run --max-usd 25               # est. $19.65
.venv/bin/python scripts/trackA/river_train.py --format nolabel --run --max-usd 35   # est. $31.32

# sampling + evaluation (checkpoint path printed at the end of training, mode="inference")
.venv/bin/python scripts/trackA/river_sample.py --checkpoint river://... --run --max-usd 5   # worst case $2.60
.venv/bin/python scripts/trackA/evaluate.py --samples data/processed/river/samples/<name>/samples.jsonl
```

### First real run: a $2 smoke test

Run this before the full training, to check that the key, model access, the datum format,
checkpoints and sampling all work end to end. The dry-run estimates are about $1.38 for
training and $0.12 for sampling.

```bash
cd /Users/ryanginsburg/wt-track-a
export RIVER_API_KEY=...
# 1. training smoke: 20 steps (160 examples), 2 small val passes, final checkpoints only
.venv/bin/python scripts/trackA/river_train.py --max-steps 20 --eval-every 10 --eval-examples 8 \
    --save-every 0 --run-name smoke --run --max-usd 2
#    -> data/processed/river/runs/smoke/: steps.jsonl (loss should go down), checkpoints.json
# 2. sampling smoke on a handful of clips: 5 continuations + 1 caption prompt per steering side
.venv/bin/python scripts/trackA/river_sample.py --checkpoint <final-inf path from checkpoints.json> \
    --n-continue 5 --steer-per-side 1 --k-steer 1 --name smoke --run --max-usd 1
# 3. check parsing and view the clips
.venv/bin/python scripts/trackA/evaluate.py --samples data/processed/river/samples/smoke/samples.jsonl
#    open viewer/index.html and load data/processed/river/eval/smoke/viewer/*.json
```

What to look at:
- the validity rate (after 20 steps it may well be low; the format, not the quality, is being tested)
- `stop_reason` in `samples.jsonl` (does sampling stop at `<|im_end|>`?)
- that the checkpoint path is a `river://` path
- the spend in the River Console against the script's estimate

The full run without `--max-steps` is refused under `--max-usd 2` (estimate $19.65).

### Best-of-k (optional)

```bash
.venv/bin/python scripts/trackA/river_sample.py --checkpoint river://... --best-of-k 5 --n-continue 20 \
    --steer-per-side 0 --name bok5 --run --max-usd 2          # worst case $0.91
.venv/bin/python scripts/trackA/evaluate.py --samples data/processed/river/samples/bok5/samples.jsonl
```

`--best-of-k K` (K = 3 to 5) draws K continuations for each of `--n-continue` test clips
(default 20). `evaluate.py` detects prompts with several samples and reports, on the same
prompts, the single-sample ADE/FDE (sample 0), minADE/minFDE over the K samples (each minimum
taken separately per prompt) and constant velocity.

Offline check of the evaluation: `river_sample.py --fake gt` / `--fake cv`, then `evaluate.py`
(tests: `tests/test_trackA_evaluate.py`).

### Where the River docs conflict on the training datum (read 2026-11-29)

| # | Source A | Source B | Trusted | Status |
|---|---|---|---|---|
| 1 | Python reference, `Model.forward_backward`: `data` = "List of training samples, each with "input_ids" and "labels"" | SFT guide `make_datum`: `{"input_ids", "target_tokens", "weights"}`; SFT concepts: "River's core training data uses `input_ids`, optional `target_tokens`, and per-position `weights`" | SFT guide (runnable code, and the concepts page agrees). The reference says nothing about the `labels` format (shift, ignored positions), so `--datum-format labels` raises instead of guessing | Settled from the docs |
| 2 | SFT guide code: `target_tokens = ids[1:] + [EOS]`, `weights = [0.0] * (len(prompt_ids) - 1) + [1.0] * (len(completion_ids) + 1)`, so the **last** position (target = an appended EOS after the EOS) has weight 1 | SFT concepts table: last position has target "—" and loss weight 0 | SFT guide code (`--last-position-weight 1.0`, exact reproduction of the documented example); `0.0` reproduces the concepts table | Decided by the user 2026-11-29: keep 1.0 |

Not documented, worked around:
- Whether sampling stops at EOS by itself. `river_sample.py` passes `stop=["<|im_end|>"]`
  (the documented "Stop sequences" argument), caps `max_tokens` at 1.25 × the longest true
  completion, and `evaluate.py` cuts text at EOS.
- Whether loss-masked prompt tokens and `model.forward` (validation loss) are billed. The
  estimates assume every token is billed at the training price.

## River facts used (from docs.river.ai, read 2026-11-29)

- SDK `river-client` (`import river_client as river`). Training is a client-side loop
  (`session.create_model`, `model.forward_backward`, `model.optim_step`, `model.save_weights`).
  There is no file upload and no job API.
- Pricing (`console.river.ai/api/public/pricing`, linked from the docs; USD per 1M tokens),
  `Qwen/Qwen3.5-9B`: training 1.46; sampling input 0.66, cached 0.132, output 1.99.
- Tokenizer: the River docs load `AutoTokenizer.from_pretrained(BASE)`. Track A uses the HF
  repo `Qwen/Qwen3.5-9B`'s `tokenizer.json` (revision `c202236`) with `tokenizers` only.
  `model_max_length` 262,144; EOS `<|im_end|>`.
