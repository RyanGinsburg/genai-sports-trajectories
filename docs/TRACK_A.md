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

River runs (results under "Runs")
- [x] 17. $2 smoke run: training, sampling, evaluation end to end (2026-12-03)
- [x] 18. Full training, delta @ 0.5 m, mixed (2026-12-03)
- [x] 19. Full sampling of the delta model: blocked by River inference capacity on 2026-12-03, done 2026-12-04
- [x] 20. Evaluate the delta model (2026-12-04)
- [x] 21. Nolabel run (est. $31.32): dropped, not run (user decision 2026-12-04). The ablation is
  missing, so no claim is made that delta beats nolabel.
- [x] 22. Multi-tag retrain (speed + ball halfway crossings tags, 20 s clips), 3 epochs, one run
  (approved 2026-12-04, run 2026-12-06): speed passes, crossings fails, so the retrain fails
  (results under "Runs"). No follow-up run (stop rule).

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

**Inference capacity (seen 2026-12-03):** before sampling, check Live capacity → Inference in
the Console. If it says "Waiting for worker capacity", requests are accepted and then stay
`pending` with "Worker: None" (details under "Runs").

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

## Runs (2026-12-03 and 2026-12-04)

All numbers from `data/processed/river/runs/*/train.log`, `steps.jsonl`,
`data/processed/river/samples/*/sample.log` and `data/processed/river/eval/*/report.md` (git-ignored). The loss is River's reported
cross-entropy, a sum over tokens (its exact normalisation isn't documented), so only its trend
is used. "Spent" is the scripts' client-side estimate.

**Spend.** Console Usage for this key, last 30 days as of 2026-12-03 evening: **$21.17**
(14.4M training tokens, 67.7k completion tokens). Scripts: smoke training $1.38, smoke sampling $0.11 (plus a first sampling
attempt that crashed on the async API, about $0.04), full training $19.65; on 2026-12-04 a
one-prompt capacity test about $0.01 and the full sampling about $2.10. Then on 2026-12-04: swapped-caption test about $0.85, speed
pilot training $9.30 (2 epochs) + $4.70 (epoch 3), two sampling checks about $0.02, pilot evaluation
sampling 3 x $1.01. Total about $41.2. Then on 2026-12-06: multi-tag retrain $19.55, one-request
check about $0.01, multi-tag evaluation sampling about $3.67. **Total about $64.4.**

### Smoke run (run `6e402932-2738-4022-947e-80c400e1f18a`)

- Training: 20 steps, batch 8. Mean loss of steps 1-5: 2763, of steps 16-20: 2299. Val loss
  (same 8 val clips) 2218 at step 10, 2073 at step 20. Checkpoints `smoke-final` (training) and
  `smoke-final-inf` (inference) saved as `river://` paths.
- Sampling: 11 prompts (5 continuations, 1 per steering side), collected in about 45 s.
  `stop_reason`: 5 `stop` (ended at `<|im_end|>`), 6 `length` (ran to `max_tokens`).
- Evaluation: mean validity 0.892, 5 of 11 fully valid; most errors `delta_no_base` (534).
  Continuations, all players filled, ADE at 12 s: model 13.59 m, constant velocity 14.94 m,
  stand-still 9.72 m. Ball ADE: model 38.01 m, CV 31.14 m. Speed p99 14.04 m/s generated vs 6.55
  real. Steering: only 1 of 6 caption samples usable, so no comparison.
- Verdict: the pipeline works end to end; quality after 20 steps was not the point.

### Full training, delta @ 0.5 m, mixed (run `150c45b2-361b-4e42-9a42-796255630e26`)

- 291 steps (3 epochs, batch 8, LoRA rank 32, lr 2e-4), 15:53-16:57, $19.65.
- Mean loss of steps 1-5: 2763, of steps 287-291: 1917.
- Val loss (32 val clips per pass): 2008 (step 50), 1947 (100), 1905 (150), 1917 (200),
  1862 (250), 1863 (291). No sign of overfitting; flat over the last ~40 steps.
- Checkpoints: `delta-full-step100`, `delta-full-step200`, `delta-full-final` (training),
  `delta-full-final-inf` (inference: `river://150c45b2-361b-4e42-9a42-796255630e26/sampler_weights/delta-full-final-inf`).

### Full sampling: blocked by River inference capacity on 2026-12-03, done 2026-12-04

- 17:14: 115 continuations in one call (old script). Pending on River, then failed after 7200.1 s
  with no output. The Mac also slept 17:28-17:32 during the wait. Stopped with Ctrl+C at 18:02.
- 18:58: resumable script, call 1 of 16 (16 prompts): still `pending`.
- Console for run `150c45b2…`: "Worker: None" (`unload_model` at 16:57, right after training);
  Live capacity "Inference · Waiting for worker capacity to become available".
- 19:23: tried loading `delta-full-final` into a new model (`create_model(checkpoint=...)`,
  run `99a50c2e-d227-4648-b2f6-76bf6e38af54`) and sampling from its in-memory weights.
  `create_model` and `load_weights` completed in seconds, but the 16 `sample_from_training`
  requests stayed pending, "Worker: None". The code for this was not kept.
- 19:30: one prompt to the smoke checkpoint, which sampled in seconds at 15:48, also stayed
  pending. So the cause is River's inference capacity, not this model or the request size.
- No output tokens were generated for any of these requests (Console), so none was billed.
  Dedicated deployments are not enabled for the team (Console: "Contact River to enable access").
  A message to River support was drafted with these run and request ids.
- 2026-12-04 00:00: one-prompt test to the smoke checkpoint timed out after 120 s. 00:08: a
  base-model request (no LoRA, no checkpoint; "The capital of France is", 8 tokens) also timed
  out. So inference was down for `Qwen/Qwen3.5-9B` in general, not only for LoRA checkpoints.
- 2026-12-04 11:05: the one-prompt test came back in 66 s without errors, so capacity was back.
- 2026-12-04 11:06-11:12: full sampling with `--retry-tag 2` (new requests, not re-attaching to
  the timed-out ones): 16 calls of 16-25 s each, **235 samples, 0 errors**, about $2.10.
  `stop_reason`: 232 `stop`, 3 `length` (2 continuations, 1 caption sample).

```bash
caffeinate -i .venv/bin/python scripts/trackA/river_sample.py \
    --checkpoint river://150c45b2-361b-4e42-9a42-796255630e26/sampler_weights/delta-full-final-inf \
    --name delta-full --retry-tag 2 --run --max-usd 4
```

Quick capacity check before a long sampling run (one prompt, about $0.01, gives up after 120 s):

```bash
.venv/bin/python scripts/trackA/river_sample.py \
    --checkpoint river://6e402932-2738-4022-947e-80c400e1f18a/sampler_weights/smoke-final-inf \
    --n-continue 1 --steer-per-side 0 --name capacity-test --fresh --retry-tag "$(date +%s)" \
    --call-timeout 120 --run --max-usd 0.1
```

### Evaluation of the delta model (2026-12-04, `eval/delta-full/report.md`)

235 samples on the held-out test match (IDSSE J03WMX): 115 continuations (8 s observed,
12 s generated) and 120 caption samples (10 prompts per side of 3 pairs, 2 samples each).

- **Validity:** mean rate 0.968; 0.877 of samples fully valid (105 of 115 continuations). Line
  errors: `delta_no_base` 3511, `bad_token` 188, `wrong_count` 19, `truncated_last_line` 17,
  `frame_count` 7. Delta drift: resync excess mean -0.069 m (max 2.954); 10 clips with a resync
  jump > 4.8 m; 3565 clamped values.
- **Continuation, players, ADE / FDE in m (all samples, missing filled):**

| method | 2 s | 4 s | 8 s | 12 s |
|---|---|---|---|---|
| model | 1.68 / 2.91 | 3.56 / 7.24 | **7.76** / 15.67 | 11.57 / 21.91 |
| constant velocity | **1.36 / 2.66** | **3.36** / 7.29 | 8.21 / 17.88 | 13.35 / 28.35 |
| stand-still | 2.70 / 4.41 | 4.69 / 8.10 | 8.00 / **13.52** | **10.46 / 16.71** |

  Fully valid samples only give nearly the same numbers (model ADE at 12 s: 11.53).
  Constant velocity is best up to 4 s, the model has the lowest ADE at 8 s, stand-still is best
  at 12 s. The model beats constant velocity at 8 and 12 s.
- **Ball** (all, filled): model ADE 27.21 / FDE 44.07 m; constant velocity 46.22 / 90.35 m.
- **Plausibility:** on the pitch (lines) 0.948 generated vs 0.998 real; speed p50 / p95 / p99
  1.77 / 5.15 / 6.73 m/s generated vs 2.04 / 5.03 / 6.55 real; player teleports 0.00094
  (real 0), ball teleports 0.00200 (real 0.00053).
- **Steering (positions-only possession proxy for both reference and generated):** no pair
  separates. Generated medians A vs B: turnovers 0 vs 0 possession changes (p 0.75);
  end-to-end vs one-sided: half crossings 1 vs 1 (p 0.49), pressure 0.38 vs 0.26 (p 0.63,
  wrong direction); tempo: mean speed 1.94 vs 1.99 m/s (p 0.22), where real clips are 2.95 vs
  1.77. Generated clips are mostly calm and slow whatever the caption. 13-19 usable samples per
  side.
- **Caption facts vs measured stats** (`scripts/trackA/steer_analysis.py`, 2026-12-04): on the 101 fully valid caption samples, Spearman rank correlations between the number stated in the caption and the same number measured on the generated clip are +0.04 (average speed), 0.00 (midfield crossings), +0.04 (possession changes) and -0.08 (final-third share); the median speed gap between the 2 samples of the same prompt is 0.63 m/s. The model ignores the captions.
- **Swapped-caption likelihood test** (`scripts/trackA/caption_swap_test.py --run --max-usd 1`,
  2026-12-04 11:42-11:50; report `data/processed/river/swap/delta_r0p5_caption_test_n36_random/`, git-ignored).
  36 held-out caption examples (test match J03WMX), loss on the clip tokens only (about 5,035 per
  example) under three prompts, 108 forwards on `delta-full-final`, 0 failed, about $0.85 (client
  estimate). Model loaded in 24 s; the single probe forward took about 2 s; all 108 done in 3.5 min.

  | condition | mean loss | per clip token |
  |---|---|---|
  | correct caption | 2513.48 | 0.49919 |
  | swapped caption | 2513.45 | 0.49918 |
  | no description line | 2514.18 | 0.49933 |

  Swapped - correct: -0.03 [95% bootstrap CI -0.58, +0.54]; correct < swapped in 18 of 36.
  None - correct: +0.70 [-0.08, +1.48] (out of distribution; side note only). **Verdict: the model
  does not read the captions**, so the retrain plan applies (`docs/TRACK_A_CAPTION_PLAN.md`);
  lower-temperature sampling would not help. The token-id check (1 sampling request,
  `return_prompt_token_ids=True`, request `09b104fa-9d86-4f7a-a51e-f3b76f3a903e`) timed out after
  300 s ("Sampling timed out"): River inference was again unavailable while the training-side
  forwards worked. River's tokenization of sampling text is therefore still unverified; the
  swap test itself sends our token ids, so it does not depend on it.
- **Limits:** one test match; one model and one representation (delta), so no comparison yet.

### Speed-only caption pilot (2026-12-04/05, runs `65da231c-a7ee-469f-a0f2-387566668a69` and `1ac22fcb-ee62-4775-b7f5-8c564b436ef3`)

Design and data: `docs/TRACK_A_CAPTION_PLAN.md` ("Speed-only pilot as built"). 8 s clips, one
`Tags: speed X.X` line as the only conditioning, 1,260 train examples, resumed from
`delta-full-final`, LoRA rank 32, lr 2e-4, batch 8.

- **Training:** 316 steps (2 epochs), 13:53-14:35, about $9.30. Val loss (32 val clips per pass)
  1126.9 (step 50), 1126.9 (100), 1118.2 (150), 1112.6 (200), 1110.5 (250), 1106.3 (300), 1106.8 (316).
  Checkpoints `pilot-speed-epoch1(-inf)` after step 158 and `pilot-speed-final(-inf)` after step 316.
- **Third epoch** (rules fixed before the run: `docs/TRACK_A_CAPTION_PLAN.md`, "Third epoch"): resumed
  from `pilot-speed-final` with optimizer state, same constant lr 2e-4, `--start-epoch 2`; 158 steps,
  15:48-16:08, about $4.70. Val loss 1114.9 (step 50), 1110.1 (100), 1110.4 (150), 1113.5 (158),
  slightly above epoch 2's last value (1106.8). Checkpoint `pilot-speed-e3-final(-inf)`.
- **Sampling check:** one request on `delta-full-final-inf` returned in 109 s, no errors (about $0.01).
  Before epoch 3's evaluation, one request on the new `pilot-speed-e3-final-inf` returned in 9 s.
- **Evaluation sampling:** `river_sample.py --prompts .../pilot_speed_r0p5/eval_prompts.jsonl`
  (120 test-match prompts, 2 samples each, seed 0, temperature 1.0, `--call-timeout 600`), once per
  checkpoint (epoch 3 on 2026-12-04, 16:14-16:16): 240 samples each, 0 errors, about $1.01 each. Scored by `scripts/trackA/pilot_speed_eval.py`
  (`samples/pilot-speed-epoch1/`, `samples/pilot-speed-final/`, `samples/pilot-speed-epoch3/`, git-ignored).

| | epoch 1 | epoch 2 | epoch 3 |
|---|---|---|---|
| fully valid samples (mean validity) | 231 / 240 (0.988) | 227 / 240 (0.980) | 235 / 240 (0.994) |
| as stated: valid samples | 115 | 111 | 115 |
| as stated: Spearman(requested, generated) [95% CI] | +0.08 [-0.09, +0.26] | +0.57 [+0.40, +0.70] | +0.52 [+0.38, +0.63] |
| as stated: mean abs(generated - requested) | 0.89 m/s | 0.56 m/s | 0.66 m/s |
| dose-response: valid samples | 116 | 116 | 120 |
| dose-response: slope [95% CI, bootstrap over clips] | +0.20 [+0.05, +0.35] | +0.48 [+0.38, +0.57] | +0.90 [+0.76, +1.05] |
| mean generated speed, requested 1.7 m/s | 3.05 (n 38) | 2.35 (n 39) | 2.38 (n 40) |
| mean generated speed, requested 2.4 m/s | 3.17 (n 39) | 2.75 (n 38) | 2.90 (n 40) |
| mean generated speed, requested 3.4 m/s | 3.39 (n 39) | 3.17 (n 39) | 3.91 (n 40) |
| result (criteria fixed before any run) | fail | partial pass | **pass** |

- **Epoch 1: fail** on both criteria (Spearman CI includes 0; slope 0.20).
- **Epoch 2: partial pass.** Spearman passes (+0.57, CI above 0, 227 valid samples >= 100); the
  slope, 0.48 [0.38, 0.57], is just under the 0.5 bar fixed before the run, so it is not a pass.
  The effect is real (both CIs well above 0, mean speed rises in order with the tag) but
  compressed: generated speeds span about half the requested range and sit high at the slow end.
  For comparison, the delta model's caption speed Spearman was +0.04.
- **Epoch 3: pass** on both criteria: Spearman +0.52 [+0.38, +0.63] on 235 valid samples, slope
  +0.90 [+0.76, +1.05]. The generated speed now follows the tag over almost the full requested
  range (2.38 -> 3.91 m/s for 1.7 -> 3.4), but with an upward offset of about +0.5 to +0.7 m/s at
  every level, so the mean error (0.66 m/s) did not improve on epoch 2. The Spearman CIs of
  epochs 2 and 3 overlap. Val loss rose slightly during epoch 3.
- **Scope:** one held-out match (J03WMX), one tag (speed), 60 clips. Per the stop rule fixed before
  epoch 3, there is no further speed-tag training. Whether to run a full caption retrain built on
  short tags is a separate decision.

### Multi-tag retrain (2026-12-06, run `9e3173f6-8c8c-41fd-a744-2de66b856894`)

Design, tags, survey and the pass criteria (fixed before the run): `docs/TRACK_A_CAPTION_PLAN.md`
("Multi-tag retrain"). 20 s clips, one line `Tags: speed X.X, ball halfway crossings N` as the only
conditioning, 770 train examples (4.12M tokens), resumed from `pilot-speed-e3-final` with optimizer
state, LoRA rank 32, constant lr 2e-4, batch 8.

- **Training:** 291 steps (3 epochs). River took about 7 minutes to assign a worker (13:04 launch,
  model created 13:11:32), then 13:11-14:13, about $19.55. Train loss 2358 (step 1) -> 1867 (291).
  Val loss (88 val clips per pass) **rose** the whole run: 2504.7 (step 50), 2536.6 (100), 2561.4
  (150), 2657.8 (200), 2686.7 (250), 2669.1 (291). Per the plan the final checkpoint is evaluated
  anyway. Checkpoints `multitag-epoch1/2(-inf)`, `multitag-step100/200`, `multitag-final(-inf)`.
- **Sampling check:** one request on `multitag-final-inf` returned in 119 s, no errors (about $0.01).
- **Evaluation sampling:** `river_sample.py --prompts .../multitag_r0p5/eval_prompts.jsonl` (180
  test-match prompts from J03WMX, 2 samples each, temperature 1.0, `--call-timeout 600`),
  14:16-14:26: 360 samples, 0 errors, about $3.67. Scored by `scripts/trackA/multitag_eval.py`
  (`samples/multitag-final/multitag_report.md`, git-ignored).

Fully valid: 338 / 360 (mean validity 0.991); asked 112/120, speed dose 117/120, crossings dose 109/120.

| | speed | crossings |
|---|---|---|
| as stated: Spearman(requested, generated) [95% CI, clips resampled] | +0.36 [+0.16, +0.53] | -0.06 [-0.25, +0.14] |
| as stated: mean abs(generated - requested) | 0.41 m/s | 0.96 |
| dose-response slope [95% CI] | +0.55 [+0.40, +0.70] | -0.06 [-0.19, +0.06] |
| cross-talk slope (other tag's generated value) [95% CI] | -0.16 [-0.48, +0.16] crossings per m/s | -0.02 [-0.08, +0.04] m/s per crossing |
| valid samples (asked + that tag's dose set) | 229 | 221 |
| result (criteria fixed before the run) | **pass** | **fail** |

| requested speed (m/s) | 1.9 | 2.4 | 3.0 |
|---|---|---|---|
| mean generated speed (n) | 1.94 (40) | 2.26 (39) | 2.54 (38) |

| requested crossings | 0 | 1 | 3 |
|---|---|---|---|
| mean generated crossings (n) | 0.89 (37) | 0.73 (37) | 0.69 (35) |
| possession changes, positions-only proxy (reported, not a criterion) | 1.46 | 1.84 | 1.51 |

- **Retrain: fail**, only because the rule fixed before the run required both tags to pass:
  speed passes on its own, crossings fails.
- **Speed passes again**, with a smaller slope and Spearman than the speed-only pilot (slope +0.55 vs +0.90,
  Spearman +0.36 vs +0.52). The generated speed now spans 1.94 -> 2.54 m/s for a requested 1.9 ->
  3.0 and has no upward offset (mean error 0.41 m/s vs 0.66). The comparison with the pilot is not
  like for like: the pilot used 8 s clips, 1,260 train examples and 474 steps from the delta model,
  while the multi-tag model used 20 s clips, 770 train examples and 291 more steps on top of the
  pilot, with different requested levels (1.7 / 2.4 / 3.4 vs 1.9 / 2.4 / 3.0 m/s) and different test
  clips. The difference is confounded by clip length, example count and amount of training, so it
  should not be read as the second tag "diluting" the speed tag; that was not tested.
- **The crossings tag has no effect.** Generated crossings stay at about 0.7-0.9 per 20 s clip
  whatever is requested; across all valid samples the counts are 0: 140, 1: 132, 2: 43, 3: 18,
  4+: 5. That matches how often the ball crosses halfway in real clips (as-stated test clips: real mean 0.96,
  generated 0.98), so the model learned the base rate, not the tag. "Back-and-forth" prompts
  (crossings 3) are therefore **not** steerable with this model.
- **Likely reasons (not tested):** a crossing is a rare event far from the tag in the text (one
  ball line out of 50 frames per crossing), while speed is visible in every player line; and
  the rising val loss suggests training overfit the 770 train clips rather than learning the tag.
  Too few examples is not enough to explain it: 3+ crossings is the thinnest level (104 train
  clips), but the model does not separate 0 from 1 crossing either (246 and 271 train clips).
- **Stop rule:** one retrain, no follow-up run.

## River facts used (from docs.river.ai, read 2026-11-29)

- SDK `river-client` (`import river_client as river`). Training is a client-side loop
  (`session.create_model`, `model.forward_backward`, `model.optim_step`, `model.save_weights`).
  There is no file upload and no job API.
- Pricing (`console.river.ai/api/public/pricing`, linked from the docs; USD per 1M tokens),
  `Qwen/Qwen3.5-9B`: training 1.46; sampling input 0.66, cached 0.132, output 1.99.
- Tokenizer: the River docs load `AutoTokenizer.from_pretrained(BASE)`. Track A uses the HF
  repo `Qwen/Qwen3.5-9B`'s `tokenizer.json` (revision `c202236`) with `tokenizers` only.
  `model_max_length` 262,144; EOS `<|im_end|>`.
