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
- [ ] 10. `scripts/trackA/river_train.py` (dry run default; `--run --max-usd`)
- [ ] 11. `scripts/trackA/river_sample.py`
- [ ] 12. `scripts/trackA/evaluate.py` + fake models (ground truth, constant velocity)
- [ ] 13. List the training-format conflicts in the River docs and the source trusted; ask if unresolved
- [ ] 14. Re-check every number; give the exact training command
- **STOP: Gate 3**

## Decisions

| Date | Decision |
|---|---|
| 2026-11-29 | Worktree without `data/raw`; the 15 raw-archive tests run from main before any merge |
| 2026-11-29 | Gate 1: drop the labeled format from training; delta parse clamps, resyncs, reports drift |
| 2026-11-29 | Gate 2: clamp margin stays at 5 m; default mode mixed for delta@0.5 and nolabel@0.5; "back and forth" wording for end_to_end + frequent turnovers; steering compares generated clips with real-clip reference ranges under the same possession proxy |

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
  `reports/caption_spotcheck.html`. **Not verified by a person yet.**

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

## River facts used (from docs.river.ai, read 2026-11-29)

- SDK `river-client` (`import river_client as river`). Training is a client-side loop
  (`session.create_model`, `model.forward_backward`, `model.optim_step`, `model.save_weights`).
  There is no file upload and no job API.
- Pricing (`console.river.ai/api/public/pricing`, linked from the docs; USD per 1M tokens),
  `Qwen/Qwen3.5-9B`: training 1.46; sampling input 0.66, cached 0.132, output 1.99.
- Tokenizer: the River docs load `AutoTokenizer.from_pretrained(BASE)`. Track A uses the HF
  repo `Qwen/Qwen3.5-9B`'s `tokenizer.json` (revision `c202236`) with `tokenizers` only.
  `model_max_length` 262,144; EOS `<|im_end|>`.
