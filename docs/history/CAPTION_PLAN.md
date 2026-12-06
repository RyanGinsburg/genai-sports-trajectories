# Track A: caption retrain plan (draft, 2026-12-04; full retrain not approved; speed pilot built, not run)

Goal: make captions change what the model generates. On the delta model the caption facts and
the measured stats of generated clips are uncorrelated (Spearman +0.04 speed, 0.00 midfield
crossings, +0.04 possession changes, -0.08 final-third share; 101 valid samples). The sampling
prompt matches the training prompt byte for byte, so this is not a format bug.

## What changes

1. **8 s clips instead of 20 s** (20 frames at 2.5 Hz). Same preset `gen_20s_2p5hz` with the
   overrides `input_s=8, stride_s=8` (train may use `stride_s=4`). `extract_preset` takes
   overrides, so `src/common` does not change.
   - Measured on train clips: completion 2,020 tokens (20 s: 5,053); prompt with a short
     caption and tag line about 328 tokens; about 2,350 tokens per example.
   - Honest note: the description's share of each example only rises from about 1.2% to 2-3%,
     because the jersey header (about 280 tokens) dominates the prompt. The main gain is
     2.3 times more examples per dollar, and a shorter clip to summarise per caption.
2. **A compact tag line right before the frames**, e.g.
   `Tags: speed 2.9; tempo high; attacking home; zone home attacking third` (19 tokens),
   between the header and `Clip, 8 s (20 frames):`. The numbers are the measured values of the clip.
3. **Several captions per clip (augmentation)**: K = 2 per clip by default, each with a
   different phrasing from the existing pools, plus caption dropout, so each half the model
   learns from both channels: one copy keeps the tag but drops the free text, one keeps both.
4. **Stage 1: easy attributes only**, all measurable from positions alone:
   - average player speed (number, 1 decimal);
   - tempo band (slow / medium / high; thresholds fitted on train only, as now);
   - attacking team (the team whose attacking third holds the ball longer);
   - zone (where the ball spends most time: a team's defensive third, middle third, attacking third).
   **Stage 2, only if stage 1 passes:** counts, i.e. possession changes and midfield crossings.
5. **Training**: resume from `delta-full-final` (`river_train.py --resume`), caption examples
   only, LoRA rank 32, lr 2e-4, batch 8. Starting from the trained model keeps what it learned
   about movement; continuations are checked for regressions (below).

## Data, without leakage

Match-level splits as now (`configs/split.json`, view `idsse_only`): train 5 matches, val
J03WOH, test J03WMX. Usable 8 s windows (counted with `count_preset`; the 20 s counts reproduce
today's 770 / 88 / 115):

| split | matches | 8 s, stride 8 s | 8 s, stride 4 s (train only, overlapping) |
|---|---|---|---|
| train | 5 | 1,260 | 2,491 |
| val | 1 | 289 | - |
| test | 1 | 359 | - |

- Thresholds (tempo bands) are fitted on train clips only. Augmented copies of a clip stay in
  that clip's split. Overlapping windows (stride 4) only in train. The val match is used for the
  validation loss, and the test match only for the final evaluation.

## Cost (Qwen3.5-9B: train $1.46/1M tokens, sampling $0.66/1M in, $1.99/1M out)

| option | examples per epoch | tokens per epoch | epochs | training cost |
|---|---|---|---|---|
| **A (proposed)**: stride 8, K = 2 | 2,520 (315 steps) | 5.9M | 2 | **about $17.3** |
| B: stride 4, K = 2 | 4,982 | 11.7M | 2 | about $34.2 |
| C: pilot, speed tag only, stride 8, K = 1 | 1,260 | 3.0M | 1 | about $4.3 |

Add about $0.9 of validation passes (4 x 64 val examples) for A. Evaluation (below): sampling
240 samples worst case about $1.3; swapped-caption test on the new model about $0.4.
**Option A in total: about $20.**

## Evaluation

On held-out prompts from the test match only, with `scripts/trackA/steer_analysis.py`
(extended to read the tag line) and `scripts/trackA/caption_swap_test.py`:

1. **As stated:** 60 test clips, their own tags and captions, 2 samples each. Spearman between
   requested and generated speed.
2. **Dose-response (counterfactual):** the same 20 test clips' prompts with the speed tag set to
   1.6, 2.2 and 2.8 m/s (and tempo band, attacking team and zone flipped), 2 samples each.
   Slope of generated speed on requested speed.
3. **Swapped-caption likelihood test** on the new model: b - a should be clearly above 0.
4. **No regression:** 40 test continuations; ADE at 8 s not more than 10% worse than today's 7.76 m.

**What counts as a real effect (fixed before running):**
- speed: Spearman at least 0.3 with the 95% bootstrap CI above 0, on at least 100 valid samples
  (today +0.04); and the dose-response slope at least 0.5 with its CI above 0;
- attacking team and zone: generated matches requested in at least 70% of samples, binomial
  95% CI above the chance rate (50% for team, 33% for zone);
- tempo band: ordinal Spearman at least 0.3 with CI above 0.
Stage 2 only starts if speed and at least one of team / zone pass.

## Before any of this

- Run the swapped-caption test on the current model (`caption_swap_test.py --run --max-usd 1`,
  dry run: 108 forwards, 580,696 tokens, about $0.85). If b - a is already clearly above 0, the
  model reads captions but sampling hides it, and lower-temperature sampling should be tried
  before retraining.
- Optional (about $0.01): one sampling request with `return_prompt_token_ids=True` to confirm
  that River tokenizes the sampling text into the same ids we trained on. This is the only part
  of the prompt check that cannot be done offline.

## Speed-only pilot as built (2026-12-04, option C; not run)

The swapped-caption test (docs/history/TRACK_A_LOG.md, Runs) confirmed the delta model ignores captions.
Built with `scripts/trackA/build_pilot_speed.py` into `data/processed/river/pilot_speed_r0p5/`
(git-ignored):

- 8 s clips (`input_s=8, stride_s=8` on every split): train 1,260, val 289, test 359, as counted above.
- One example per clip, caption mode, prompt = instructions + header + `Tags: speed X.X` +
  `Clip, 8 s (20 frames):`. **No free-text description**, so speed is the only conditioning signal.
- The tag is `speed_mean` (src/trackA/descriptors.describe) measured on the positions the
  completion encodes (0.5 m grid), rounded to 0.1 m/s; generated clips are measured with the same
  code. Train tags p10/p50/p90 1.7 / 2.4 / 3.4 m/s, 0.9-4.9, 40 distinct values; |tag - measured|
  <= 0.05 everywhere. Grid vs raw positions: +0.067 m/s on average, Spearman 1.000.
- Tokens: train 2,923,606 (305 prompt + 2,015 completion per example). 1 epoch = 158 steps:
  $4.27 training + $0.43 for 4 validation passes = **$4.70** (river_train.py dry run). Same price
  from base or resumed (loading a checkpoint is not billed).
- Evaluation prompts (`eval_prompts.jsonl`, test match only): 60 clips with their own tag
  (as stated) and 20 of them at **1.7 / 2.4 / 3.4 m/s** (dose-response; changed from 1.6 / 2.2 / 2.8
  because those sat at train p5 / p35 / p70; the new levels are train p10 / p50 / p90), 2 samples each,
  240 samples, at most $1.27. Scored by `scripts/trackA/pilot_speed_eval.py` against the criteria above.
- Caveat: total caption exposure (1,260 examples x 1 epoch) is about the same as in the delta
  run (373 x 3 = 1,119), so a negative pilot is weaker evidence than a positive one.
- **Approved 2026-12-04: 2 epochs, resumed from `delta-full-final`.** River_train.py dry run:
  316 steps, 5,847,212 training tokens = $8.54, 7 validation passes x 74,285 tokens = $0.76,
  **total $9.30**; `--max-usd 10`. `river_train.py` now saves `pilot-speed-epoch1` (training) and
  `pilot-speed-epoch1-inf` (inference) after step 158, so epoch 1 and epoch 2 (`-final-inf`) can be
  sampled and compared on the same eval prompts (each at most $1.27). Time: the delta run took about
  12 s per step at about 43k tokens per step; pilot steps carry about 18.6k tokens, so roughly 30-65 min.

## Third epoch: rules fixed before the run (2026-12-05; approved and run 2026-12-04: pass, see docs/history/TRACK_A_LOG.md)

Epoch 2 was a partial pass (docs/history/TRACK_A_LOG.md, "Speed-only caption pilot"): Spearman +0.57
[+0.40, +0.70] passes; slope 0.48 [0.38, 0.57] is just under the 0.5 bar.

- **Training:** resume from the training checkpoint `pilot-speed-final`
  (`river://65da231c-a7ee-469f-a0f2-387566668a69/weights/pilot-speed-final`). The SDK loads a
  `river://` string with `load_weights(..., load_optimizer=True)`, so the Adam state and step
  counter carry over (the step counter already did: 291 -> 449 -> 607). The learning rate has been a
  constant 2e-4 with no warmup or schedule since the first delta step, so nothing restarts: epoch 3
  continues the same constant-rate run. `--start-epoch 2` gives it the shuffle a continuous
  3-epoch run would have had. 158 steps, $4.27 training + $0.43 validation = $4.70; `--max-usd 5`.
- **Evaluation:** the same 120 prompts (`pilot_speed_r0p5/eval_prompts.jsonl`, unchanged), 2
  samples each, seed 0, temperature 1.0, scored by `pilot_speed_eval.py` with the same pass
  criteria (Spearman >= 0.3 with CI > 0 on >= 100 valid samples; slope >= 0.5 with CI > 0).
- **Sampling check:** before the evaluation sampling, one request against the new
  `pilot-speed-e3-final-inf` checkpoint with a 5-minute timeout; no evaluation batch if it
  doesn't return.
- **Reporting:** one table with epochs 1, 2 and 3 in docs/history/TRACK_A_LOG.md, whatever the result.
- **Stop rule:** no further speed-tag training after epoch 3, whatever the result. A pass or a
  fail is written up as it is; the criteria are not changed after seeing the numbers.
- **Remaining River spend:** about $1.02 (check + evaluation) unless we decide on the full
  caption retrain after seeing epoch 3.

## Multi-tag retrain for "back-and-forth" prompts (planned 2026-12-04; approved 2026-12-04: 3 epochs, about $23.2; run 2026-12-06: speed pass, crossings fail, retrain fail, see docs/history/TRACK_A_LOG.md)

Goal: a demo where natural language ("a back-and-forth game", "slow build-up") steers the
generated clip, using what the speed pilot showed works: short tags measured from the data,
one compact line before the frames. Built by `scripts/trackA/build_multitag.py` (local, no
network); tests `tests/test_trackA_multitag.py`.

### Tags (computed from the data, measured the same way on generated clips)

Both are `src/trackA/descriptors.describe` on the positions the completion encodes (the 0.5 m
grid text parsed back), so tag and evaluation use identical code:

- **speed**: mean player speed (22 players, 0.4 s steps), 0.1 m/s steps. As in the pilot.
- **crossings**: ball crossings of the halfway line (x = 0) with a ±1 m hysteresis band, an
  integer. The ball is the main "back-and-forth" signal.

Tag line, right before the frames, speed first as in the pilot:

    Tags: speed 2.4, ball halfway crossings 2
    Clip, 20 s (50 frames):

**Possession changes: left out.** A generated clip has no possession data, so it can only be
measured with the positions-only proxy (nearest player within 2 m). On 20 s train clips the
proxy gives the same count as IDSSE's possession data in only 44% of clips (Spearman 0.74) and
overcounts (mean 2.64 vs 1.61). Training on the data count would make the tag and the
evaluation measure disagree; training on the proxy count would teach a noisy quantity that hinges
on ball-player distances under 2 m, close to the resolution of a 0.5 m grid at 2.5 Hz. The delta
model did not follow possession changes in its captions (Spearman +0.04), and they correlate with
speed (+0.43), so they would add little that speed doesn't. The proxy count is still reported on
generated clips, as a description only.

**Clip length: 20 s, not 8 s.** In 8 s clips the ball crosses halfway 0 times in 64% of train
clips and 2+ times in only 8%, too little range to steer on. 20 s also matches the delta model.

### Dry-run survey (`build_multitag.py --survey-only`; 2026-12-04)

Grid-parsed positions. Bands: speed by 20 s train tertiles (< 2.2 / 2.2-2.6 / ≥ 2.6 m/s);
crossings 0 / 1 / 2+; possession changes 0 / 1-2 / 3+.

| clips | split | n | tag | p10 / p50 / p90 | low / medium / high |
|---|---|---|---|---|---|
| 20 s | train | 770 | speed | 1.85 / 2.37 / 3.01 | 267 / 258 / 245 |
| 20 s | train | 770 | crossings | 0 / 1 / 3 | 246 / 271 / 253 |
| 20 s | train | 770 | possession (data) | 0 / 1 / 4 | 242 / 335 / 193 |
| 20 s | val | 88 | speed | 2.11 / 2.60 / 3.17 | 15 / 29 / 44 |
| 20 s | val | 88 | crossings | 0 / 1 / 2 | 25 / 41 / 22 |
| 20 s | test | 115 | speed | 1.94 / 2.36 / 3.01 | 39 / 46 / 30 |
| 20 s | test | 115 | crossings | 0 / 1 / 2 | 39 / 48 / 28 |
| 20 s | test | 115 | possession (data) | 0 / 2 / 4 | 33 / 45 / 37 |
| 8 s | train | 1260 | speed | 1.69 / 2.37 / 3.35 | 484 / 291 / 485 |
| 8 s | train | 1260 | crossings | 0 / 0 / 1 | 807 / 352 / 101 |
| 8 s | test | 359 | crossings | 0 / 0 / 1 | 241 / 96 / 22 |

20 s train crossings in detail: 0: 246, 1: 271, 2: 149, 3: 68, 4: 31, 5: 4, 6: 1 (3+: 104 clips).
Between tags (20 s train, Spearman): speed-crossings +0.29, speed-possession +0.43,
crossings-possession +0.18. Speed band x crossings band:

| speed \ crossings | 0 | 1 | 2+ |
|---|---|---|---|
| low | 140 | 65 | 62 |
| medium | 76 | 93 | 89 |
| high | 30 | 113 | 102 |

Every cell has at least 30 clips, so the two tags can be varied separately. Clips with 3+
crossings have a median speed of 2.41 m/s (medium): in this data a back-and-forth clip is not
a fast one. Only 12 train clips have both speed ≥ 3.0 and 3+ crossings. **Verdict: enough
variety at 20 s for speed (as in the pilot) and for crossings at 0 / 1 / 2+; "3 crossings" sits
at train p90 (104 clips) and is the thinnest level.**

### Training

- **Data:** `data/processed/river/multitag_r0p5/`, one caption example per 20 s clip: 770 train
  (stride 10 s, overlapping), 88 val, 115 test (J03WMX, held out). 4,120,607 train tokens, mean
  5,351 per example (312 prompt, 5,040 completion), 0 tokenizer boundary mismatches. Every tag
  re-measured from its completion text matches.
- **Resume from `pilot-speed-e3-final`** (recommended; training checkpoint
  `river://1ac22fcb-ee62-4775-b7f5-8c564b436ef3/weights/pilot-speed-e3-final`, with optimizer
  state). It already reads a tag line and follows `speed`, and it descends from the delta model,
  which learned 20 s clips. Alternatives: `delta-full-final` knows 20 s clips but learned to
  ignore captions; base would have to learn the text format again (the delta model needed 291
  steps for that) together with the tags, at the same cost per epoch.
- **3 epochs** (recommended): 291 steps, batch 8, LoRA rank 32, constant lr 2e-4 (as every
  Track A run), checkpoints after epochs 1 and 2 and at the end. The pilot needed 3 epochs
  (474 steps) to pass on one tag; 2 epochs here would be only 194 steps for a new tag.
- **Cost (river_train.py dry run):** 3 epochs $18.05 training + $1.50 validation (6 passes of 32
  val clips) = **$19.55**, `--max-usd 21`, about 65 min (the delta model's 291 steps took 64 min).
  2 epochs: $12.03 + $1.00 = $13.03, about 43 min.

### Evaluation (fixed before any run)

Held-out prompts `multitag_r0p5/eval_prompts.jsonl`, test match J03WMX only, 2 samples per
prompt, seed 0, temperature 1.0, as in the pilot:

- **asked:** 60 test clips, each with its own two tags (120 samples). Per tag: Spearman
  (requested, generated) with a 95% bootstrap CI over prompts.
- **speed_dose:** 20 of those clips × speed 1.9 / 2.4 / 3.0 (20 s train p10 / p50 / p90), crossings
  kept at the clip's own value (120 samples). OLS slope of generated on requested speed, 95% CI
  from a bootstrap over clips.
- **cross_dose:** the same 20 clips × crossings 0 / 1 / 3, speed kept at the clip's own value (120
  samples). Slope of generated on requested crossings, same CI.

Only fully valid samples (all 50 frames parse) are measured. **Pass criteria, per tag**, the same
as the pilot: Spearman ≥ 0.3 with CI > 0 on ≥ 100 valid samples (asked + that tag's dose set), and
slope ≥ 0.5 with CI > 0. The retrain passes if both tags pass; each tag's result is reported
either way. The demo may claim "back-and-forth" steering only if crossings passes.
Reported, not criteria: validity, mean error and mean generated value per level, cross-talk (the
slope of generated speed on requested crossings in cross_dose, and the reverse), and possession
changes (proxy) per level.

Only the final checkpoint is scored for the pass. The epoch 1 and 2 checkpoints are saved but not
evaluated, unless decided before the run (about $3.70 each).

**Sampling:** first one request against the new `multitag-final-inf` checkpoint with a 5-minute
timeout, then 180 prompts / 360 samples: at most $4.64 (every sample to `max_tokens` 6,370),
expected about $3.68, `--max-usd 5`, about 8 min. The scorer is `scripts/trackA/multitag_eval.py`
(the pilot's scorer extended to two tags plus cross-talk; tie-aware Spearman; every CI resamples
whole clips). Offline tests with fake models: one that obeys both tags passes both; one that
returns random clips fails both; one that returns the prompt's own clip passes "as stated" but
fails dose-response (slope 0); one that obeys speed only passes speed and fails crossings.

**Total if approved: about $23.2** ($19.55 training + about $0.01 check + about $3.68 evaluation;
at most $24.2).

### Prompt layer (`src/trackA/prompt_layer.py`, rule-based, no model call)

`interpret(text)` turns a request into tag values, and lists the rules that fired, so the demo
can show how it read the request. Values are the evaluated dose levels: speed low / medium /
high = 1.9 / 2.4 / 3.0 m/s, crossings low / medium / high = 0 / 1 / 3. Precedence:

1. explicit numbers: "speed 2.7", "2.7 m/s"; "3 crossings", "crosses halfway 3 times" (clamped
   to the train range: speed 1.1-4.0, crossings 0-6)
2. tempo words → speed: fast / quick / high tempo / frantic / pressing → 3.0; slow / calm / quiet
   / low tempo → 1.9; moderate / medium tempo → 2.4
3. style phrases: back-and-forth / end-to-end / open game / transitions → crossings 3 (speed stays
   medium: real 3+ crossing clips have median speed 2.41); slow build-up / patient / keeping the
   ball → speed 1.9, crossings 0 (76 train clips match); one-sided / camped / pinned back →
   crossings 0
4. defaults: speed 2.4, crossings 1 (train medians)

A keyword preceded within two words, in the same clause, by not / no / without / never is
skipped and reported. Examples: "a back-and-forth game" → speed 2.4, crossings 3;
"back-and-forth but slow" → 1.9, 3; "end-to-end, fast and frantic" → 3.0, 3; "slow build-up
from the back" → 1.9, 0; "not a back-and-forth game" → 2.4, 1 (defaults).

### Stop rule

One retrain. Results are reported as they come out, pass or fail, in one table per tag; the
criteria above are not changed after seeing numbers, and there is no follow-up training run.

**Outcome (2026-12-06):** speed passed (Spearman +0.36 [+0.16, +0.53], slope +0.55 [+0.40, +0.70]),
crossings failed (Spearman -0.06 [-0.25, +0.14], slope -0.06 [-0.19, +0.06]); the retrain fails.
Full results: `docs/history/TRACK_A_LOG.md`, "Multi-tag retrain". The prompt layer's crossings mapping
therefore has no measured effect on the generated clip.
