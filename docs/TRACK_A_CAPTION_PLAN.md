# Track A: caption retrain plan (draft, 2026-12-04, not approved, nothing built)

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
