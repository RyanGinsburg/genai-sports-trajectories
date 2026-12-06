# Track A write-up: generating soccer trajectories from text with a fine-tuned LLM

Phase 2, Track A, 2026-11-29 to 2026-12-06. Branch `track-a/river`. Full log, commands and every
number with its source: `docs/history/TRACK_A_LOG.md`. Caption retrain and pilot design:
`docs/history/CAPTION_PLAN.md`.

## Question

Can a hosted LLM, fine-tuned on tracking data written as text, (1) generate plausible player and
ball movement and (2) be steered by a text description of the play?

## Setup

- **Data:** IDSSE only (7 German professional matches from the DFL; the only dataset licensed for upload). Match-level
  split from `configs/split.json`: 5 train, 1 val (J03WOH), 1 test (J03WMX). Every result
  below is on the held-out test match.
- **Text format:** All tracked players and the ball at 2.5 Hz on a 0.5 m grid, written as the change from the
  previous frame ("delta" format) with periodic full-position keyframes (`docs/CLIP_TEXT_FORMAT.md`).
- **Model:** Qwen/Qwen3.5-9B with LoRA (rank 32) on River AI, lr 2e-4, batch 8.
- **Main model ("delta model"):** 20 s clips, trained on two tasks: continuation (8 s observed,
  generate the next 12 s) and captioned generation (a multi-fact description of tempo, possession
  changes, pressure and field position, then the clip). 3 epochs, 291 steps, $19.65.
- **Process:** every River call was run by a person with a spend cap; pass criteria for the
  steering pilot were fixed in writing before any run.

## Results

**1. The model generates plausible movement.** On the test match, 96.8% of generated lines
parse, and 88% of continuation samples are fully valid. Speed distribution is close to real
(median 1.77 vs 2.04 m/s, 99th percentile 6.73 vs 6.55 m/s); 94.8% of positions are on the
pitch (real 99.8%).

**2. Continuation is competitive with simple baselines only at longer horizons.** Player ADE /
FDE in m:

| method | 2 s | 4 s | 8 s | 12 s |
|---|---|---|---|---|
| model | 1.68 / 2.91 | 3.56 / 7.24 | **7.76** / 15.67 | 11.57 / 21.91 |
| constant velocity | **1.36 / 2.66** | **3.36** / 7.29 | 8.21 / 17.88 | 13.35 / 28.35 |
| stand-still | 2.70 / 4.41 | 4.69 / 8.10 | 8.00 / **13.52** | **10.46 / 16.71** |

The model beats constant velocity from 8 s on, but standing still is better at 12 s. For the
ball the model is clearly better than constant velocity (ADE 27.2 vs 46.2 m).

**3. The main model ignored its captions.** The numbers stated in a caption had no relation to
the same numbers measured on the generated clip (Spearman: speed +0.04, possession changes
+0.04, midfield crossings 0.00, final-third share −0.08). A likelihood test confirmed it:
pairing a real clip with another clip's caption did not make the clip less likely (difference
−0.03, 95% CI [−0.58, +0.54]). Likely cause: the captions were long and their facts are only
weakly visible in the clip text, so the model learned to skip them.

**4. A single short tag does steer the model.** Pilot: 8 s clips with one line,
`Tags: speed X.X` (the clip's measured mean player speed), resumed from the delta model.
Evaluated on 60 test-match clips, with each clip's own tag and with the tag set to 1.7, 2.4 and
3.4 m/s. Criteria fixed before the run: Spearman ≥ 0.3 (CI > 0) and dose-response slope ≥ 0.5
(CI > 0).

| | epoch 1 | epoch 2 | epoch 3 |
|---|---|---|---|
| Spearman(requested, generated) [95% CI] | +0.08 [−0.09, +0.26] | +0.57 [+0.40, +0.70] | +0.52 [+0.38, +0.63] |
| dose-response slope [95% CI] | +0.20 [+0.05, +0.35] | +0.48 [+0.38, +0.57] | +0.90 [+0.76, +1.05] |
| mean generated speed at 1.7 / 2.4 / 3.4 m/s | 3.05 / 3.17 / 3.39 | 2.35 / 2.75 / 3.17 | 2.38 / 2.90 / 3.91 |
| result | fail | partial pass | **pass** |

After three epochs the generated speed follows the requested one over almost the full range.
It runs about 0.5–0.7 m/s fast at every level, so the mean error (0.66 m/s) is no better than at
epoch 2 (0.56 m/s). The rule fixed beforehand was to stop speed-tag training after epoch 3
whatever the result.

**5. A second tag, ball halfway-line crossings, did not steer the model.** To support prompts such as
"a back-and-forth game", the pilot model was retrained (3 epochs, $19.55) on 20 s clips with two
tags, `Tags: speed X.X, ball halfway crossings N`, and evaluated on 60 test-match clips with
criteria fixed before the run (same as the pilot, per tag; both tags had to pass).

| | speed | crossings |
|---|---|---|
| Spearman(requested, generated) [95% CI] | +0.36 [+0.16, +0.53] | −0.06 [−0.25, +0.14] |
| dose-response slope [95% CI] | +0.55 [+0.40, +0.70] | −0.06 [−0.19, +0.06] |
| mean generated value at low / medium / high request | 1.94 / 2.26 / 2.54 m/s (asked 1.9 / 2.4 / 3.0) | 0.89 / 0.73 / 0.69 (asked 0 / 1 / 3) |
| result | pass | **fail** |

Speed still steers on its own (it passes both criteria), with a smaller slope than in the pilot
(+0.55 vs +0.90). That comparison is not like for like: the pilot used 8 s clips, 1,260 train
examples and 474 steps from the delta model, while the multi-tag model used 20 s clips, 770 train
examples and 291 more steps on top of the pilot, with different requested levels (1.7 / 2.4 / 3.4 vs
1.9 / 2.4 / 3.0 m/s) and different test clips. The difference is confounded by clip length, example
count and amount of training, so it should not be read as the second tag "diluting" the speed tag;
that was not tested. Crossings had no effect: the model generates the real base rate (about one
crossing per 20 s) whatever is requested, and it does not even separate 0 from 1 crossing, though
both levels have about 250 training clips. Validation loss rose throughout the run. So "back-and-
forth" prompts are not steerable with this model. The retrain as a whole fails only because the rule
fixed before the run required both tags to pass. The stop rule fixed beforehand allowed one retrain
and no follow-up run.

## What this does and does not show

- **Shows:** a 9B LLM fine-tuned on text-encoded tracking data produces physically plausible
  multi-agent movement, and it can be conditioned on text when the conditioning is a single,
  directly measurable tag.
- **Does not show:**
  - **Delta vs no-label format.** The planned ablation (same data written as plain coordinates,
    est. $31) was **not run**. No claim is made that the delta format is better or worse.
  - **Steering by richer descriptions.** Speed is the only tag shown to work. A second tag
    (ball halfway crossings) was trained and failed; possession changes, pressure and field
    position were not tried as tags. Why crossings failed (a rare event in the text, overfitting,
    or something else) was not tested.
  - **Generality.** One test match, 60 clips per tag evaluation; sampling at temperature 1.0 only.
- The continuation results do not beat a stand-still baseline at 12 s; a stronger baseline set
  (e.g. Track B's local models) would be the fair comparison.

## Cost

About $64.4 on River in total (client-side estimates; the Console showed slightly less for the
same period): delta model $19.65, smoke run and delta-model sampling about $3.6, caption test $0.85, speed
pilot training $14.00 (3 epochs), pilot evaluation $3.03, multi-tag retrain $19.55, multi-tag
evaluation $3.67, capacity checks about $0.04.

## Possible next step (not decided)

None is planned. The multi-tag retrain was the one allowed follow-up. River capacity was unreliable
(sampling down for about 18 hours on 2026-12-03; a 7-minute wait for a training worker on
2026-12-06), so any further run should start with the one-request capacity check.
