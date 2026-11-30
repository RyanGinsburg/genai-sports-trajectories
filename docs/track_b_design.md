# Track B design: coordinates vs movement tokens (Gate B0)

Status: **approved with changes, 2026-11-29** (revision 3, after B1). Fixed before any model
was trained; the analysis cannot be changed after results are seen. Anything not
listed as primary or pre-registered secondary is exploratory. Shared code: `src/common/`
(`docs/COMMON_API.md`).

Decisions taken with the user: the headline uses the 7 LOMO folds whose **test** match is
IDSSE (same models, trained on the other matches); a continuous displacement control
(A-disp) is included, so the design is 2×2 (absolute / relative frame × continuous /
discrete). Revision 2: one-shot decoding for all families; identical absolute-position
channel for A-disp and D; oracle quantization floors and error above the floor; fixed steps
without checkpoint selection, same-provider validation, identical LR grid; pre-registered
secondary hypotheses; training mask mixture including 0%. Run P1 first; P2 and P3 are
decided after the B2 timing. Revision 3 (after B1, before any model was trained): LR grid
moved to fold 1, fold 2 pre-registered as tuning-adjacent, H1 also reported without
fold 2; scope stated as in-play windows; speed filter (> 15 m/s) pre-registered; scaling of
the continuous displacement channel fixed.

## 1. Task and data

- Preset `pred_7s_5hz`: input 2 s = 10 frames, horizon 5 s = 25 frames, at 5 Hz. Input:
  22 players + ball. Predicted: the 22 players (the ball is input only). Default filters,
  so every window has 11 + 11 players and the ball on every sample. `phase="auto"`.
- Pipeline: `load_match` → `normalize_match` (home attacks +x in every period: this is the
  "attack-right" normalization; the away team attacks −x) → `extract_preset(m,
  "pred_7s_5hz", split=...)`. Train windows: `split="train"` (1 s stride, overlapping).
  Val/test windows: `split="test"` (7 s stride, no overlap).
- **Scope: in-play windows only.** The `dead_ball` filter removes windows with > 20% of
  frames out of play. Metrica has no `in_play` information, so its windows cannot be
  checked and may contain dead-ball play (threats, §13).
- **Speed filter (pre-registered, revision 3):** a window is excluded from train, val and
  test, for every family and the baselines, if any player moves faster than 15 m/s between
  two consecutive 5 Hz samples (a step > 3 m in 0.2 s). These are tracking errors: no real
  player reaches 15 m/s. Counted in B1 (`results/track_b/b1_window_counts*.csv`): IDSSE 0
  and WCSF 0 windows; Metrica 218 of 7,469 train and 31 of 1,066 test windows (2.9%; peaks
  21–42 m/s). IDSSE peaks at 12.3 m/s, WCSF at 10.2 m/s. After the filter: 25,403 train
  windows (IDSSE 15,509, Metrica 7,251, WCSF 2,643) and 3,648 test windows (2,232, 1,035,
  381). Implemented in `src/trackB/data.py` (`track_b_windows`).
- Coordinates: metres in the data. Continuous absolute inputs and targets are scaled
  isotropically by 1/52.5 on both axes (pitch half-length; all 11 matches are 105 × 68 m).
  The continuous displacement channel (A-disp inputs and targets) is scaled by 1/2.55 m,
  the half-range of the displacement tokens, so it is O(1). In both cases L1 in scaled
  units is proportional to metres. Metrics are always in metres.
- Augmentation: `normalize.random_mirror` (y → −y, p = 0.5, players and ball together) on
  **train only**, before tokenization. Slots are kept, so mirroring swaps the left/right
  meaning of a slot (see threats).

## 2. Folds

Leave-one-match-out over the 11 matches: each match is the test match once. The val match
is **from the same provider when possible**: the next match in sorted order within the
provider, cyclically. WCSF has only one match, so its fold uses an IDSSE val match. Train =
the remaining 9 matches. Built with `splits.leave_one_match_out(val_game=...)`.

| Fold | Test | Val |
|---|---|---|
| 0–6 | IDSSE J03WMX, J03WN1, J03WOH, J03WOY, J03WPY, J03WQQ, J03WR9 | the next IDSSE match (J03WR9 → J03WMX) |
| 7, 8, 9 | Metrica G1, G2, G3 | Metrica G2, G3, G1 |
| 10 | WCSF | IDSSE J03WMX (no second WCSF match) |

The val match is never trained on in its fold. **It is not used for checkpoint selection**
(§7): it is used for learning curves (logged, not used for any decision) and, in fold 1
only, for the LR grid (§7). Fold 0's val match J03WN1 has only 20 windows (red card), so
it is used for learning curves only.

Headline set: folds 0–6 (IDSSE test match: confirmed y sign, jersey-based order). Per
provider: IDSSE 7 folds, Metrica 3, WCSF 1 (n = 1: seed spread only, no CI). Metrica folds
train on only one other Metrica match.

## 3. Shared backbone (identical in every family)

- Scene-Transformer-style grid of 23 agents × 35 frames (10 history + 25 future).
  d_model = 192, 4 layers, 6 heads, FFN 768, dropout 0.1, pre-LN. Each layer = time
  self-attention (within each agent) + agent self-attention (within each frame) + FFN.
- Shared embeddings, added to the representation's embedding: frame index (35), agent slot
  (11 home + 11 away + ball), state (observed / missing / future).
- Shared output trunk: LayerNorm → Linear(d, d) → GELU, then the family's head.
- **Only the input embedding and the final head differ between families.**

### Decoding: one-shot for every family

All families decode **one-shot (non-autoregressive)**: a single forward pass outputs all 25
future frames for all 22 players at once. No family feeds its own predictions back as
input, and nothing is sampled. The decode is deterministic:

- A-abs: the regressed (x, y) per frame.
- A-disp: the 25 regressed per-frame displacements, summed cumulatively from the anchor.
- G*: argmax per axis → cell centre (ablation: expected position).
- D: argmax per axis → bin centre per frame, summed cumulatively from the anchor
  (ablation: expected displacement).

The cumulative sum is a fixed post-processing step on the one-shot output, the same for
A-disp and D.

## 4. Representations

| Family | Input per (agent, frame) | Output per (player, frame) | Loss | Decode |
|---|---|---|---|---|
| **A-abs** (Rep A, continuous) | P(x, y, m) | (x, y) absolute | L1 | direct |
| **A-disp** (continuous control) | P(x, y, m) + Linear(3 → d) of (dx, dy, m_d) | per-frame (dx, dy) | L1 | cumulative sum from the anchor |
| **G0.5, G1, G2, G4** (Rep B, absolute grid) | E_x[bx] + E_y[by] (+ MASK id) | x-bin and y-bin logits | CE(x) + CE(y) | argmax → cell centre; ablation: expected position Σ p · centre per axis |
| **D** (Rep B, per-frame displacement) | P(x, y, m) + E_dx[δx] + E_dy[δy] (+ MASK id) | Δx-bin and Δy-bin logits | CE + CE | argmax → cumulative sum from the anchor; ablation: expected Δ |

P(x, y, m) = Linear(3 → d) of (x / 52.5, y / 52.5, m): the **absolute-position channel**.
It is the same module type with the same inputs in A-abs, A-disp and D.

Primary pairs: **G1 vs A-abs** (absolute frame) and **D vs A-disp** (relative frame).

### Absolute position and masking in A-disp and D (identical for both)

- **Absolute position.** Both families get the absolute position through the same channel
  P(x, y, m) with the same continuous inputs. A-disp and D differ **only** in how the
  displacement is represented (continuous (dx, dy) vs Δ tokens), at the input and at the
  output. Without absolute positions a displacement model cannot see where players are
  relative to each other, which would make it a strawman.
- **Masked or future frame t:** absolute channel x = y = 0, m = 1 (both families).
- **Displacement at frame t** is available only when frames t and t − 1 are both observed
  history frames. Otherwise (frame 0, either frame masked, or a future frame) it is
  represented as missing: A-disp dx = dy = 0, m_d = 1; D the MASK id. No separate START
  token, so frame 0 is treated exactly like a missing displacement in both families.
- The shared state embedding (observed / missing / future) is the same in both.

### Movement-token definition and justification

**(i) Absolute pitch-grid cells.** Square cells of side r ∈ {0.5, 1, 2, 4} m over
x ∈ [−56, 56], y ∈ [−38, 38] (pitch plus a margin) give 224 × 152, 112 × 76, 56 × 38 and
28 × 19 bins. A token is the pair (bx, by), factorized per axis. A joint 2D softmax at
0.5 m would have 34,048 classes, which is infeasible for memory and for parameter parity.
Positions outside the range clip to the edge bins; the clip rate is reported in B1. Input
embeddings are tied to the output classifier (logits = E · h), which keeps parity.
**Pre-specified primary grid: G1** (vocabulary 112 + 76 = 188; expected quantization error
≈ 0.38 m, since a uniform point in a square cell of side r is on average 0.383 · r from the
centre). It sits between 0.5 m (largest vocabulary, close to tracking noise) and the 2 and
4 m grids, whose expected errors (0.77 m, 1.53 m) exceed the constant-velocity ADE at 1 s.
The other resolutions are secondary.

**(ii) Per-frame displacement.** Δ per 0.2 s, bins of 0.1 m over [−2.55, 2.55] m per axis
(51 bins, zero-centred; 2.55 m per 0.2 s = 12.75 m/s). Targets use error-feedback
quantization from the anchor: p̂ₐ = pₐ, δₜ = Q(pₜ − p̂ₜ₋₁), p̂ₜ = p̂ₜ₋₁ + c(δₜ). The
round-trip error then stays ≤ 0.05 m per axis unless a step clips (clip rate reported).
Input Δ tokens: Q(pₜ − pₜ₋₁) when both frames are observed, otherwise MASK.

**Anchor.** tₐ = the player's last observed history frame (9 without masking). The anchor
position is the exact continuous value for both A-disp and D decoding.

**Not included:** learned (k-means) chunk vocabularies. They are outside the agreed scope
and can be proposed after B4.

### Oracle quantization floor and error above the floor

- **Oracle floor** for G0.5, G1, G2, G4 (and D): encode the true test future with the
  family's tokenizer, decode it with the argmax decode rule (cell centre; for D the
  error-feedback cumulative sum), and compute ADE/FDE at 1, 2, 3, 5 s against the truth
  on the same test windows. No model with that decode can do better on average. Floors
  are measured in B1 per match and reported per fold and provider.
- **Error above the floor** = ADE_h(model) − ADE_h(floor), on the same fold and horizon.
  It is reported **alongside** ADE in every results table for the token families (it is
  0 by definition for A-abs and A-disp). It is descriptive: errors do not add exactly, so
  it is not a decomposition, and the expected-position decode can go below the floor.

### Parameter parity

Every family is within 5% of A-abs (a B2 test asserts this). Estimates from the layer
formulas (exact counts come from the B2 code):

| Family | Parameters | vs A-abs |
|---|---|---|
| A-abs | 2,424,578 | — |
| A-disp | 2,425,346 | +0.03% |
| G0.5 | 2,496,376 | +2.96% |
| G1 | 2,460,092 | +1.46% |
| G2 | 2,441,950 | +0.72% |
| G4 | 2,432,879 | +0.34% |
| D | 2,444,262 | +0.81% |

## 5. Missing data

- Applied to the 22 players × 10 history frames only. The ball is never masked, and usable
  windows have no real gaps.
- **Evaluation conditions:** **r0, r10, r25, r50** (each (frame, player) observation masked
  i.i.d. with probability 0, 0.10, 0.25, 0.50) and **drop1s** (each player independently,
  with p = 0.5, loses one contiguous 5-frame = 1 s block, start uniform in 0..5). Every
  player keeps at least one observed frame: if all 10 are masked, one random frame is
  unmasked.
- Masked input: discrete = MASK id; continuous = value 0 plus indicator m = 1 (§4 for the
  displacement channel). The shared state embedding says "missing" for all families.
- **The same masks for all families.** Evaluation masks come from
  `numpy.random.default_rng([eval_seed, fold, window, condition])`. Training masks, data
  order and mirror flips come from the run seed, so they are identical across families for
  a given seed.
- **Decision: train with masking** in all main families. Reason: without masking the MASK
  embedding and the indicator are never trained, so evaluating with masks would be
  meaningless. **Training mask mixture**, drawn per sample:
  - with probability 0.25: **no masking (0%)**;
  - with probability 0.50: i.i.d. masking at a rate drawn from Uniform(0, 0.6);
  - with probability 0.25: drop1s.
  The continuous rate covers all evaluation rates without training only on them.
- **Ablation (P3):** A-abs and G1 trained without masking, evaluated at r0 only, to measure
  what masked training costs on clean data.
- Loss frames: tₐ + 1 … 34 in every family (the same set for every family). Scored
  frames: 10 … 34 only.

## 6. Baselines (5 Hz)

- r0: `common.baselines.constant_velocity` (1 s velocity window) and `stand_still`.
- Masked conditions: a masked constant velocity in `src/trackB`. v is computed from pₐ and
  the latest observed frame ≤ tₐ − 5, otherwise the earliest observed frame < tₐ; with
  only one observation, v = 0. The prediction is extrapolated from tₐ. Stand-still
  repeats pₐ. A unit test checks that both equal the common baselines at r0.

## 7. Training

- AdamW, betas (0.9, 0.98), weight decay 0.01, 1k warm-up steps, cosine decay to 0, batch
  64, gradient clip 1.0. The fold's train windows are pooled and sampled uniformly.
- **Fixed number of steps, no checkpoint selection:** every run trains for exactly S steps
  and is evaluated at its **final** step. S = 20k unless the B2 timing leads to a change,
  which needs approval and then applies to every family alike.
- **LR grid, identical for every family:** lr ∈ {1e-4, 3e-4, 1e-3}, **3 trials per family**
  (one per LR, seed 0), all on **fold 1** (train 9 → val J03WOH, 339 windows; the test
  match J03WN1 is not looked at). Each family takes the LR with the lowest final-step val
  ADE@5s at r0, then that LR is frozen for all its folds and seeds. The fold-1 seed-0 main
  run reuses the grid run when its config hash is identical. If a P2/P3 family is run
  later, it gets the same grid and the same trial count. **Fold 2 (test J03WOH, the grid's
  val match) is pre-registered as tuning-adjacent** (§9).
- Seeds {0, 1, 2}, fixed for python, numpy and torch. Device: MPS with
  `PYTORCH_ENABLE_MPS_FALLBACK=1` (CPU fallback for unsupported ops); CPU if
  `torch.backends.mps.is_available()` is False. MPS kernels are not bitwise
  deterministic, and the results doc will say so.

## 8. Metrics

`metrics.ade_fde_at` at horizons 1, 2, 3, 5 s (5, 10, 15, 25 frames), in metres, for every
condition, decode mode, fold and seed, plus the error above the floor for token families.
Per-window errors are saved. Overall = the unweighted mean of the fold values (each match
has weight 1). Per provider = the mean over that provider's folds. Compare ADE only at
5 Hz: all models and baselines here are at 5 Hz.

## 9. Statistics (the unit is the match)

- Per (family, fold): average over seeds → one fold value. Paired difference per fold:
  Δ_f = token − continuous (same fold, seeds and masks).
- Report the mean ± std over folds, a 95% t-CI (df = n − 1) and an exact two-sided
  Wilcoxon signed-rank p. The seed std within folds is reported separately.
- **Overlapping train windows:** at a 1 s stride, consecutive train windows share 6 of
  their 7 s, so a fold's 19,633–22,914 train windows (after the speed filter) cover only
  about 2,800–3,300 independent 7 s segments (count / 7). No inference is computed over train windows. Test windows do not overlap,
  but they are correlated within a match (and players are correlated within a window), so
  uncertainty is computed over matches (n = 11, or 7 for the headline), never over windows
  or players. Window counts are reported for context only.

### H1 (primary)

Endpoint: ADE@5s at r0, argmax decode, 11 folds. Two comparisons, Holm-corrected,
α = 0.05: **G1 vs A-abs** and **D vs A-disp**. **Headline:** the same two comparisons on the
7 IDSSE-test folds, with the same tests, labelled headline.

- **With and without fold 2 (pre-registered):** H1 and the headline are reported on all
  folds (11 / 7; this is the decision basis for §12) and again without the tuning-adjacent
  fold 2 (10 / 6 folds). If the two disagree on the §12 outcome, the results doc says so.
- **Exploratory:** H1 without fold 1 (J03WN1: 20 test windows, 2.3 min, red card), whose
  fold value is the noisiest while weighing the same as the others.

### Pre-registered secondary hypotheses (separate Holm family, α = 0.05, two-sided)

**H2: resolution trade-off** (requires the P2 grids; if P2 is not run, H2 is reported as
not tested). Per fold, regress the metric on log2(r) over r ∈ {0.5, 1, 2, 4} and test the
fold slopes:
- **H2a:** at 1 s, ADE increases with cell size (slope of ADE@1s > 0): coarse cells lose
  short-horizon precision because their floor dominates.
- **H2b:** at 5 s, the error above the floor decreases with cell size (slope of
  excess@5s < 0): coarser vocabularies are easier to classify.
- Descriptive only (not tested): the resolution with the lowest ADE@5s.

**H3: masking degradation** (P1). Degradation of a family under condition c =
ADE@5s(c) − ADE@5s(r0). For each primary pair and c ∈ {r50, drop1s}, test the per-fold
difference in degradation, token − continuous (4 tests):
- **H3:** token families degrade less than their continuous counterparts (difference < 0).
- Descriptive only: degradation curves over r0, r10, r25, r50 for every family and
  the baselines.

Family size: 6 tests if P2 runs, otherwise 4 (fixed once P2 is decided after B2, before any
model result exists). Each hypothesis is **supported** if Holm-significant in the
predicted direction, **contradicted** if Holm-significant in the opposite direction, and
**not supported** otherwise.

Everything else (other horizons, FDE, providers, decodes, ablations, the phase check) is
**exploratory**: estimates with unadjusted CIs, labelled as such.

## 10. WCSF phase check (descriptive; does not change the main analysis)

(a) Fold 10 (WCSF test), in P1: evaluate its A-abs and G1 models (3 seeds) and the
baselines on the WCSF windows at phase 0 and at `"auto"`, with no retraining. (b) Fold 0
(J03WMX test), in P3: retrain A-abs and G1 with the WCSF train windows at phase 0 (3 seeds,
6 runs) and compare with the `"auto"` runs.

## 11. Compute budget (hours filled in at B2 from measured steps/s)

| Priority | Runs | Decision |
|---|---|---|
| LR grid (fold 1): 4 P1 families × 3 LRs | 12 (4 reused as fold-1 seed-0 runs) | with P1 |
| **P1:** A-abs, A-disp, G1, D × 11 folds × 3 seeds | 132 | planned first |
| P2: G0.5, G2, G4 × 11 × 3, plus their LR grid 9 | 99 + 9 | after B2 timing |
| P3: no-mask ablation (A-abs, G1) × 11 × 3 = 66; WCSF retrain 6 | 72 | after B2 timing |

P1 needs 132 + 8 = 140 trainings. Hours ≈ trainings × S / (steps/s) / 3600 +
evaluation. If P1 is too slow, B2 proposes cuts, none applied without approval: fewer
steps (same for all families) → d_model 128 (re-check parity) → 2 seeds.

## 12. Success and failure criteria (stated in advance)

Practical margin M = 0.10 m on ADE@5s. For each H1 comparison:

- **Tokens better:** Holm-significant Δ < 0 **and** mean Δ ≤ −M.
- **Tokens worse:** Holm-significant Δ > 0. "Tokens lose everywhere" is a valid result.
- **Equivalent:** the 95% CI lies inside [−M, +M].
- **Inconclusive:** anything else.
- H2 and H3: supported / contradicted / not supported (§9).
- **Validity of the experiment** (not of tokens): the tiny-overfit tests pass, and A-abs
  and G1 beat constant velocity on mean ADE@5s at r0. If a primary model does not, that
  comparison is reported as "not interpretable (undertrained)", not as a result about
  representations.

## 13. Threats to validity

- **Provider differences:** native 25 Hz vs 10 Hz, different tracking systems. Metrica's
  `in_play` is unknown, so dead-ball windows stay in its data (easier for stand-still),
  although the scope is in-play windows. Metrica also has tracking glitches: 2.9% of its
  windows are removed by the speed filter, and glitches below 15 m/s remain.
- **Guessed player order** in Metrica G1/G2, WCSF and the Metrica G3 outfield: slot
  embeddings are noisy, and a slot is not a stable identity across windows.
- **WCSF y sign unconfirmed:** mirror augmentation makes the models roughly symmetric in
  y, which limits the effect but does not remove it. Fold 10 results are flagged.
- **Small data:** 11 matches, a single WCSF match, n = 11 folds (7 for the headline), so
  power is low; effect sizes are the main output.
- IDSSE |x| capped at 55.5 m in 6 of 7 matches; the J03WN1 red card leaves few windows.
- Fold 10 validates on an IDSSE match (only for learning curves); Metrica folds train on a
  single other Metrica match; fold 2 is tuning-adjacent (its test match was the LR grid's
  val match); fold 1 has only 20 test windows.
- Fixed steps without checkpoint selection can leave some runs under- or over-trained; the
  same S for every family keeps the comparison fair, and learning curves are reported.
- MPS non-determinism; mirroring swaps left/right slot semantics.

## 14. Outputs of later gates

Code in `src/trackB/` (data and folds, tokenize, masking, masked baselines, model, train,
eval); tests in `tests/test_trackB_*.py`; scripts in `scripts/trackB_*.py`. Runs and
caches go to `runs/` (gitignored); a small summary CSV and plots are committed under
`results/track_b/`; `docs/track_b_results.md` comes at B4.
