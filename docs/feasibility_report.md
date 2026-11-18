# Feasibility audit of the standardized corpus

**Date:** 2026-11-18 · **Branch:** `analysis/feasibility` (from `main` @ `6e5d30d`) · **Scope:** read-only analysis of the
11 standardized matches in `data/standardized/` (IDSSE ×7, Metrica ×3, WCSF Groningen ×1). No DataStadium files, no
`data/raw/` reads (apart from listing file names in the Metrica archive and the WCSF raw folder and archive, for E7),
nothing written under `data/`, no clips,
captions, serializers, tokenizers or models built.

**Evidence:** every number below is printed by one of these scripts (run with `.venv/bin/python`, each takes ≤ 15 s):

| Script | Step |
|---|---|
| [`scripts/analysis/inventory.py`](../scripts/analysis/inventory.py) | 1. Corpus inventory |
| [`scripts/analysis/clip_budget.py`](../scripts/analysis/clip_budget.py) | 2. Clip budget, token estimate, split |
| [`scripts/analysis/captions.py`](../scripts/analysis/captions.py) | 3. Caption descriptors and draft labels |
| [`scripts/analysis/representation.py`](../scripts/analysis/representation.py) | 4. Representation blockers |
| [`scripts/analysis/viewer_sizes.py`](../scripts/analysis/viewer_sizes.py) | 5. File sizes, load cost |
| [`scripts/analysis/cv_baseline.py`](../scripts/analysis/cv_baseline.py) | 6. Constant-velocity baseline |
| [`scripts/analysis/sharing_check.py`](../scripts/analysis/sharing_check.py) | 7. Sharing readiness, license files, installed tokenizers, WCSF frame parity |

Shared read helpers are in `scripts/analysis/_common.py`. Setting `FEAS_OUT=<dir>` also writes the result tables as CSV.

> **Phase note.** `PROJECT_PLAN.md` puts the project in Weeks 1–2 (data). It lists train/test splits, resampling and
> playing-direction normalization as out of scope, and `CLAUDE.md` forbids code for them. This audit only *counts* what
> those steps would yield. Building any of it needs the phase to change (see Decisions).

---

## 1. Verdict

| Capability | Verdict | Evidence |
|---|---|---|
| Cut matches into short clips | **POSSIBLE** | All 11 matches have both periods, a regular frame grid with 0 missing frames, and 1/2.5/5 Hz are exact integer strides at 25 Hz and at 10 Hz (E2.1). 888 usable 20 s clips without overlap, 1,767 with 50% overlap (E2.2) |
| Match-level train/val/test split | **POSSIBLE WITH CAVEATS** | The 8/1/2 split gives 606 / 88 / 194 clips (20 s, no overlap). Val has 1 match, and 14 of its 32 players and 1 of its 2 teams also appear in train (Düsseldorf). Metrica is 79 of 194 test clips (41%) but 115 of 606 train clips (19%) (E2.4) |
| Auto captions from tracking + events | **POSSIBLE WITH CAVEATS** | The geometric descriptors (halfway crossings, thirds, speed, length/width, pressing proxy) are computable for all 11 matches. Per-frame possession is missing for Metrica; the event proxy agrees poorly with true possession on IDSSE (Pearson r = 0.494). WCSF has no events, so no shot labels. Labels are sparse or not discriminative: shot in 35 of 596 usable IDSSE clips; "dominating" (≥ 70%) catches 420 of 596 (E3) |
| Text serialization of clips | **POSSIBLE WITH CAVEATS** | 142 pre-tokenizer pieces per frame (a lower bound for cl100k-style BPE), so 7,100 per 20 s clip at 2.5 Hz. No tokenizer is installed, so the provider's real count is unverified. Rounding to 1 m adds 0.382 m mean error, about the constant-velocity error at 1 s (0.37 m) (E2.3, E6). Player order has no shared role labels: jerseys only in IDSSE, positions only in IDSSE and Metrica G3 (E4) |
| Hosted LLM fine-tuning on this corpus | **NOT POSSIBLE** as specified (license); otherwise undetermined | Uploading Metrica (no license; "do not redistribute") or WCSF (internal-only) to a third-party service is redistribution. IDSSE only: 770 train clips, 5.47 M pieces (recommended config). Whether that is enough, and what it costs, depends on a provider not yet chosen. Example-length limits, tokenizer and price cannot be checked from the repo (E2.5) |
| Match viewer | **POSSIBLE WITH CAVEATS** | Pitch size, team assignment, timestamps, `frame` and attack direction are present for all 11. Jersey numbers exist only for IDSSE. There is no single `load_game()` function (`plot_frame.py` loads inline). Largest file 22.84 MB, none over 100 MB, 265.9 MB in total. One IDSSE match takes 501 MB in pandas memory (E5) |
| Baselines and evaluation (ADE/FDE) | **POSSIBLE** | Constant velocity on J03WMX: players ADE 0.37 / 0.92 / 3.21 / 7.94 m at 1/2/5/10 s. It is worse than constant position at 10 s (7.17 m). numpy only (E6) |
| Share data with teammates | **POSSIBLE WITH CAVEATS** (IDSSE only) | IDSSE is CC BY 4.0 with attribution. The Metrica archive has no LICENSE file (only `README.md`). WCSF is internal-only. `scripts/check_no_data.py` does **not** exist; only `.gitignore` guards against committing data (E7) |

## 2. Recommended clip configuration

**20 s clips, 2.5 Hz, positions rounded to 1 m, 50% overlap in train only, no overlap in val/test**, and the exclusion rules of E2.2.

| | Clips | Pre-token pieces (lower bound) |
|---|---|---|
| Per clip (50 frames × 142) | — | 7,100 (≈ 11,044 characters) |
| Train, all 8 train matches (50% overlap) | 1,205 | 8.56 M |
| Val (no overlap) | 88 | 0.62 M |
| Test (no overlap) | 194 | 1.38 M |
| Train, IDSSE only (50% overlap) | 770 | 5.47 M |
| Test, IDSSE only | 115 | 0.82 M |

Why: 20 s is long enough for 3+ possession changes or halfway crossings (90th percentile = 4 changes and 3 crossings
on IDSSE, E3). 10 s clips would leave the "back and forth" label nearly empty. 30 s halves the clip count (468 vs 888,
no overlap). 2.5 Hz keeps a clip at 7,100 pieces, half of 5 Hz (14,200). It is an exact stride (10 frames at 25 Hz,
4 at 10 Hz). On WCSF, choosing the phase per period puts 2.5 Hz samples on the source's original (`measured`) rows:
all of them in P1 (even frames) and 95.1% in P2 (odd frames; see E2.1). 1 m rounding keeps every coordinate at ≤ 3 digits. Finer rounding (0.1 m) would add a
decimal point and a digit piece to every number. Overlap only in train avoids near-duplicate clips in evaluation.

## 3. Top 5 risks (ranked)

1. **License blocks the hosted route for 4 of 11 matches.** Fine-tuning a hosted model means uploading the data to a
   third party. Metrica has no license file and is treated as do-not-redistribute. WCSF is internal-only. With IDSSE
   only, train is 770 clips from 5 matches, 4 of them Düsseldorf home games.
2. **The corpus is tiny for a generative model of 23 interacting objects.** There are 888 usable 20 s clips (4.9 h of
   play) in total, and 596 from IDSSE. Each IDSSE match has 45.6–56.9 in-play minutes. Whether a fine-tuned LLM learns
   plausible physics from about 5–9 M pieces of numbers is untested. The constant-velocity rule already gets 0.37 m at
   1 s, so short-horizon numbers will look good even for a weak model.
3. **Caption labels are weak and imbalanced.** Shots appear in 35 of 596 IDSSE clips and 6 of 194 Metrica clips: 164
   and 68 shot events exist in total, but most are followed by dead ball, which the 20% rule excludes. Goals: 1 clip.
   "Back and forth" covers 29 of 596 IDSSE clips. "Dominating" at ≥ 70% covers 70% of clips. Metrica has no possession,
   and its event proxy is unreliable (it finds 20 IDSSE clips with ≥ 3 changes where frame possession finds 168). WCSF
   has no events.
4. **The exclusion rules remove most of the data, and the counts depend on choices not yet made.** Of 3,147 windows
   (20 s, no overlap), dead ball > 20% hits 1,421, anomaly overlap 993 and ball missing 638 (all Metrica). The two
   red-card matches lose 92.5% (J03WN1) and 37.2% (J03WQQ) of frames to < 22 players; J03WN1 keeps 5 clips. Metrica's
   dead-ball state is unknown (`in_play` null), so its clips are filtered only by ball presence, which is not verified
   to mean "in play".
5. **Representation choices have no ground truth in 4 of 11 matches.** There are no jersey numbers or positions in
   Metrica G1/G2 or WCSF, so player order must be heuristic. WCSF's global y sign is unconfirmed, so left/right labels
   ("down the left wing") could be mirrored for that match. Half of WCSF rows are source-interpolated, and its
   possession is carried forward over dead ball.

## 4. Decisions needed from you

1. **Phase and plan.** This pipeline (clips → captions → text → hosted LLM) differs from `PROJECT_PLAN.md` (Week 3:
   K-means movement tokens; Week 4: token model vs continuous baseline). Should the plan change, and when may split,
   resampling and direction-normalization code be written? `CLAUDE.md` currently forbids it.
2. **Which data may leave the machine.** Is the hosted route IDSSE-only (recommended), or will someone confirm the
   Metrica and WCSF licenses first?
3. **Provider and model.** This fixes the tokenizer (my counts are a lower bound for cl100k-style BPE only), the
   per-example length limit, and the cost. None of these can be determined from the repo.
4. **Exclusion rules.** Allow 21-player clips (J03WN1 rises from 5 to 68 usable, J03WQQ from 90 to 115)? Keep the
   anomaly rule (it removes 993 windows; ignoring it adds only 0–21 per match, because most overlap with dead ball)?
   Use Metrica at all, given that its dead-ball state is unknown?
5. **Split.** Accept test = J03WMX + Metrica G3, val = J03WOH, train = the other 8? Val shares the Düsseldorf team and
   14 players with train. Test shares none.
6. **Caption vocabulary.** Thresholds for "dominating" (≥ 70% fits 70% of clips; the 75th percentile is 0.97–1.00 in every
   dataset, so even ≥ 90% would still fit at least a quarter), the definition of "slow build-up" (mine is a draft), and
   whether to drop possession-based labels for Metrica.
7. **Player order and orientation.** Order players by role (only available for IDSSE and Metrica G3), by mean position
   (heuristic), or by jersey (IDSSE only)? Normalize so the home team always attacks +x? Flipping x is safe in all 11
   matches. Flipping y for WCSF relies on an unconfirmed sign.

---

## Evidence

### E1. Corpus inventory (`inventory.py`)

Frames = regular grid at the native rate. In every match it equals the number of distinct tracking frames, so 0 frames
are missing. "Subs" = players whose first tracking row is after P1 frame 0. In every match this equals the number with
`starting = false` in `players.csv`.

| game_id | Dataset | fps | Frames | Min | In-play min | Ball on frames | Ball z | Events | Poss. spells | quality_flag | Jumps | Frozen | Frames < 22 | Subs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idsse_DFL-MAT-J03WMX | IDSSE | 25 | 145,967 | 97.3 | 56.9 | 100% | 100% | 1,715 | 502 | 100% measured | 0 | 321 | 0 | 10 |
| idsse_DFL-MAT-J03WN1 | IDSSE | 25 | 141,561 | 94.4 | 45.6 | 100% | 100% | 1,363 | 469 | 100% measured | 0 | 487 | 130,945 (92.5%) | 7 |
| idsse_DFL-MAT-J03WOH | IDSSE | 25 | 137,214 | 91.5 | 48.0 | 100% | 100% | 1,389 | 368 | 100% measured | 87 | 368 | 0 | 10 |
| idsse_DFL-MAT-J03WOY | IDSSE | 25 | 142,536 | 95.0 | 50.9 | 100% | 100% | 1,489 | 418 | 100% measured | 75 | 356 | 0 | 10 |
| idsse_DFL-MAT-J03WPY | IDSSE | 25 | 146,211 | 97.5 | 54.3 | 100% | 100% | 1,504 | 392 | 100% measured | 97 | 567 | 0 | 9 |
| idsse_DFL-MAT-J03WQQ | IDSSE | 25 | 142,345 | 94.9 | 56.2 | 100% | 100% | 1,586 | 364 | 100% measured | 86 | 225 | 52,989 (37.2%) | 9 |
| idsse_DFL-MAT-J03WR9 | IDSSE | 25 | 146,810 | 97.9 | 56.9 | 100% | 100% | 1,452 | 348 | 100% measured | 90 | 388 | 0 | 9 |
| metrica_sample_game_1 | Metrica | 25 | 145,006 | 96.7 | *58.8 (proxy)* | 60.9% | 0% | 1,745 | — | empty | 20 | 122 | 0 (6 frames > 22) | 6 |
| metrica_sample_game_2 | Metrica | 25 | 141,156 | 94.1 | *55.5 (proxy)* | 59.0% | 0% | 1,935 | — | empty | 75 | 58 | 0 (4 frames > 22) | 4 |
| metrica_sample_game_3 | Metrica | 25 | 143,761 | 95.8 | *65.0 (proxy)* | 67.8% | 0% | 3,620 | — | empty | 2 | 18 | 0 | 13 |
| wcsf_groningen_match1 | WCSF | 10 | 57,374 | 95.6 | 51.0 | 100% | 0% | none | 391 (derived, carried forward) | 50% measured / 50% interpolated | 0 | 132 | 0 | 5 |

- **Periods:** 1 and 2 in every match. **Pitch:** 105 × 68 m in every `metadata.json`.
- **In-play minutes:** `ball.in_play == true` frames ÷ fps. Metrica's `in_play` is null on 100% of rows, so its figure
  is a **proxy**: ball-tracked frames ÷ fps. Whether the ball is untracked exactly when it is dead is **not verified**.
- **Possession:** IDSSE and WCSF have `possession_team_id` on 100% of ball rows. Metrica has none.
- **Red cards:** J03WN1 and J03WQQ each have 1 red-card event. Players leaving early exceed players entering by 1 in
  each (8 vs 7, 10 vs 9).
- **License / tier and y-axis** (from `docs/datasets/*.md`):
  IDSSE: Tier 1, CC BY 4.0 (cite Bassek et al. 2025); y verified independently (throw-in `Side`), `tests/test_idsse_y_axis.py`.
  Metrica: tier not assigned, **license unconfirmed** (none stated; do not redistribute); y verified (Game 3 position labels,
  substitutes' touchline, event-to-player distance), `tests/test_metrica_y_axis.py`.
  WCSF: Tier 2, **internal-only** (no LICENSE file; the owner says MIT in issue #5); **global y sign unconfirmed** (relative
  handedness proven), `tests/test_wcsf_groningen_y_axis.py`.

| Totals | Matches | Frames | Minutes | In-play min | Events | Jumps | Frozen | Frames < 22 | Subs |
|---|---|---|---|---|---|---|---|---|---|
| All 11 | 11 | 1,489,941 | 1,050.7 | 599.1 (179.3 of it Metrica proxy) | 17,798 | 532 | 3,042 | 183,934 | 92 |
| Clearly licensed (IDSSE) | 7 | 1,002,644 | 668.4 | 368.8 | 10,498 | 435 | 2,712 | 183,934 | 64 |

### E2. Clip budget (`clip_budget.py`)

#### E2.1 Sampling rates

| Native | 1 Hz | 2.5 Hz | 5 Hz |
|---|---|---|---|
| 25 Hz | stride 25, exact | stride 10, exact | stride 5, exact |
| 10 Hz | stride 10, exact | stride 4, exact | stride 2, exact |

All six combinations are exact, so no substitute rate is needed. WCSF (`sharing_check.py`): in P1, all 308,154
`measured` rows are on even frame indices. In P2, 307,198 of 322,960 (95.1%) are on odd frames and 15,762 are on even
frames. The cause of those P2 exceptions was not investigated. So sampling with an even stride (all three rates) hits
only original rows in P1 if it starts on an even frame. In P2 no single phase does that for every row; starting on an
odd frame comes closest (95.1%).

#### E2.2 Usable clips

Windows lie on each match's continuous timeline (P1 then P2) and start at frame 0. The step is the full length (no
overlap) or half of it (50%). A window is **usable** if none of these flags is set. Flags are evaluated on every native
frame in the window, so **clip counts do not depend on the sampling rate**:

| Flag | Definition |
|---|---|
| boundary | spans two periods |
| dead_ball | > 20% of frames have `in_play == false`. Not evaluable for Metrica (null): not applied there, and counted as "dead-ball unknown" |
| lt22 | any frame with < 22 tracked players |
| sub | the on-pitch roster changes inside the window (a player's first or last row that is not at a period edge; includes sendings-off) |
| anomaly | any frame inside an `anomalies.csv` interval (any player) |
| ball_miss | any frame without a ball row |

Usable clips:

| Clip | Overlap | IDSSE | Metrica | WCSF | All 11 |
|---|---|---|---|---|---|
| 10 s | none | 1,444 | 645 | 245 | 2,334 |
| 10 s | 50% | 2,890 | 1,289 | 494 | 4,673 |
| 20 s | none | 596 | 194 | 98 | 888 |
| 20 s | 50% | 1,168 | 398 | 201 | 1,767 |
| 30 s | none | 325 | 92 | 51 | 468 |
| 30 s | 50% | 641 | 174 | 104 | 919 |

Exclusions, all 11 matches. Flags overlap, so they don't sum:

| Clip | Overlap | Windows | Usable | boundary | dead_ball | lt22 | sub | anomaly | ball_miss | dead-ball unknown (Metrica) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 s | none | 6,299 | 2,334 | 11 | 2,529 | 736 | 74 | 1,437 | 1,020 | 1,719 |
| 10 s | 50% | 12,592 | 4,673 | 22 | 5,037 | 1,472 | 145 | 2,842 | 2,044 | 3,436 |
| 20 s | none | 3,147 | 888 | 11 | 1,421 | 368 | 68 | 993 | 638 | 859 |
| 20 s | 50% | 6,288 | 1,767 | 22 | 2,852 | 736 | 135 | 1,992 | 1,263 | 1,716 |
| 30 s | none | 2,095 | 468 | 11 | 1,032 | 244 | 64 | 825 | 465 | 572 |
| 30 s | 50% | 4,186 | 919 | 22 | 2,073 | 490 | 123 | 1,637 | 939 | 1,142 |

Per match (20 s, no overlap): usable count, and the count if one flag were ignored. This shows which rule binds:

| game_id | Usable | w/o dead_ball | w/o lt22 | w/o anomaly | w/o ball_miss |
|---|---|---|---|---|---|
| J03WMX | 115 | 193 | 115 | 122 | 115 |
| J03WN1 | 5 | 12 | 68 | 5 | 5 |
| J03WOH | 88 | 160 | 88 | 95 | 88 |
| J03WOY | 94 | 172 | 94 | 99 | 94 |
| J03WPY | 90 | 167 | 90 | 111 | 90 |
| J03WQQ | 90 | 125 | 115 | 96 | 90 |
| J03WR9 | 114 | 174 | 114 | 131 | 114 |
| Metrica G1 | 54 | 54 | 54 | 70 | 206 |
| Metrica G2 | 61 | 61 | 61 | 65 | 241 |
| Metrica G3 | 79 | 79 | 79 | 84 | 260 |
| WCSF | 98 | 227 | 98 | 99 | 98 |

(Ignoring `boundary` or `sub` changes at most 1 clip per match.)

#### E2.3 Text size

No tokenizer library is installed in `.venv` (no tiktoken, tokenizers, transformers or sentencepiece), so tokens were
**not** counted with a real tokenizer. Method: count the pieces from the **cl100k_base pre-tokenizer regex** (ASCII
form, in `clip_budget.py`). BPE never merges across these pieces, so this is an **exact lower bound for cl100k/o200k-style
tokenizers**. Every piece is a short ASCII string, so the true count is probably close, but that is not verified. It does
not apply to tokenizers that are not public (e.g. Claude's).

Format: one line per frame, a time marker, home players H1–H11, away players A1–A11 (slots ordered by `player_id`,
for counting only) and ball B, metres rounded to 1 m. The exact example counted (first sampled frame of J03WMX):

```text
t0.0 H1:40,-5 H2:-2,0 H3:38,13 H4:50,2 H5:17,-3 H6:44,-1 H7:13,-19 H8:14,-13 H9:36,5 H10:27,11 H11:38,9 A1:38,-10 A2:32,7 A3:-32,1 A4:9,-6 A5:37,14 A6:4,-18 A7:42,-4 A8:-2,-7 A9:0,4 A10:13,14 A11:35,-1 B:37,13
```

This line is 142 pieces (`'t','0','.','0',' H','1',':','40',',-','5',…`) and 210 characters including the newline.
The minus sign merges into the punctuation piece and every number is ≤ 3 digits, so **every** frame line in this format
(clips under 100 s) is exactly 142 pieces. 400 sampled frames per match confirm 142.0 in all 11, with a mean of 220.9 characters.

| Clip | Rate | Frames | Pieces/clip | Total, all 11 (none / 50%) | Total, IDSSE (none / 50%) |
|---|---|---|---|---|---|
| 10 s | 1 Hz | 10 | 1,420 | 3.31 M / 6.64 M | 2.05 M / 4.10 M |
| 10 s | 2.5 Hz | 25 | 3,550 | 8.29 M / 16.59 M | 5.13 M / 10.26 M |
| 10 s | 5 Hz | 50 | 7,100 | 16.57 M / 33.18 M | 10.25 M / 20.52 M |
| 20 s | 1 Hz | 20 | 2,840 | 2.52 M / 5.02 M | 1.69 M / 3.32 M |
| 20 s | 2.5 Hz | 50 | 7,100 | 6.30 M / 12.55 M | 4.23 M / 8.29 M |
| 20 s | 5 Hz | 100 | 14,200 | 12.61 M / 25.09 M | 8.46 M / 16.59 M |
| 30 s | 1 Hz | 30 | 4,260 | 1.99 M / 3.91 M | 1.38 M / 2.73 M |
| 30 s | 2.5 Hz | 75 | 10,650 | 4.98 M / 9.79 M | 3.46 M / 6.83 M |
| 30 s | 5 Hz | 150 | 21,300 | 9.97 M / 19.57 M | 6.92 M / 13.65 M |

Captions and prompts are not included.

#### E2.4 Leave-matches-out split (8/1/2)

| Split | Matches |
|---|---|
| test | idsse_DFL-MAT-J03WMX (Köln–Bayern), metrica_sample_game_3 |
| val | idsse_DFL-MAT-J03WOH (Düsseldorf–Regensburg) |
| train | the other 4 IDSSE, Metrica G1 + G2, WCSF |

Why: test keeps both licensed-or-public datasets with events (IDSSE + Metrica), avoids the two red-card matches, and
its IDSSE match shares **0 of 32 players and 0 of 2 teams** with train. Val has **14 of 32 players and 1 of 2 teams**
in train (Düsseldorf). That can't be avoided: 5 of 7 IDSSE matches are Düsseldorf home games, and putting a non-Düsseldorf
match in val would leave the red-card match J03WN1 as the only other option. Whether Metrica G1/G2 share teams with G3
cannot be determined (anonymized).

| Clips | Train (IDSSE / Metrica / WCSF) | Val (IDSSE) | Test (IDSSE / Metrica) |
|---|---|---|---|
| 20 s, none | 606 (393 / 115 / 98) | 88 | 194 (115 / 79) |
| 20 s, 50% | 1,205 (770 / 234 / 201) | 175 | 387 (223 / 164) |
| 10 s, none | 1,584 (947 / 392 / 245) | 222 | 528 (275 / 253) |
| 30 s, none | 317 (212 / 54 / 51) | 50 | 101 (63 / 38) |

**Imbalance:** Metrica is 41% of test clips (79 of 194) but 19% of train (115 of 606). WCSF is in train only. Val is a
single IDSSE match. Results on test will mix two datasets of different, partly unknown quality.

#### E2.5 Hosted fine-tuning

No hosted provider, model, example-length limit or price is recorded in the repo, so feasibility beyond the license
question can't be determined. What can be stated: one recommended clip is ≥ 7,100 pieces plus caption. Train data is
1,205 clips (8.56 M pieces) for all 8 train matches, or 770 clips (5.47 M) for IDSSE only.

### E3. Caption feasibility (`captions.py`)

These are computed on the **usable 20 s clips without overlap** (IDSSE 596, Metrica 194, WCSF 98). The definitions are
in the script docstring. Inputs:

| Descriptor | IDSSE (7) | Metrica (3) | WCSF (1) |
|---|---|---|---|
| Possession changes (per frame) | yes | **no** (no possession in data) | yes, carried forward over dead ball |
| Possession changes, event proxy | yes | yes | **no** (no events) |
| Halfway crossings, thirds, one-half share | yes | yes | yes (thirds and halves trust the metadata direction; y sign not used) |
| Team speed, length/width | yes | yes | yes |
| Pressing proxy | yes | yes (1 Metrica G1 clip had no frame with a player ≤ 3 m from the ball) | yes |
| Shot / on target / goal | yes | yes | **no** |

Distributions (min / p25 / p50 / p75 / p90 / max):

| Descriptor | IDSSE | Metrica | WCSF |
|---|---|---|---|
| Possession changes | 0 / 0 / 1 / 3 / 4 / 10 | n/a | 0 / 1 / 1 / 2.75 / 4 / 8 |
| Possession changes, event proxy | 0 / 0 / 0 / 1 / 2 / 5 | 0 / 0 / 1 / 1 / 2 / 5 | n/a |
| Halfway crossings | 0 / 0 / 1 / 2 / 3 / 6 | 0 / 1 / 1 / 2 / 3 / 6 | 0 / 0 / 1 / 2 / 3 / 5 |
| Ball share in home attacking third | 0 / 0 / 0.16 / 0.50 / 0.77 / 1 | 0 / 0 / 0.04 / 0.35 / 0.67 / 1 | 0 / 0 / 0.24 / 0.51 / 0.76 / 1 |
| Ball share in away attacking third | 0 / 0 / 0.17 / 0.44 / 0.68 / 1 | 0 / 0 / 0.05 / 0.32 / 0.60 / 1 | 0 / 0 / 0.08 / 0.33 / 0.60 / 1 |
| Max ball share in one half | 0.50 / 0.66 / 0.84 / 1 / 1 / 1 | 0.50 / 0.62 / 0.80 / 0.97 / 1 / 1 | 0.51 / 0.65 / 0.82 / 0.99 / 1 / 1 |
| Mean team speed, home (m/s) | 0.80 / 2.00 / 2.31 / 2.65 / 2.98 / 4.12 | 0.34 / 1.90 / 2.15 / 2.40 / 2.76 / 3.45 | 1.56 / 2.00 / 2.32 / 2.66 / 2.98 / 4.26 |
| Mean team speed, away (m/s) | 1.11 / 2.00 / 2.29 / 2.63 / 3.00 / 4.04 | 0.67 / 1.89 / 2.15 / 2.39 / 2.79 / 3.46 | 1.48 / 2.01 / 2.31 / 2.70 / 3.07 / 4.52 |
| Team length, home (m) | 22.80 / 31.62 / 35.20 / 38.53 / 41.89 / 51.64 | 17.54 / 30.16 / 33.02 / 36.73 / 40.02 / 54.47 | 16.85 / 33.17 / 36.11 / 39.28 / 42.62 / 51.68 |
| Team length, away (m) | 12.17 / 30.14 / 34.27 / 38.59 / 41.18 / 50.31 | 9.18 / 27.75 / 31.80 / 35.15 / 39.48 / 48.28 | 15.27 / 30.68 / 35.02 / 37.56 / 39.66 / 46.38 |
| Team width, home (m) | 23.08 / 37.09 / 42.29 / 52.55 / 61.92 / 66.69 | 26.40 / 36.35 / 41.34 / 52.60 / 56.47 / 63.90 | 21.60 / 37.60 / 41.52 / 49.64 / 54.33 / 61.49 |
| Team width, away (m) | 23.71 / 37.52 / 41.67 / 47.37 / 54.95 / 63.52 | 27.88 / 37.61 / 42.03 / 52.75 / 58.09 / 65.49 | 26.14 / 35.36 / 38.83 / 42.10 / 47.82 / 57.33 |
| Carrier to nearest opponent (m) | 1.22 / 3.73 / 5.38 / 8.30 / 11.74 / 22.44 | 1.57 / 4.20 / 5.34 / 6.70 / 8.86 / 35.82 | 1.52 / 3.42 / 4.56 / 7.23 / 8.65 / 16.87 |

Length and width exclude a goalkeeper picked by heuristic: the player deepest towards his own goal on average in the
clip. Checked against the labelled GK (`TW` / `Goalkeeper`), it picks the labelled GK in 100% of team-clips in 6 IDSSE
matches and Metrica G3, and in 99.44% in J03WQQ. Speeds come from 1 s displacements, not from the source `speed`
column, which Metrica lacks.

**Draft labels: qualifying clips / evaluable clips**

| Label | IDSSE | Metrica | WCSF |
|---|---|---|---|
| Back and forth (≥ 3 poss. changes and ≥ 3 crossings) | 29 / 596 | not computable (0 / 0) | 3 / 98 |
| ↳ with the event-proxy possession | 5 / 596 | 2 / 194 | not computable |
| One team dominating (≥ 70% ball time in one half) | 420 / 596 | 124 / 194 | 66 / 98 |
| Slow build-up (**my draft**: 0 poss. changes, possessing team's speed < corpus median 2.260 m/s, ball net advance < 10 m) | 67 / 596 | not computable | 8 / 98 |
| Shot on goal (on target) | 17 / 596 | 4 / 194 | not computable |
| Any shot | 35 / 596 | 6 / 194 | not computable |
| Goal | 1 / 596 | 0 / 194 | not computable |

**Not computable:**
- WCSF: shot, shot on target, goal, and anything else event-based (no `events.csv`).
- Metrica: per-frame possession, so "back and forth" and "slow build-up" as defined. The event proxy is a poor
  substitute. On IDSSE it correlates with frame possession at Pearson 0.494 / Spearman 0.533, averages 0.61 vs 1.81
  changes per clip, and finds 20 clips with ≥ 3 changes vs 168 (19 in both).
- Shots: of 164 IDSSE and 68 Metrica shot events, only 35 and 6 fall in usable clips. A shot is usually followed by dead
  ball, which the 20% rule excludes.

**WCSF carried-forward possession.** Over the whole match, 0 of WCSF's 389 possession changes happen during dead ball
and 82 happen exactly at the dead → live transition. In IDSSE, 58–92 changes per match happen during dead ball and
0–2 at the transition. So in WCSF, every change of possession over a stoppage is moved to the restart frame. Change
*counts* within a clip are unaffected unless the clip boundary falls inside the stoppage. *Timing* is shifted by the
length of the stoppage. Usable clips contain ≤ 20% dead ball (≤ 4 s), so the effect on clip labels is small but not zero.

### E4. Representation blockers (`representation.py`)

**(a) Player identity and order**

- IDs are stable within a match: no player has rows for two teams, and no player has a gap inside a period (0 re-entries
  in all 11 matches).
- `id_scope`: `global` for IDSSE, `game` for Metrica and WCSF.
- Jersey numbers: 100% of IDSSE players, 0% in all Metrica matches and WCSF.
- Position: 100% in IDSSE and Metrica G3; 0% in Metrica G1, G2 and WCSF.
- `starting` is known for 100% of players everywhere.
- Goalkeepers are labelled in IDSSE (2 per match, `TW`) and Metrica G3 (`Goalkeeper`). Elsewhere only the heuristic from
  E3 identifies them; it is validated at ≥ 99.44% where labels exist.
- IDSSE's 2. Bundesliga matches have 75–97 position jumps each (position resets or identity swaps, per
  `docs/datasets/idsse.md`), so an ID can briefly sit on the wrong body.

**(b) Attack direction:** `home_attacks_positive_x` is set for both periods in all 11 matches. The data agree in every
period of all 11 matches (home mean x < away mean x exactly when home attacks +x). Clips can be normalized by flipping x
(and y, to keep handedness). For WCSF the y flip is consistent, but the absolute left/right meaning rests on the
unconfirmed y sign.

**(c) Pitch and frame:** every match is 105 × 68 m in metadata, centred origin, metres. Metrica's 105 × 68 is the size
the source states for normalized coordinates. Whether IDSSE's real stadiums differ is not recorded beyond metadata.

**(d) Fewer than 11:** only the two red-card matches. J03WN1 has 130,945 frames (92.5%) and J03WQQ 52,989 (37.2%) with
one team at 10. That is 183,934 frames in total, and they make up all 368 `lt22` exclusions among 20 s windows. The other
9 matches have 0 such frames.

**(e) Ranges**

- Players: x from −56.32 to 57.75 m, y from −38.60 to 39.30 m across matches. IDSSE |x| never exceeds 55.5 m and reaches exactly 55.5 m in
  6 of 7 matches, a possible source clip (not investigated).
- 0.69–1.38% of player rows lie outside the pitch lines. More than 5 m outside: 75 rows in Metrica G2, 3 in G3, 0 elsewhere.
- Ball rows outside the pitch: 12.6–33.0% in IDSSE, 0.7–2.8% in Metrica, 15.6% in WCSF. Mostly dead ball, which the
  schema keeps. With `in_play = true`: 286–489 rows per IDSSE match and 79 in WCSF.

### E5. Viewer feasibility (`viewer_sizes.py`)

- **Loader:** there is **no single function** that loads a `game_id` into tracking, ball, events and possession.
  `scripts/plot_frame.py` reads the files inline in `plot()` (one static PNG per frame, no playback).
  `scripts/validate_dataset.py` has `read_table()` for one file. The analysis helper `scripts/analysis/_common.py:load_game`
  does it for this audit only and is not meant as the project loader.
- **What a viewer needs:**
  - Pitch dimensions: present in 11/11.
  - Team assignment: `team_id` on every row plus home/away IDs, 11/11.
  - Shirt numbers: IDSSE only. Metrica and WCSF have only source labels (`Player11`, `P3578`, numeric IDs).
  - Frame times: `timestamp` and `frame`, 11/11.
  - Attack direction: 11/11.
  - Ball: Metrica has gaps (59.0–67.8% of frames tracked).
  - `in_play`: IDSSE and WCSF only.
  - Events: IDSSE and Metrica only.
- **Sizes (MB):**

  | Match | tracking.parquet | ball.parquet | events.csv | Total |
  |---|---|---|---|---|
  | IDSSE (each) | 21.15–22.84 | 1.98–2.15 | 0.71–0.90 | 23.91–25.84 |
  | Metrica (each) | 19.10–19.87 | 1.91–2.21 | 0.55–1.06 | 21.64–22.81 |
  | WCSF | 22.76 | 0.90 | — | 23.70 |

  `players.csv`, `possession.csv`, `anomalies.csv` and `metadata.json` are ≤ 0.06 MB each. The corpus is **265.9 MB**
  in total (IDSSE 175.3 MB). **No file is over 100 MB**; the largest is 22.84 MB (J03WR9 tracking).
- **Load cost:** loading all files of J03WMX with pandas takes 0.1 s and **501 MB of memory** (string ID columns). A
  browser viewer would need a compact per-match export. That is a design decision, not a blocker.

### E6. Baseline feasibility (`cv_baseline.py`, numpy only)

Setup: J03WMX, anchors every 2 s (2,914). Each player's velocity is taken from the 1 s before the anchor, then
extrapolated. Only pairs with the player present over the full [−1 s, +10 s] window count: 63,922 player pairs (26,730
fully in play) and 2,908 ball windows.

| Players | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| Constant velocity, ADE / FDE (m), all | 0.37 / 0.82 | 0.92 / 2.13 | 3.21 / 7.51 | 7.94 / 17.80 |
| Constant velocity, ADE / FDE (m), in play | 0.51 / 1.11 | 1.26 / 2.92 | 4.41 / 10.30 | 10.84 / 24.12 |
| Constant position, ADE / FDE (m), all | 0.94 / 1.79 | 1.80 / 3.46 | 4.12 / 7.62 | 7.17 / 12.43 |
| Constant position, ADE / FDE (m), in play | 1.22 / 2.32 | 2.34 / 4.48 | 5.32 / 9.75 | 9.09 / 15.43 |

Ball, constant velocity, all windows: ADE 1.85 / 4.07 / 11.45 / 24.24 m, FDE 3.85 / 8.63 / 24.05 / 49.48 m.

Scale: constant velocity wins up to about 5 s and loses to "stand still" at 10 s. Rounding positions to 1 m costs
0.382 m mean (max 0.707 m), about the same as the 1 s baseline error. A 1 m text format cannot show gains below that
level at 1 s.

### E7. Sharing readiness

- `scripts/check_no_data.py` **does not exist**, and no git hook exists. The only guard is `.gitignore` (`data/*`,
  `*.parquet`, `*.zip`, `*.bz2`, `*.npy`, `*.npz`).
- **IDSSE:** CC BY 4.0. Shareable with attribution (Bassek, Rein, Weber & Memmert 2025, *Scientific Data*).
- **Metrica:** the archive `data/raw/metrica/sample-data-master.zip` contains `README.md` and **no LICENSE file**. Its
  file list was read, nothing was extracted. Treat as do-not-redistribute. Sharing with teammates or uploading to a
  hosted service needs a decision.
- **WCSF:** no LICENSE file. The owner states MIT in GitHub issue #5, and the local copy has not been checked against
  GitHub. **Internal-only.**
- Nothing was pushed, uploaded or shared during this audit.
