# WCSF 2023 Solution Room (University of Groningen / SciSports)

**Tier 2 (approved 2026-11-11): converted with caveats.** One professional match (claimed), all 22 players and the ball on every frame, but delivered at 10 Hz, with half of all rows interpolated by the source's resampling, each team in its own mirrored frame, and a y sign that is **unconfirmed**.

| | |
|---|---|
| **Source** | https://github.com/MatKempeGroningen/WCSF_SolutionRoom (University of Groningen, Solution Room of the World Conference on Science and Soccer 2023). GitHub archive of `main`, commit `1c9ba798f98a9fffb16081a5d3965774d4e5662c` (from the ZIP comment), files dated 2023-05-27 |
| **Competition** | **Unverified.** README: "an official match played in a professional european football league", collected "a couple of seasons ago". The repo owner's reply in GitHub issue #5 says "an official game of the Dutch Eredivise". Nothing in the data files names the competition, the teams or the date |
| **Professional** | Claimed (README and owner), not verifiable from the data |
| **Games (local)** | 1 (the full release). README: "We will try to regularly add additional matches" |
| **Tracking** | README: optical tracking at 25 Hz, "downsampled to 10 Hz, and smoothed", then "mirrored". **Verified:** exactly 10 Hz. Every 200 ms frame is an original 1 cm sample; the frames in between are midpoints of two 25 Hz samples. **No position smoothing is detectable** (§7) |
| **`tracking_type`** | Proposed `unknown` (README says only "optical tracking system"; see §8) |
| **All 22 players** | Yes: 11 + 11 on every frame, no gaps inside any player's on-pitch span. Whether all of them were observed by the original system is unknown |
| **Ball** | x, y on 100% of frames, no height. Stored on every player row, in that team's frame |
| **Events** | **None** |
| **Possession** | Per-frame `PossessionFlag` and `AliveFlag` (owner: "manually labeled by a Data Company (SciSports)"). The possession flag is a default value (`2`) during dead ball (§6) |
| **Raw format** | Repo ZIP containing two zipped CSVs (one per half, one row per player per frame), a centroid CSV, two semicolon-separated KPI CSVs, README and a slide deck PDF |
| **Access / license** | Free download from GitHub. **No LICENSE file in the repo.** The owner's reply in issue #5 (copy in `data/raw/wcsf_groningen/issue_5.txt`, not checked against GitHub) says "It has an MIT License … If you publish it, would be nice to get cited". Treated as **internal use only** until the license is confirmed |

## Status

- Downloaded: **yes**, `data/raw/wcsf_groningen/WCSF_SolutionRoom-main.zip` (63,779,148 bytes, md5 `af26cb6789a718a7f1dd65f88ad0fc29`) and `issue_5.txt` (copy of GitHub issue #5). Unpacked to `data/cache/wcsf_groningen/` (`repo/` and `positions/`); `data/raw/` untouched
- Inspected: **yes** (Phase 1, 2026-11-11). Throwaway scripts outside the repo; no `scripts/inspect_wcsf_groningen.py` yet
- Standardized: **1 of 1** (2026-11-11). Validation: **0 FAIL, 5 WARN, 107 PASS** (the WARNs are the anonymized metadata fields). Stopped at the Phase 2 gate
- y-axis: **sign UNCONFIRMED.** Consistent handedness of the four team/half frames is proven; the global sign rests on one weak test (54.4%, p = 0.16). Regression tests: `tests/test_wcsf_groningen_y_axis.py` and `tests/test_wcsf_groningen_conversion.py` (all pass)
- Schema: uses proposals A and B (`DATA_FORMAT.md` change log, 2026-11-11), from branch `data/schema-wcsf`, merged into `main` locally before this branch
- Phase 1 was compared against: `docs/DATA_FORMAT.md` (frozen 2026-11-11), `src/schema.py`, `scripts/validate_dataset.py`, `src/anomalies.py` on `main` @ `3847098`

## Decisions (approved 2026-11-11)

These override the Phase 1 proposals where they differ.

| Topic | Decision |
|---|---|
| Inclusion | Convert with caveats, Tier 2 |
| y direction | Kept as delivered. Notes say the y sign is **UNCONFIRMED** (one weak test, 54%, p = 0.16) and that consistent handedness across the four team/half frames is proven. Never called verified |
| Substitution overlaps | Proposal C rejected; the 1 cm tolerance stays. On each of the 3 overlap frames, drop the row that breaks its own player's continuity with neighbouring frames; if equal, the outgoing player's last row. Frame, player and distance go in `notes` |
| `quality_flag` | Proposal B approved as a wording clarification only: `interpolated` = any row not directly observed in the source's own data, whether we or the source made it, when identifiable. Original 25 Hz rows = `measured`, source midpoints = `interpolated` |
| Resampling metadata | Proposal A approved as OPTIONAL fields `source_capture_fps`, `resampling`, `smoothing`. `tracking_fps_original` = 10.0 |
| Dead-ball possession | Carry the last live possession forward, marked derived. Proposal D dropped. Frames before the first live possession get no possession row |
| `speed` / `acceleration` | Source values kept with notes (trailing 1 s average, ~0.5 s lag, not comparable with other datasets), after confirming m/s against position differences |
| License, type, competition, ID | Internal use only; `tracking_type` `unknown` (README says optical, vendor unverified); "Eredivisie" in `notes` only, attributed to the owner's reply in issue #5; `game_id` `wcsf_groningen_match1` |
| Identification | No attempt to identify the match, teams or date |

## Phase 2: conversion (2026-11-11)

### Schema branch `data/schema-wcsf` (merged into `main` locally before this branch)

- **A:** optional metadata fields `source_capture_fps`, `resampling` and `smoothing` in `DATA_FORMAT.md` and `src/schema.py`. `tracking_fps_original` was not reworded.
- **B:** wording of `quality_flag`, `measured` and `interpolated`. No new values, no code change.
- Change-log entry added. The validator code is unchanged; it picks the new fields up from `src/schema.py`.

Re-validation on that branch:

| Dataset | Result | Change |
|---|---|---|
| IDSSE (7 games) | 0 FAIL: 2 PASS, 5 WARN | unchanged |
| Metrica (3 games) | 0 FAIL: 11 WARN, 100 PASS each | unchanged |
| WCSF Groningen (1 game) | 0 FAIL: 5 WARN, 107 PASS | new |
| `tests/test_validate_dataset.py` | 7 of 7 pass | unchanged |

Running the validator rewrote `data/standardized/{idsse,metrica}/validation_report.md`.

### Conversion rules (`src/converters/wcsf_groningen.py`, `src/loaders/wcsf_groningen.py`)

- **Loader:** reads both levels of ZIP in memory (nothing unpacked from `data/raw/`). Parquet cache at `data/cache/wcsf_groningen/positions.parquet`.
- **Checks before converting.** The converter stops if any of these fail:
  - exactly 100 ms steps with no duplicates;
  - the away ball equals the home ball rotated by 180° on every frame;
  - `speed` is m/s, and `acceleration` = speed(t) − speed(t − 1 s);
  - the 1 cm / 0.5 cm grid pattern holds;
  - starters agree on the flags on every frame;
  - kick-off side and goalkeeper side agree in each period.
- **Coordinates:** P1 home `(x, y)`, P1 away `(−x, −y)`, P2 home `(−x, −y)`, P2 away `(x, y)`. Rounded to 1 mm to remove float32 artefacts; the source resolution is 0.5 cm.
- **Clock:** `timestamp = (timestamp_ms − first of period)/1000`, `frame = timestamp_ms/100`. `kickoff_offset_s` 0.0 and `period_start_basis` `first_tracked_frame` in both periods. P2's ball position at the start (0.66 m off the spot, moving at 13.8 m/s) is noted.
- **`quality_flag`:**
  - **Players:** `measured` when `(timestamp_ms − the player's first timestamp_ms) mod 200 = 0`. In the source that is 631,117 rows, 99.9997% on the 1 cm grid (2 rows are off it). All other rows (631,114) are `interpolated`; 27.5% of those are on the 1 cm grid, as expected for midpoints. **In `tracking.parquet`, after the 3 overlap drops (all three were `measured` rows): 631,114 `measured` + 631,114 `interpolated` = 1,262,228.**
  - **Ball:** `measured` on even frames (100% on the grid), otherwise `interpolated`.
- **Substitution overlaps.** All three by the approved rule were outgoing rows:

| Frame (P2 t) | Team | Out → In | Apart | Deviation out / in | Dropped |
|---|---|---|---|---|---|
| 53454 (1609.9 s) | away | 893108 → 28307 | 0.146 m | 0.120 / 0.032 m | 893108's last row |
| 56484 (1912.9 s) | home | 889444 → 891109 | 2.693 m | 0.018 / 0.020 m (equal within 1 cm) | 889444's last row |
| 56740 (1938.5 s) | home | 890443 → 312022 | 0.239 m | 0.075 / 0.010 m | 890443's last row |

  "Deviation" means the distance of the row from the linear extrapolation of that player's own two neighbouring rows.

- **`speed` / `acceleration`:** source values. Speed is confirmed as m/s: it equals the trailing mean of 10 Hz position steps (median ratio 1.0000, median |difference| 9e-9 m/s over 1.26 M rows). The validator also finds provided/implied speed = 0.988.
- **Ball:**
  - x, y from home starters' rows, rotated like the home team.
  - `in_play` = `AliveFlag` from starters (substitutes lead by one frame).
  - `possession_team_id` = `PossessionFlag` on live frames, with the last live value carried forward over dead-ball frames (26,792 frames; the source value was `2` on 26,300 of them).
  - `z` is null.
  - Both periods start live, so every frame has a possession value.
- **possession.csv:** 391 spells, `source = derived`.
- **players.csv:** 27 players (22 starting). `name`, `jersey_number` and `position` are empty.
- **Metadata:** as proposed in §10, plus `source_capture_fps` 25.0, `resampling` and `smoothing`. `competition` is absent; the claim is in `notes`.

### Output and validation

| | |
|---|---|
| tracking.parquet | 1,262,228 rows (1,262,231 − 3 dropped), 11 + 11 on every frame |
| ball.parquet | 57,374 rows (every frame) |
| possession.csv | 391 spells |
| anomalies.csv | 0 position jumps, 132 frozen stretches (0.36% of player-time) |
| Validator | **0 FAIL, 5 WARN** (`competition`, `season`, `date`, `home_team`, `away_team` missing), **107 PASS**. Includes: speed is m/s; direction matches goalkeepers in both periods; exactly 10 Hz with no gaps; ≤ 11 per team; no fields or columns outside the format |
| Tests | `tests/test_wcsf_groningen_y_axis.py` 8/8, `tests/test_wcsf_groningen_conversion.py` 5/5 |

What `tests/test_wcsf_groningen_y_axis.py` locks in:

- the raw 180° relation between the two teams' frames;
- the ball and tracking follow the documented rotation;
- wide players switch stadium sides between halves;
- all P2 substitutions are on one touchline;
- the rotation beats an x-only flip;
- the curl test still leans counter-clockwise (54.4%), so a global y flip would fail;
- the notes say UNCONFIRMED.

**PNGs** (`data/figures/wcsf_groningen/`, drawn by `scripts/plot_frame.py` from the standardized output; the Phase 1 preview PNGs were deleted):

- `wcsf_groningen_match1_p1_t0000.00.png`: P1 kick-off. Ball on the spot, away kicking off, both teams in their own halves
- `wcsf_groningen_match1_p2_t0000.00.png`: P2 kick-off. Home kicks off towards −x; the away team is entirely in its own half
- `wcsf_groningen_match1_p1_t1500.00.png`, `wcsf_groningen_match1_p2_t1500.00.png`: mid-game, in play
- `wcsf_groningen_match1_p2_t1912.90.png`: the 889444 → 891109 substitution frame after the drop. 11 home players; the incoming player is on the +y touchline

```bash
.venv/bin/python src/converters/wcsf_groningen.py          # ~3 s after the first (cached) load
.venv/bin/python scripts/validate_dataset.py --dataset wcsf_groningen
.venv/bin/python tests/test_wcsf_groningen_y_axis.py
.venv/bin/python tests/test_wcsf_groningen_conversion.py
```

## Summary of findings

1. **The "mirror" is a 180° rotation, per team and per half.** In every frame, the ball in away rows is exactly (−x, −y) of the ball in home rows (57,374 of 57,374 frames, max difference 0). Each team's own goal is at −x in **both** halves, so the half-time switch has already been removed. To get to our standard: rotate the away rows in P1 and the home rows in P2 by 180°.
2. **10 Hz built from 25 Hz by linear interpolation, with no position smoothing detectable.** Rows at multiples of 200 ms after a player's first frame are on the 1 cm grid (99.996%). The rows in between are on a 0.5 cm grid, which is the midpoint of the 25 Hz samples at +80 and +120 ms. So **631,114 of 1,262,231 rows (50%) are source-interpolated**. On the original samples, positions are *noisier* than IDSSE/TRACAB, not smoother.
3. **"Smoothed" applies to `speed` and `acceleration`.** `speed` is exactly the trailing mean of the last 10 step speeds (1 s window), and `acceleration` is exactly `speed(t) − speed(t − 1 s)`. Both lag the motion by about 0.5 s.
4. **Each half is trimmed at its kickoff.** P1: the ball is 0.16 m from the spot on frame 0 and moving at 16.7 m/s by frame 1. P2: the ball is 0.66 m from the spot and already moving at about 13 m/s.
5. **`PossessionFlag` is not "last team in possession" during dead ball.** It is `2` (away) in 98.2% of dead-ball frames, whoever had the ball. During live play it is consistent with restarts and geometry.
6. **The five substitutes were processed separately from the starters.** Their flags switch one frame (100 ms) before their teammates'. Two of them (897104, 895772) have their original samples on the other half of the 10 Hz grid, so their 25 Hz sampling instants are at least 20 ms off everyone else's.
7. **Three substitutions have a one-frame 12-player overlap, but not at identical coordinates** (0.15 m, 2.7 m, 0.24 m apart). The frozen schema only allows ≤ 1 cm, so the validator would FAIL.
8. **Very clean otherwise:** no NaNs, no gaps, no duplicates, no position jumps > 50 m/s (max step 15.5 m/s), frozen stretches ≥ 1 s cover 0.36% of player-time.

---

## 1. Files and fields

```text
WCSF_SolutionRoom-main.zip  (63.8 MB, GitHub archive, commit 1c9ba798…)
└── WCSF_SolutionRoom-main/
    ├── README.md                                            6,935 B
    ├── WCSF2605Groningen-SciSports-FlorisGoes.pdf          11.6 MB, 42-page talk deck
    ├── positions_FIRST_HALF.csv.zip     22.7 MB → positions_FIRST_HALF.csv   91,058,898 B, 616,308 rows
    ├── positions_SECOND_HALF.csv.zip    23.7 MB → positions_SECOND_HALF.csv  96,115,012 B, 645,923 rows
    │                                    (each inner ZIP also holds a 163 B __MACOSX/._ resource fork; ignored)
    ├── centroid_positions.csv                              23.8 MB, 464,064 rows
    ├── FC Science vs FC Practice physical KPIS HOME TEAM.csv   95 KB, 13 players × 27 metrics
    └── FC Science vs FC Practice physical KPIS AWAY TEAM.csv  102 KB, 14 players × 27 metrics
```

The README's Data Guide names the files `positions.csv`, `physical_kpis_home.csv`, `physical_kpis_away.csv` and `centroid_positions.csv`; the real names differ as above. "FC Science" / "FC Practice" are placeholders.

### Positions CSVs (the tracking)

Comma-separated, one header row, **one row per player per frame**, no missing values in any column (both halves). File order is ascending `timestamp_ms`.

| Column | dtype | README says | Found in the data |
|---|---|---|---|
| *(unnamed)* | int64 | not documented | A pandas row index, contiguous 0…616,307 (P1) and 616,330…1,262,252 (P2). **The 22 values 616,308–616,329 are missing: one whole frame (3,735,400 ms) was removed before export.** It still exists in the centroid file |
| `x` | float64 | "x coordinate of tracked object … runs from -55m to +55m including out of bounds areas and field length is 105.0 meter (on field area runs from -52.5 to +52.5). *the axis runs along the center of the field from goal to goal*" | Metres from the centre spot, **in the row's team frame** (own goal at −x). Range −54.88…55.00. Values are float32 casts of 0.5 cm values (§7) |
| `y` | float64 | "y coordinate … runs from -35m to +35m including out of bounds areas and field width is 68.0 meter (on field area runs from -34 to +34). *the axis runs along the midline of the field from sideline to sideline*" (the README says "x-axis" here, a typo) | Metres, team frame. Range −35.60…36.80 (slightly beyond the stated ±35). **The README does not say which sideline is +y** |
| `speed` | float64 | "speed in m/s, computed based on the mean value in moving window of 10 frames (1000 ms)" | **Exactly** the trailing mean of the last 10 step speeds computed from the 10 Hz positions in this file (median and p99 error 0.000). The window is trailing, not centred. Non-zero on the first frame of each half (max 3.8 m/s), so it was computed before the files were trimmed |
| `acceleration` | float64 | "acceleration in m/s^2, derived from the speed value" | **Exactly** `speed(t) − speed(t − 10 frames)`, i.e. the change over 1 s (median error 0.000). Range −6.9…4.7 |
| `group_id` | int64 | "1 for the home team, 2 for the away team" | 1 / 2. Consistent with the KPI files (all 13 group-1 IDs are in the HOME file). Whether group 1 really was the home team cannot be checked |
| `timestamp_ms` | int64 | "timestamp of the frame in milliseconds since kick-off" | Exact 100 ms steps. P1 0…2,801,300. **P2 3,735,500…6,671,400:** the clock is match-continuous and includes the 934.2 s half-time break, so it is "since the first kick-off" |
| `AliveFlag` | float64 | "represents if the ball is alive ("in-play") or dead. 1 = Alive / 0 = Dead" | 0 / 1, never empty. See §6 |
| `PossessionFlag` | float64 | "represents the group id of the team in possession on that timeframe" | 1 / 2, never empty. **During dead ball it is almost always 2** (§6) |
| `x_ball` | float64 | "x coordinate of the ball, relative to the player to which the row belongs" | The ball **in the team frame of that row**, not relative to the player's position. Identical for all players of one team on a frame; exactly −1 × the other team's value |
| `y_ball` | float64 | as `x_ball` | Same: the other team's value × −1 |
| `team_game_phase` | float64 | "2 = attacking, 3 = defending, 4 = defensive_transition, 5 = offensive_transition, 6 = ball_dead" | Per team, constant within team and frame. `6` ⇔ `AliveFlag == 0` exactly; 2/5 only when that team has possession, 3/4 only when the other team has it. A derived label; not in our schema |
| `player_id` | int64 | "unique player identifier … randomly generated and do not correspond to any existing id in source databases" | 27 IDs, 5–6 digits, each in exactly one team |

### `issue_5.txt` (copy of GitHub issue #5, closed)

The question (by a third party) asks about the license, how `AliveFlag` and `PossessionFlag` were produced and what they mean "during passes, contests and stoppages", and whether the sample is "distinct from Barcelona–Athletic". **The owner answered** (the prompt for this phase described it as unanswered):

> "the Data is from an official game of the Dutch Eredivise. We were not allowed to publish it non-annonymous. It has an MIT License. So you can use it for further analysis. If you publish it, would be nice to get cited. Alive and PossesionFlag´s are manually labeled by a Data Company (SciSports)."

The reply does not say what the flags mean during passes, contests or stoppages. I have not checked the copy against GitHub.

### Centroid positions

`group_id` (int), `timestamp_ms` (int), `line` (`GK`/`DEF`/`MID`/`ATT`), `centroid_x`, `centroid_y` (float). Four rows per team per frame. README: lines are "the 1 player with the lowest X coordinate … GK", the next 4 DEF, 3 MID, 3 ATT, assuming "a fixed 1-4-3-3 formation". **Verified:** `GK` and `DEF` centroids reproduce exactly from the positions (114,748 of 114,748 frames). **The file covers more time than the positions:** frame 3,735,400 (the one removed from the positions) and **633 frames (63.3 s) after the positions file ends** (to 6,734,700 ms). So the source had more tracking than was published. The file is derived, so it is not converted.

### Physical KPI CSVs

Semicolon-separated, 48 fields, three header rows (`MINUTE`, `FEATURE`, `PLAYER`), then one row per player per metric. The columns are 5-minute buckets (5…45, 45.05, 45.1, 50…90, 90.05, 90.1), each with "Distance (m)" and "Distance/Min (m)", then the match total and a `METRIC` name. There are 27 metrics: gross/net total distance, net DEF/ATT, five speed zones (0–7, 7–15, 15–20, 20–25, > 25 km/h) as gross/net/DEF/ATT, and three run counts. The README: "Net (only frames where `AliveFlag == 1`)".

- The away file's first header row starts `MINUTE;MINUTE;5;10` (one label shifted), against `MINUTE;5;5;10` in the home file.
- **ID mismatch:** the away KPI lists `893106`, but tracking has `895106` (one digit different). Its gross total (11,740 m) matches `895106`'s path length (11,696 m) at the same ratio as everyone else, so it is probably a typo. Unconfirmed.
- Gross totals are 1.000–1.018 × the path length from the 10 Hz positions (the substitutes who only played in P2: 1.000).

Aggregates, not converted.

### README and slide deck

The README says the data were collected for the project "Brazil versus the Netherlands: The Secret of Playing Football" (PhD thesis of Dr. Floris Goes-Smit), "curated by the University of Groningen", with "SciSports B.V. … a data processing partner" that "delivered the preprocessed data". The PDF is a talk deck by Floris Goes (SciSports), "Data-Driven Tactical Analysis". Its extracted text has no documentation of the data. Its images were **not viewed** (no PDF renderer installed), so I can't say whether they show this match.

---

## 2. Time and frame rate

| | Period 1 | Period 2 |
|---|---|---|
| `timestamp_ms` range | 0 – 2,801,300 | 3,735,500 – 6,671,400 |
| Frames | 28,014 | 29,360 |
| Step | exactly 100 ms on every step (no gaps, no duplicates, no out-of-order rows) | same |
| Length | 2,801.3 s (46.7 min) | 2,935.9 s (48.9 min) |
| Rows per frame | 22 always | 22, except 23 on 3 frames (§4) |
| Ball at frame 0 | 0.16 m from the centre spot; frame 1 already 1.66 m away (16.7 m/s) | 0.66 m from the spot, moving at ~13 m/s (2.0 m away at 0.1 s) |
| Formation at frame 0 | Home all in own half; away (kicking off) 4 players ≤ 0.52 m past the line | Away all in own half; home (kicking off) 2 players at the centre (0.32 m, 0.37 m) |
| `AliveFlag` at frame 0 | 1 | 1 |
| `PossessionFlag` at frame 0 | 2 (away kicks off, plays it back into its own half) | 1 (home kicks off) |
| Last frame | `AliveFlag` 0 on the last frame only | `AliveFlag` 0 on the last 2 frames |

- **The real frame rate is 10 Hz**, as the README says. The 25 Hz origin is supported by the data: original samples sit every 200 ms (= 5 × 40 ms), with half-cm midpoints between (§7).
- **The source clock is match-continuous.** P2's first frame is 3,735,500 ms = 934.2 s after P1's last frame (the half-time break). Per-period timestamps must be computed as `(timestamp_ms − first timestamp_ms of the period) / 1000`.
- **One frame is missing at the start of P2** (3,735,400 ms): the CSV index skips exactly 22 rows, and the centroid file has that frame. The P2 kickoff ball is already moving on the first published frame, so the cut was probably made at or just after the kick.
- **P2 probably ends before the end of the source's tracking:** the centroid file continues 63.3 s past the last positions frame. Whether the positions end at the final whistle cannot be determined (no events).
- **Kickoff.** Frame 0 is the kickoff to within 0.1 s in both halves (table above). This was checked physically, not assumed. Proposal:

| | `kickoff_offset_s` | `period_start_basis` | Basis |
|---|---|---|---|
| P1 | `0.0` | `first_tracked_frame` | README: timestamps are "since kick-off" and P1 starts at 0. Ball on the spot (0.16 m) and leaving it within 0.1 s; `AliveFlag` = 1 |
| P2 | `0.0` | `first_tracked_frame` | The source gives no P2 kickoff time; its `AliveFlag` (manual label) is 1 from the first frame. **Note in `notes`:** the ball is 0.66 m from the spot and already moving at ~13 m/s, so the physical kick is ~0.05 s before the first frame (one source frame was removed). Not estimated |

`first_tracked_frame` rather than `source_official_start`: the source does not describe its first frame as an official period start. It is simply where the published tracking begins, and that happens to be the kickoff.

## 3. Coordinates

| | Source | Standard |
|---|---|---|
| Units | metres (README; GK at ±52.5, ball limits, KPI distances all agree) | metres |
| Origin | centre spot (ball at kickoff 0.16 m from (0, 0)) | centre spot |
| x | along the length, **own goal at −x for every team in both halves** | along the length, home direction recorded per period |
| y | across the width, direction not stated, **rotated together with x** | +y left of +x |
| Pitch | 105 × 68 m (README) | as stated |
| Resolution | 1 cm on original samples, 0.5 cm on midpoints; stored as float32 values in float64 | — |

### The mirroring, per team and per half

| Evidence | Result |
|---|---|
| Ball in home rows vs away rows, same frame | away = (−x, −y) of home on **all 57,374 frames**, max \|difference\| 0. A **180° rotation**, not an x-flip |
| Goalkeepers (lowest mean x, no position labels exist) | Home `888778`: mean x −38.8 (P1), −37.4 (P2). Away `95573`: −42.0, −40.9. Own goal at −x for both teams in both halves, so **the half-time switch is also removed** |
| Kickoff formations | All players of the non-kicking team at x < 0 in their own frame, in both halves |
| Restart geometry (home frame) | All 15 corners near x ≈ +52 are restarted by home possession, and goal kicks are taken by the defending team at its own end. Consistent with home attacking +x in its frame |
| Nearest-opponent distance after de-mirroring | Median 5.27 m with the 180° rotation vs 8.53 m with an x-only flip (P1, every 50th frame) |
| Substitutions (P2) | After the proposed transform, all five happen on the **same** touchline (+y, at the halfway line): home subs at team-frame y ≈ −33 and away subs at +31.7 |

**Transform to our standard** (home attacks +x in P1 by construction; the real stadium orientation is unknowable and doesn't matter):

| | Home rows (`group_id` 1) | Away rows (`group_id` 2) | Ball |
|---|---|---|---|
| P1 | `(x, y)` | `(−x, −y)` | `(x_ball, y_ball)` from home rows |
| P2 | `(−x, −y)` | `(x, y)` | `(−x_ball, −y_ball)` from home rows (= away rows as given) |

`home_attacks_positive_x`: P1 `true`, P2 `false`. Teams changing ends at half-time is assumed from the Laws of the Game; the data can't show it, because the source removed it.

### y direction: what can and cannot be verified

The validator can't detect a mirrored y. Here the source's own mirroring makes the usual evidence unusable: there are no events, no position labels, no jersey numbers and no real stadium orientation. What the data do show:

1. **Relative handedness (verified).** The away frame is a rotation of the home frame (ball test above). P1 and P2 frames of the same team share handedness: all 10 wide players (|mean y| > 5 m) are on the same side in both halves, and the correlation of per-player mean y between halves is 0.96. **So all four team/half frames share one handedness. The only unknown is a single global sign of y.**
2. **Absolute handedness (weak evidence only).** I used a physical asymmetry that doesn't depend on the convention: most players are right-footed, and right-footed inside-foot strikes curl the ball counter-clockwise seen from above. I counted in-play ball flights at 5 Hz (≥ 4 steps > 12 m/s, < 25° turn per step, no speed jumps) and the sign of their total turning:

| Data | Flights | Counter-clockwise | p (two-sided) |
|---|---|---|---|
| IDSSE (y verified), 7 games | 2,155 | **63.3%** | 2 × 10⁻³⁵ |
| IDSSE per game | 257–341 | 49.7%–74.2% (6 of 7 significant; J03WOH 49.7%) | — |
| Metrica (y verified), 3 games | 99 | 42.4% | 0.16 (too few flights; ball heavily processed) |
| **WCSF as delivered** | 285 | **54.4%** | 0.16 |
| WCSF if y were mirrored | 285 | 45.6% | 0.16 |

   WCSF leans the standard way. 54.4% lies inside the IDSSE per-game range under the standard convention (50–74%) and above anything a mirrored game would give (26–50%). **But it isn't significant on its own, and the test failed to reproduce on Metrica.** This is supporting evidence, not proof.

**Conclusion:** the source's team frames (own goal at −x) almost certainly use standard maths axes (+y to the left when attacking +x) if SciSports' rotation was applied to a standard frame, but that is an assumption about their pipeline. **Confidence: moderate.** The relative part is certain; the global sign rests on one non-significant physical test. A y-axis regression test can lock in the relative checks (ball rotation, same-side wide players, same-touchline substitutions) and the direction of the curl test, but not prove the global sign. **Decision needed** (see Decisions).

## 4. Players and IDs

- **Rows per frame:** 22 (11 + 11) on every P1 frame and on 29,357 of 29,360 P2 frames. 23 on three frames (12 in one team): the substitution overlaps below. Never fewer than 11 per team. No player has a gap inside their on-pitch span.
- **IDs:** random integers, stable within the match (27 IDs; each in one team only). The README says they were "randomly generated". There is only one match, and nothing says IDs would be reused if more matches are added, so **`id_scope` = `game`**. Proposed `player_id` = `wcsf_groningen_match1_<home|away>_<source id>`, `source_player_id` = the source ID.
- **No names, jersey numbers, positions or starting flags.** `starting` can be derived from presence at P1 frame 0 (11 + 11), as was done for Metrica.
- **Goalkeepers** are identifiable from position only: `888778` (home) and `95573` (away) have by far the lowest mean x in their team frames. `95573` reaches x = +47.3 once in P2 (team frame), presumably a late set piece. Not labelled in `position`; noted only.
- **Officials:** not present.
- **Substitutions** (all in P2, none at half-time; times in s since P2's first frame):

| Team | Out → In | Out's last frame | In's first frame | Overlap |
|---|---|---|---|---|
| away | 894440 → 897104 | 762.1 | 762.2 | none |
| away | 893108 → 28307 | 1609.9 | 1609.9 | **1 frame, 0.15 m apart** |
| home | 889444 → 891109 | 1912.9 | 1912.9 | **1 frame, 2.69 m apart** |
| home | 890443 → 312022 | 1938.5 | 1938.5 | **1 frame, 0.24 m apart** |
| away | 52616 → 895772 | 1957.3 | 1957.4 | none |

  All five happen at the halfway line on the bench touchline (|y| 31.6–34 m). **The frozen schema allows 12 per team only "at identical coordinates" (validator tolerance 1 cm).** These three would FAIL validation. The source gives them this way; see Decisions.

- **Tracked time per player:** the 17 players who started and weren't substituted: 2,801.3 s (P1) + 2,935.9 s (P2). Substituted off: 894440 762.1 s, 893108 1,609.9 s, 889444 1,912.9 s, 890443 1,938.5 s, 52616 1,957.3 s of P2. Substitutes: 897104 2,173.8 s, 28307 1,326.1 s, 891109 1,023.1 s, 312022 997.5 s, 895772 978.6 s.
- **The substitutes were processed separately:**
  - Their `AliveFlag` and `PossessionFlag` switch **one frame (100 ms) before** their teammates' (23 + 49 rows for 897104/895772, 29–69 rows each for the others; 100% of mismatches equal the team value at t + 100 ms). Their ball columns are identical to their teammates'.
  - For **897104 and 895772**, the original samples are the *odd* 100 ms frames (those of everyone else are the even ones), matching the parity of their first frame. A 25 Hz sample can only land on an odd 100 ms slot if it is at least 20 ms off the common 40 ms grid, so these two tracks are offset from everyone else by a fraction of a frame (≥ 20 ms; exact size unknown).
  - A test that matches positions to the ball can't resolve offsets this small. All players' best lag is about −1 frame, which is the ball leading the receiver. No larger offset is visible.

## 5. Ball

- **Coverage:** x, y on **100% of frames** (both teams' rows). No NaNs, never exactly (0, 0) (4 frames have x = 0 and 8 have y = 0, consistent with crossing a line). **There is no missing-ball encoding at all.** Whether gaps in the original were filled is unknown (see §7: no long linear segments were found).
- **No `z`.**
- Range: |x| ≤ 55.485, |y| ≤ 37.0 (each limit reached on 2 frames, both dead ball). No pile-up at the limits, so no sign of clipping.
- Speed (from positions, 10 Hz): live median 6.1, p99 24.2, max 40.4 m/s; dead median 0.25 m/s. **No ball steps > 50 m/s.**
- Frozen ball (identical x, y ≥ 1 s): 54 stretches, 293 s in total, max 24.4 s; 98% of the frozen steps are dead ball.
- The ball is tracked through dead time, including off the pitch (1,863 dead-ball frames > 1 m outside the lines, 20 live ones).

## 6. Flags

Both flags are identical in both teams' rows on every frame except for the five substitutes (§4). The reference values below are the two full-match goalkeepers' rows, which agree on 100% of frames.

### `AliveFlag`

| | P1 | P2 |
|---|---|---|
| Alive share | 56.5% | 50.3% |
| Dead spells | 51 (median 24.5 s, max 76.3 s) | 53 (median 23.1 s, max 164.4 s) |
| Alive spells | 51 (median 22.0 s, min 2.1 s, max 131.9 s) | 53 (median 19.7 s, min 1.8 s, max 101.7 s) |

- No flicker: apart from the 0.1 s dead spell on the last frame of each half, every spell is at least 1.8 s.
- **Ball behaviour fits:** 45 of 104 dead spells start with the ball outside the lines, and the rest start inside (fouls, offside and so on; there are no events to confirm). Dead spells end where restarts happen: 37 on a touchline (throw-ins), 15 at a corner, 22 in a goal area (goal kicks), 3 on the centre spot, 27 elsewhere (free kicks).
- **The 3 centre-spot restarts** each follow a dead spell that began with the ball at a goal line, and are restarted by the team at the other end. Consistent with 3 goals (2 into the away goal, 1 into the home goal, as labelled). Recorded as a consistency check only; not used for anything else.
- **Mapping:** `ball.in_play` = `AliveFlag == 1`. A manual label by SciSports (owner); no definition of the exact moment it switches.

### `PossessionFlag`

| | Home (1) | Away (2) |
|---|---|---|
| Live frames | 18,293 (59.8%) | 12,289 (40.2%) |
| **Dead frames** | **492 (1.8%)** | **26,300 (98.2%)** |

- **During dead ball the flag is a default `2`, not the last team in possession.**
  - Of 104 dead spells, 91 are `2` from their first frame. The other 13 start at `1` for a few frames and then switch to `2`.
  - At dead→live transitions the flag switches to the restarting team (63 times 2→1).
  - The README's "group id of the team in possession" holds only for live play.
- Live play: 415 changes in total (307 within live play). 185 spells in P1 (median 8.7 s) and 232 in P2 (median 5.8 s); 11 spells are shorter than 0.5 s.
- Restart possession is consistent with geometry (corners, goal kicks and kick-offs as in §3).
- **Mapping to our schema (possession = "last team in possession, including dead-ball time"):**
  - live frames map directly;
  - dead frames cannot use the source value;
  - `ball.possession_team_id` is not nullable in `src/schema.py`.

  The options are listed under Decisions.

### `team_game_phase`

Derived per team and fully determined by the two flags plus a transition label: `6` ⇔ dead; `2`/`5` ⇔ own possession; `3`/`4` ⇔ opponent's. Not in our schema. If kept at all, it would go in `notes` as a description, not as data.

## 7. Smoothing, resampling and quality

### How 25 Hz became 10 Hz (verified)

- Rows at `(timestamp_ms − player's first timestamp_ms) mod 200 = 0` are **original 25 Hz samples** (multiples of 200 ms are also multiples of 40 ms): 99.996% of their x and y values are on the 1 cm grid.
- The other rows are **midpoints of two 25 Hz samples** (at +80 and +120 ms): all are on a 0.5 cm grid, and only ≤ 30% are on the 1 cm grid (what you'd expect from averaging two cm values). They are *not* the mean of their 10 Hz neighbours (27%), so they come from the 25 Hz data, not from 5 Hz.
- **Source rows: 631,117 original, 631,114 interpolated (50.0%).** The converted `tracking.parquet` has 631,114 + 631,114 after the 3 overlap drops. The ball follows the same pattern on the match grid.
- **No smoothing of positions is detectable.** Smoothed positions would not stay exactly on the 1 cm grid on every original sample. If smoothing was applied, it was before the 1 cm rounding (i.e. by the original provider), and the noise level below suggests it was weak. The README's "smoothed" is fully explained by the 1 s trailing `speed` window.

### Straight-line motion (same method as the Metrica report)

The method: positions on a 1 cm integer grid; count moving steps (> 1 m/s) whose next step is identical (second difference = 0). I recomputed IDSSE and Metrica from their standardized output (read only) and reproduced the published figures exactly. The same 1 cm test is about 6× stricter in acceleration at 10 Hz (1 m/s²) than at 25 Hz (6.25 m/s²), so the native WCSF figure **is not comparable** with the 25 Hz figures. The rate-matched rows are the fair comparison.

| Players: exactly straight steps | IDSSE (7 games) | Metrica (3 games) | **WCSF** |
|---|---|---|---|
| Native rate, 1 cm grid (Metrica report method) | 12.7–13.0% (25 Hz) | 21.9–23.0% (25 Hz) | **4.6%** (10 Hz) |
| Same 25→10 Hz midpoint pipeline as WCSF, 0.5 cm grid | 7.7–8.8% | 4.0–6.8% | **3.6%** (as delivered) |
| 5 Hz, original samples only, 1 cm grid | 2.4–3.2% | 1.8–3.8% | **1.1%** |
| Median implied \|acceleration\| at 5 Hz (moving) | 0.79 m/s² (J03WMX) | 0.79 m/s² (Game 1) | **1.27 m/s²** |

| Ball: exactly straight steps | IDSSE | Metrica | **WCSF** |
|---|---|---|---|
| Native rate, 1 cm | 3.4–5.0% | 21.5–22.0% | **3.1%** (10 Hz) |
| 5 Hz, original samples, 1 cm | 0.2–0.4% | 8.6–13.8% | **3.2%** |
| Longest straight run at 5 Hz | 0.4 s (J03WMX) | 2.4 s (Game 1) | **1.6 s** (dead ball, 1.2 m/s) |

**Conclusion:** at matched rates, WCSF **players** move in exactly straight lines *less* often than IDSSE's and are *noisier* (median implied acceleration 1.6× IDSSE). That fits an older or less filtered optical system, not smoothing. The **ball** is straight about 10× as often as IDSSE's at 5 Hz, but in short runs only, mostly slow dead-ball movement; no long linear gap-fills were found. For movement tokenization, the interpolated midpoints matter more: **every other row is a deterministic function of its neighbours' underlying samples**, so 10 Hz steps are not independent observations.

### Speeds, jumps and frozen stretches

- Position-implied step speed (10 Hz): median 1.43, p99 6.33, p99.99 8.85, **max 15.45 m/s**. 5 steps > 12 m/s, **0 > 50 m/s**. 1.7% of steps have zero displacement.
- Source `speed`: median 1.43, p99 6.23, max 9.27 m/s (lower maximum because of the 1 s trailing mean).
- `src/anomalies.py` (unchanged, on a scratch copy with the proposed transform, fps 10): **0 position jumps, 132 frozen stretches ≥ 1 s** (24 players, median 1.8 s, max 24.1 s), **0.36% of tracked player-time**. IDSSE: 0.46–0.99%; Metrica: 0.23–0.32%.

### Is `quality_flag = measured` honest?

**Not for every row.** The schema's `measured` means "source-observed, not interpolated by us". Our converter wouldn't interpolate anything, but **the source did, on 50% of rows**, and the README says so ("downsampled to 10 Hz"). Marking all rows `measured` would hide that. The schema says `quality_flag` is set "only as the source marks them", and the source marks no rows. The per-row split is our inference, although it is exact. See Decisions. Proposed wording for `notes`:

> "Delivered at 10 Hz, resampled by the source (SciSports preprocessing) from 25 Hz optical tracking. Rows at multiples of 200 ms after a player's first frame are original 25 Hz samples (1 cm resolution); the rows in between are linear midpoints of two 25 Hz samples (0.5 cm), i.e. 50% of rows are source-interpolated. No position smoothing is detectable. `speed` is the source's trailing 1 s mean of 10 Hz step speeds and `acceleration` = speed(t) − speed(t − 1 s); both lag the motion by ~0.5 s."

## 8. Provenance

| Question | Finding | Status |
|---|---|---|
| Who produced the tracking | "an optical tracking system in 25 Hz" (README). The system and provider are not named | Claim |
| Who processed it | SciSports B.V. on behalf of the University of Groningen (README): downsampling, mirroring, speed/acceleration, game phases | Claim; the processing itself is verified in the data |
| Who made the flags | "manually labeled by a Data Company (SciSports)" (owner, issue #5) | Claim |
| Competition | "professional european football league" (README); "Dutch Eredivise" (owner, issue #5) | Claim |
| Date / season | "a couple of seasons ago" (README, 2023) | Claim, vague |
| Teams | anonymized ("FC Science" / "FC Practice"); IDs random | Verified anonymized |
| Not Barcelona–Athletic? | Asked in issue #5; the owner's answer (Eredivisie) implies a different match | Claim |

**Proposed `tracking_type`: `unknown`.** "Optical tracking system" rules out wearables but doesn't distinguish `stadium_optical` from `video_cv`, and the provider isn't named. Every player has a position on every frame and the ball on 100% of frames, which fits a full-pitch multi-camera system, but it could also come from source-side gap filling. Metrica's "Optical" was mapped to `unknown` for the same reason. `stadium_optical` would be a guess.

**Anything that could identify the match** (reported, not acted on): the owner's "Dutch Eredivise"; the issue's mention of "Barcelona–Athletic" (the asker's question); the README's "a couple of seasons ago" and the Brazil–Netherlands project; the PDF's images (not viewed); the inferred 3 centre-spot restarts (§6); and half lengths of 46.7 / 48.9 min. Nothing in the files names teams, players, a date or a venue.

## 9. Events

**None.** No event file, and nothing event-like beyond the per-frame `AliveFlag`, `PossessionFlag` and `team_game_phase`. `events.csv` would not be written.

## 10. Mapping to the standardized format (proposal, not implemented)

### metadata.json

| Field | Proposed value | Source |
|---|---|---|
| `game_id` | `wcsf_groningen_match1` | Decision (the source has no game ID) |
| `source_dataset` | `wcsf_groningen` | — |
| `source_game_id` | `match1` | **missing** in the source; decision |
| `tracking_fps_original` | `10.0` | The validator uses this as the frame interval. 25 Hz origin in `notes` (proposal A) |
| `home_team_id`, `away_team_id` | `wcsf_groningen_match1_home` / `_away` | `group_id` 1 / 2 |
| `tracked_team_ids` | both | — |
| `tracking_type` | `unknown` | §8 |
| `coordinate_system` | standard object | after the transform in §3 |
| `periods` | P1 `true`, 0.0, `first_tracked_frame`; P2 `false`, 0.0, `first_tracked_frame` | §2, §3 |
| `id_scope` | `game` | §4 |
| `competition` | empty; the claim goes in `notes` | **unverified** (decision) |
| `season`, `date`, `home_team`, `away_team`, `venue`, `score` | empty | **missing** (anonymized) |
| `pitch_length_m`, `pitch_width_m` | 105.0, 68.0 | README |
| `tracking_provider` | "unnamed optical system; preprocessed by SciSports B.V. for the University of Groningen" | README |
| `source_url` | the GitHub repo URL + commit | — |
| `license` | decision: `none stated in repo (owner states MIT in issue #5; internal use only)` | issue #5 |
| `citation` | the repo and Goes-Smit PhD thesis (README asks for citation) | README |
| `notes` | de-mirroring transform; resampling/interpolation; speed/acceleration definitions; possession default; substitute flag lead and sub-frame offsets; removed frame 3,735,400 and 63 s missing at the end; P2 kickoff ball 0.66 m off the spot; y-direction evidence; officials not present; anomaly counts; competition claim | — |

### players.csv

| Column | Source | |
|---|---|---|
| `player_id` | `wcsf_groningen_match1_<home/away>_<player_id>` | |
| `team_id` | from `group_id` | |
| `source_player_id` | `player_id` (random) | |
| `name`, `jersey_number`, `position` | — | **missing** (empty) |
| `starting` | present at P1 frame 0 | derived (22 players `true`, 5 `false`) |

### tracking.parquet

| Column | Source |
|---|---|
| `game_id` | constant |
| `period` | from the file (FIRST/SECOND half) |
| `timestamp` | `(timestamp_ms − period's first timestamp_ms) / 1000` |
| `player_id`, `team_id` | as above |
| `x`, `y` | `x`, `y` with the per-team, per-period 180° rotation (§3) |
| `speed` | source `speed` (already m/s; trailing 1 s mean, noted) |
| `quality_flag` | **decision** (empty, or `measured`/`interpolated` per row) |
| `frame` | `timestamp_ms / 100` (match-continuous source clock; traces each row to the raw file) |
| `acceleration` | source `acceleration` (Δspeed over 1 s, noted) |
| `orientation` | **missing** |

### ball.parquet

| Column | Source |
|---|---|
| `game_id`, `period`, `timestamp`, `frame` | as tracking |
| `x`, `y` | `x_ball`, `y_ball` from rows of a full-match starter (identical across starters), rotated per §3 |
| `z` | **missing** (null) |
| `in_play` | `AliveFlag == 1`, taken from starters' rows (substitutes lead by 1 frame) |
| `speed` | **missing** (none in the source; not computed) |
| `possession_team_id` | **decision**: `PossessionFlag` on live frames; dead frames as decided |
| `quality_flag` | as tracking |

### events.csv: **not written** (no events).

### possession.csv

Derivable (`source = derived`) from `PossessionFlag` on live frames. Dead-ball time depends on the same decision as `possession_team_id`.

### anomalies.csv

From `src/anomalies.py` with `fps = 10`: 0 jumps, 132 frozen stretches.

## 11. Proposed schema / metadata changes (proposals only; not implemented)

Each needs the project lead's approval before it is made. An approved change must also update `src/schema.py`, be re-validated on **every** converted dataset (IDSSE, Metrica), and get a change-log entry in `DATA_FORMAT.md`.

| # | Proposal | Why | Without it |
|---|---|---|---|
| A | New optional metadata fields, e.g. `source_capture_fps` (25.0) and `resampling` (`{"from_hz": 25, "to_hz": 10, "method": "linear interpolation (source)"}`), plus an optional `smoothing` description. Clarify that `tracking_fps_original` means the **delivered** rate (that's how the validator uses it) | `tracking_fps_original` = 10.0 reads as "the original rate was 10 Hz", which is false here | `tracking_fps_original = 10.0` with the 25 Hz origin in `notes` |
| B | Clarify `quality_flag`: allow `interpolated` on rows the source provably interpolated during documented resampling, even if the source doesn't flag rows itself (or add a value such as `resampled`) | 50% of rows are source-made midpoints; the current rule ("only as the source marks them") leaves them unflagged | `quality_flag` empty, explained in `notes` |
| C | Substitution overlap: accept 12 per team on a substitution-boundary frame when the two players are within e.g. 3 m (instead of 1 cm), or near the touchline | WCSF has three one-frame overlaps 0.15 / 2.69 / 0.24 m apart, as delivered | The validator FAILs, unless the converter drops the outgoing player's last row on those 3 frames (dropping source rows also needs approval) |
| D | Make `ball.possession_team_id` nullable (null = the source gives no usable value) | The source's dead-ball possession is a default, not a fact | Carry the last live possession forward (derived, noted), or omit the column |

---

## Decisions needed before Phase 2 (Phase 1 text; answered, see "Decisions (approved 2026-11-11)" at the top)

1. **Convert, convert with caveats, or park.** Recommendation: **convert with caveats**, as Tier 2.
2. **y direction.** Accept "standard handedness as delivered" (relative handedness verified, global sign weakly supported) and record it in `notes` as not fully verified? Or park until the authors confirm the convention? Recommendation: accept with the caveat; add a regression test for the relative checks.
3. **`tracking_fps_original` = 10.0** with the 25 Hz origin in `notes` (now), and whether to pursue proposal A.
4. **`quality_flag`:** empty + notes (fits the frozen rule; recommended now), or per-row `measured`/`interpolated` (needs proposal B). Not "all `measured`".
5. **The three substitution overlaps:** proposal C, dropping 3 source rows, or accept a FAIL. Recommendation: proposal C.
6. **Dead-ball possession:** carry the last live possession forward (derived; matches the schema's definition; recommended), omit `possession_team_id`, or proposal D. Never the raw `2`.
7. **`speed` / `acceleration`:** keep the source's values with their definitions in `notes` (recommended; the schema says to use the source's own speed), or omit them because they lag by ~0.5 s.
8. **License:** keep internal-use only, or accept the owner's "MIT" from the issue comment (no LICENSE file in the repo). Recommendation: internal use only until someone checks the issue on GitHub and the repo adds a license.
9. **`competition`:** leave empty with the claim in `notes` (recommended), or fill "Eredivisie (claimed)".
10. **IDs and naming:** `game_id` `wcsf_groningen_match1`, `source_game_id` `match1`, `frame` = `timestamp_ms / 100`.
11. **`tracking_type`:** `unknown` (recommended) or `stadium_optical`.

## Files

```text
data/raw/wcsf_groningen/                     ZIP + issue_5.txt, exactly as downloaded (git-ignored)
data/cache/wcsf_groningen/repo/              unpacked repo ZIP (git-ignored, safe to delete)
data/cache/wcsf_groningen/positions/         unpacked half CSVs (git-ignored, safe to delete)
data/cache/wcsf_groningen/positions.parquet  loader cache (git-ignored, safe to delete)
data/standardized/wcsf_groningen/            output + validation_report.md (git-ignored)
data/figures/wcsf_groningen/                 PNGs from the standardized output (git-ignored)
src/loaders/wcsf_groningen.py                parse the nested ZIPs into one DataFrame
src/converters/wcsf_groningen.py             raw -> standardized format
tests/test_wcsf_groningen_y_axis.py          de-mirroring / handedness regression test
tests/test_wcsf_groningen_conversion.py      quality flags, overlaps, possession, speed, metadata
```

The Phase 1 preview PNGs (drawn from a scratch transform) were replaced by the Phase 2 PNGs listed above.
