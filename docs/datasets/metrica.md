# Metrica Sports sample data

**Tier: not yet assigned.** Competition level and tracking method are unknown (see Provenance).

| | |
|---|---|
| **Source** | Metrica Sports public sample data, https://github.com/metrica-sports/sample-data (GitHub archive of `master`, commit `e706dd506b360d69d9d123d5b8026e7294b13996`, files dated 2021-04-15) |
| **Competition** | **Unknown.** Games 1 and 2 are anonymized (no competition, team or player names). Game 3's metadata says `Competition id="DEMO"`, "Demo" |
| **Professional** | **Unknown** (see Provenance). The README calls the data a sample of Metrica's "Elite data package" |
| **Games (local)** | 3, the full release: Sample Game 1 and 2 (CSV), Sample Game 3 (FIFA EPTS + JSON events) |
| **Tracking** | 25 Hz, normalized 0–1 coordinates on a stated 105 × 68 m pitch. Both teams + ball (x, y only) |
| **`tracking_type`** | `unknown` (Game 3's EPTS metadata says only `Optical`) |
| **All 22 players** | Yes. Every on-pitch player has a position in every frame (no gaps at all). Whether all of those were observed is unknown |
| **Ball** | x, y only. Missing (NaN) in 32–41% of frames. No height, in-play flag or possession |
| **Events** | Yes, all 3 games (1,745 / 1,935 / 3,620), each linked to a tracking frame |
| **Possession** | None per frame. Could only be derived from events |
| **Raw format** | Games 1–2: two CSV files per game (home, away) + events CSV. Game 3: EPTS metadata XML + EPTS tracking text + events JSON |
| **Access / license** | Free download from GitHub. **No license stated.** The README asks: "Please be responsible with the use of this data. If you use it for anything public, please acknowledge the source." Treat as `none stated (do not redistribute)`; credit Metrica Sports in any public use |

## Status

- Downloaded: **yes**, `data/raw/metrica/sample-data-master.zip` (60.8 MB, md5 `261e970da209ef9a7fce9e198e6c8033`), not unpacked in the repo
- Inspected: **yes** (Phase 1, 2026-11-11). Inspection used throwaway scripts outside the repo; no `scripts/inspect_metrica.py` yet
- Standardized: **3 of 3 games** (2026-11-11; see "Games 2 and 3" below). Re-validated after the shared fixes (`main` @ `d88a63e`): **each game 0 FAIL, 11 WARN, 100 PASS** (see "Re-validation after the shared fixes")
- Compared against: `docs/DATA_FORMAT.md`, `src/schema.py`, `scripts/validate_dataset.py` and `src/anomalies.py` on `main` @ `4db3f84`

## Decisions (approved 2026-11-11)

These override the recommendations in §10 where they differ.

| Topic | Decision |
|---|---|
| Parser | Our own (`src/loaders/metrica.py`). No kloppy |
| Inclusion | Include all 3 games. `tracking_type = unknown`. Flag "professional status unverified" in `notes` and in `DATASET_LIST.md` |
| IDs | Game-scoped player and team IDs, plus a new metadata field `id_scope` (`game` / `global`). Metrica = `game` |
| `jersey_number`, `name` | Empty for Games 1–2 |
| Event end time, receiver | Kept in `source_event_qualifiers`. No new columns |
| Substitution overlap | Keep the source's one-frame overlap (12 players on that frame). Don't edit the validator; the user routes a narrow tolerance to its owner |
| Clock | Per-period rule unchanged (0 = first tracking frame). Record each period's kick-off time offset in `metadata.json` |
| Ball when missing | ~~A row with null `x`, `y` and null `in_play`~~. Superseded by the merged format: frames with no tracked ball get **no row**; `z` and `in_play` are null on every row. Never inferred |
| Identical player positions | Not deduplicated. Reported as a warning count |
| Clipping | Record the −0.05 / 1.05 clipping in `metadata.json` `notes` |
| Game 3 `starting` | Unknown (empty), not defaulted |

The format changes proposed after Phase 1 (`id_scope`, a kick-off offset, ball handling) were made in the IDSSE merge (`4db3f84`) as `id_scope` (required), `periods[].kickoff_offset_s`, `periods[].period_start_basis`, and nullable ball `z` / `in_play`.

---

## Phase 2: Game 1 conversion (2026-11-11)

### Conversion rules (`src/converters/metrica.py`, `src/loaders/metrica.py`)

- **Parser:** our own. It reads the zip in place (nothing unpacked) and handles CSV (Games 1–2) and EPTS (Game 3; loader only, Game 3 is not converted yet).
- **IDs:** `game_id` `metrica_sample_game_1`; teams `…_home` / `…_away`; players `metrica_sample_game_1_<side>_<label number>`. `id_scope` = `game`. `source_player_id` = the raw label (`Player11`).
- **players.csv:** `name`, `jersey_number`, `position` empty. `starting` = on the pitch at P1's first frame.
- **Coordinates:** `x = (x − 0.5)·105`, `y = (0.5 − y)·68`, rounded to 0.1 mm (source resolution ≈ 1 mm). Tested against raw on 20,000 random rows: max difference 0.05 mm.
- **Clock:** `timestamp = (frame − first frame of period)/25`; `frame` kept. `period_start_basis` = `first_tracked_frame` for both periods.
- **Kick-off, measured from events and ball:**

| Period | First KICK OFF event | `kickoff_offset_s` | Ball on that frame |
|---|---|---|---|
| 1 | frame 1 | 0.0 | **9.0 m from the centre spot**, at the kicker; reaches the receiver within 2 frames (≈114 m/s). Three away players are already in the home half. The physical kick-off happened before the first tracked frame. Noted, not estimated |
| 2 | frame 72135 | 34.64 | 0.6 m from the centre spot and starts moving (11.7 m/s). The ball is untracked for the 866 frames before it. Events and ball agree |

- **Direction:** home mean x at the kick-off frame, cross-checked with the home goalkeeper's mean x; the converter stops if they disagree. P1 `true`, P2 `false`.
- **tracking.parquet:** 3,190,138 rows; `quality_flag` column present but empty; no `speed` column (none in source).
- **ball.parquet:** 88,251 rows (60.9% of frames); `z` and `in_play` null.
- **events.csv:** 1,745 rows. `timestamp` and `frame` from Start Frame; `source_event_qualifiers` holds `subtype`, `subtypes`, `to`, `to_player_id`, `end_frame`, `end_timestamp` and the source times. The kick-off's `End Frame 0` is treated as missing.
- **anomalies.csv:** from the shared `src/anomalies.py`: 20 position jumps > 50 m/s (4 players) and 122 frozen stretches ≥ 1 s.
- **Warning count in notes:** identical positions of two players on 7,031 frames (7,761 pairs; the 6 substitution overlaps excluded). Not deduplicated.
- **Clipping in notes:** 734 y values of 6 players exactly at −0.05 / 1.05.

### Straight-line motion, compared with IDSSE (corrected 2026-11-11)

**Phase 2 overstated this.** The first figure (52% of moving player steps and 60% of ball steps "exactly straight" in Game 1) used a tolerance of Metrica's 5-decimal rounding: about 3 mm, or ≈ 2 m/s² of acceleration at 25 Hz. Smooth human motion meets that test often, so the figure is not evidence of interpolation by itself.

**A fair comparison** recomputes the statistic on both datasets' standardized output (read-only), with positions on IDSSE's 1 cm integer grid. It counts moving steps (> 1 m/s) whose next step continues exactly straight at constant speed (second difference = 0 cm):

| | IDSSE / TRACAB (7 games) | Metrica G1 | G2 | G3 |
|---|---|---|---|---|
| Players, exactly straight on a 1 cm grid | 12.7–13.0% | **23.0%** | **22.6%** | **21.9%** |
| Ball, exactly straight on a 1 cm grid | 3.4–5.0% | **22.0%** | **21.5%** | **21.8%** |
| Players, \|second difference\| ≤ 1 cm (≤ 6.25 m/s²) | 48–49% | 71% | — | — |

The same test at each source's own rounding limit is not informative. IDSSE's limit is 2 cm (12.5 m/s²), and 87% of its player steps pass it.

**Conclusion:** on a common grid, Metrica's players move in exactly straight lines about **1.7–1.8×** as often as IDSSE's, and its ball **about 4–6×** as often. The pattern is consistent across all three Metrica games. Measured against our only reference (TRACAB), Metrica's motion is unusually smooth. The data cannot tell whether that comes from source-side smoothing or interpolation (the straight stretches have no fixed keyframe rate) or simply from less measurement noise. It is recorded per game in `notes` and not marked in `quality_flag`. **This matters for movement tokenization:** small-scale motion statistics will differ between the two sources for reasons that may come from processing, not play. IDSSE is a single reference provider, so "unusual" means "unusual compared with TRACAB".

### Validation (`scripts/validate_dataset.py`, shared, unmodified)

**At Phase 2 (Game 1, before the shared fixes): FAIL 1 · WARN 10 · PASS 101.** Superseded: the FAIL was the validator issue fixed in `d88a63e`. See "Re-validation after the shared fixes" below. Report: `data/standardized/metrica/validation_report.md`.

| Status | Check | Detail | Assessment |
|---|---|---|---|
| FAIL | event frames exist in tracking | 1,715 of 1,745 | **Validator issue.** It joins event frames to *ball* rows. The 30 missing events (13 challenge, 12 set_piece, 4 card, 1 ball_lost) are on frames with no tracked ball, which by the format have no ball row. All 1,745 event frames exist in `tracking.parquet`. Proposal A below |
| WARN | preferred metadata: competition, season, date, home_team, away_team | missing | Anonymized source; nothing to fill |
| WARN | tracking `speed` column | missing | Not in the source; not computed |
| WARN | player jumps > 12 m/s | 434 of 3.19 M steps (0.014%), max 557 m/s | Source glitches; kept |
| WARN | teleports > 50 m/s | 20 steps, 4 players | Listed in `anomalies.csv` |
| WARN | ball present in tracking frames | 60.9% | Source: ball untracked in 39% of frames |
| WARN | event x/y on the pitch | 5 outside (pitch + 1 m) | Ball-out locations; source values |
| PASS | ≤ 11 per team, 12 only at a substitution boundary | 3 + 3 frames allowed | The one-frame overlap is accepted |
| PASS | direction matches goalkeepers; kick-off offset finite; `period_start_basis` allowed; `id_scope` allowed | | |
| info | **frozen player-time** | **0.32%** of tracked player-time (6.7 of 2,127 player-minutes) in 122 stretches ≥ 1 s | |
| info | ball jumps live / dead | 0 / 154 | Misleading: with `in_play` null, every step counts as "dead". Proposal B |

**y-axis regression test** (`tests/test_metrica_y_axis.py`, all PASS):

- raw Game 3 position labels through `to_metres`: 95% of 21 wide player-periods on the expected side;
- substitutes enter on the same (−y) touchline in raw Game 3 (9 of 10; one ID swap in midfield) and in converted Game 1 (6 of 6);
- events lie a median 0.33 m from the acting player vs 32.7 m if mirrored.

**PNGs** (`data/figures/metrica/`, via `scripts/plot_frame.py`):

- P1 t = 0: the ball is at the kicker, 9 m off-centre;
- P2 t = 34.64: a clean kick-off shape around the centre spot;
- P1 and P2 at t = 1500: mid-game, plausible;
- P1 t = 1868.2: the substitution frame, with 12 home players and two overlapping at (0, −33) on the bench touchline.

`plot_frame.py` crashes on frames with a ball row when `in_play` is null (Proposal C). The kick-off PNGs were drawn with its unmodified `plot()` on a scratch copy of the ball file without the null `in_play` column.

### Re-check of the 23 Phase 1 items against `main` @ `4db3f84`

All are consistent with the merged format, except where a proposal is listed.

| # | Item | Status |
|---|---|---|
| 1, 2 | Corpus fit, `tracking_type` | `unknown` + "professional status unverified" in notes ✓ |
| 3 | `game_id` / `source_game_id` | ✓ |
| 4 | IDs | `id_scope` = `game` ✓. Proposal D (wording) |
| 5, 6 | `jersey_number`, `name`, `position`, `starting` | empty / empty / empty / derived from frame 1 ✓ (Game 3 `starting` will be empty) |
| 7 | Coordinates | ✓, plus the y-axis test the format now requires |
| 8 | Orientation | ✓ validator PASS |
| 9 | Clock | ✓ `kickoff_offset_s` measured, `period_start_basis` = `first_tracked_frame` |
| 10 | `quality_flag` | empty ✓; clipping and identical positions in notes ✓; straight-line motion noted |
| 11 | `speed` | omitted (WARN) ✓ |
| 12 | Substitution overlap | ✓ validator accepts it |
| 13 | Ball | no row when untracked; `z`, `in_play` null ✓. Proposals A, B, C |
| 14 | `possession.csv` | not written ✓ |
| 15–20 | Events | ✓ |
| 21 | `date`, `score` | none for Game 1 ✓ |
| 22, 23 | License, officials | ✓ |
| new | `anomalies.csv` | shared `src/anomalies.py` ✓ |

### Proposed changes to shared files (approved 2026-11-11; routed to the IDSSE agent on `data/shared-fixes`, not made here)

- **A. `scripts/validate_dataset.py` `check_events`:** check event frames against `tracking.parquet` (period, frame), not ball rows. As written, any dataset with untracked-ball frames fails this check.
- **B. `scripts/validate_dataset.py` `check_ball`:** when `in_play` is entirely null, use the branch without an in-play split. For Game 1 that would give 154 jumps > 50 m/s over all steps (≈ 0.18%, WARN) instead of "0 live / 154 dead".
- **C. `scripts/plot_frame.py`:** guard the title's in-play text with `pd.notna(r.in_play)`. `bool(pd.NA)` raises when `in_play` is null.
- **D. `docs/DATA_FORMAT.md` players.csv `player_id`:** the fallback `<game_id>_<home/away>_<jersey>` could read "…_<jersey or the source's per-game player label>". Metrica uses anonymized labels, not jerseys. Wording only.

---

## Games 2 and 3 (2026-11-11)

### Game 3 (EPTS) conversion rules

These are in addition to the Game 1 rules.

- **IDs:** players `metrica_sample_game_3_<P-id>` (e.g. `…_P3578`); `source_player_id` = the P-id. Teams `…_home` = local `FIFATMA`, `…_away` = visiting `FIFATMB`. `id_scope` = `game`, because nothing shows the P-ids hold across games.
- **players.csv:** `starting` = listed in the first `DataFormatSpecification` (frames 1–69661), the source's starting 22. `position` = `position_type` as given. `name` and `jersey_number` are empty: "Player 11" / `ShirtNumber` 11 are anonymized labels, numbered 1–17 and 18–35 contiguously across the teams.
- **Segments:** each of the 11 segments lists the 22 players on the pitch for its frame range, and a player has rows only in their segments. That gives 13 substitutions (3 at half-time, 10 in play). Exactly 11 per team on every frame, with no overlap frames.
- **Track handover:** at the 10 in-play changes the incoming player starts within 0.11 m of the outgoing player's last position, so the source hands the track over. Nine happen at the bench touchline. **One (frame 110299, P3594 → P3699) happens in open play at (2.7, −6.5) m.** It is kept as delivered and noted.
- **Direction:** kick-off positions, goalkeeper side and the EPTS `attack_direction_first_half` all agree (the converter stops otherwise). Home attacks −x in P1 and +x in P2.
- **Metadata:** `score` = `0:2` (from the EPTS metadata). The placeholder values (Competition "Demo", team names "Team A"/"Team B", file name, session start 2019-02-21 03:30 UTC) are recorded in `notes`, not in fields; `date` is empty.
- **Events:** from the JSON; `source_event_id` = `index`; subtypes (null, object or list) are stored as a list of names.

### Results per game

| | Game 1 | Game 2 | Game 3 |
|---|---|---|---|
| Format | CSV | CSV | EPTS + JSON |
| Tracking rows / players | 3,190,138 / 28 | 3,105,436 / 26 | 3,162,742 / 35 |
| Starters | 22 (frame 1) | 22 (frame 1) | 22 (first EPTS segment) |
| Substitutions | 6 (1-frame overlap, identical coordinates) | 4 (same) | 13 (3 at half-time; segment handover) |
| `home_attacks_positive_x` P1 / P2 | true / false | false / true | false / true |
| `kickoff_offset_s` P1 / P2 | 0.0 / 34.64 | 2.0 / 2.0 | 14.4 / 17.12 |
| Ball at the kick-off frame | P1 **9.0 m** off-centre (kick-off before tracking starts); P2 0.6 m | 0.3 m / 0.4 m | 0.9 m / 0.1 m |
| Ball untracked before the kick-off | P2: all 866 frames | 50 / 50 frames | 360 / 428 frames |
| Ball rows (share of frames) | 88,251 (60.9%) | 83,272 (59.0%) | 97,436 (67.8%) |
| Events (of which on frames without a tracked ball) | 1,745 (30) | 1,935 (32) | 3,620 (12) |
| Clipping at −0.05 / 1.05 | 734 y values, 6 players | 11 x + 1,023 y values, 5 players | none |
| Identical positions (frames / pairs) | 7,031 / 7,761 | 5,634 / 6,773 | 6,774 / 7,257 |
| **Frozen player-time** | **0.32%** (6.7 of 2,127 player-min) | **0.23%** (4.8 of 2,070) | **0.29%** (6.2 of 2,108) |
| **Anomalies: jumps > 50 m/s / frozen ≥ 1 s** | **20 / 122** | **75 / 58** | **2 / 18** |
| Player jumps > 12 m/s (share, max) | 434 (0.014%, 557 m/s) | 1,073 (0.035%, 182 m/s) | 763 (0.024%, 53 m/s) |
| Straight steps on a 1 cm grid (players / ball) | 23.0% / 22.0% | 22.6% / 21.5% | 21.9% / 21.8% |
| Ball jumps > 50 m/s (in-play unknown, not split) | 154 of 88,096 steps (max 1,321 m/s) | 121 of 83,104 (max 700 m/s) | 106 of 97,277 (max 500 m/s) |
| Validator (after `d88a63e`) | **0 FAIL, 11 WARN, 100 PASS** | same | same |

The WARNs are the same 11 categories in every game: five metadata fields missing (anonymized source), no `speed`, player jumps > 12 m/s, player jumps > 50 m/s, ball tracked on 59–68% of frames, ball jumps > 50 m/s (in-play unknown, not split), and 5 / 10 / 12 events slightly off the pitch. The y-axis test passes on all three games; events lie a median 0.33 / 0.34 / 0.00 m from the acting player (32.7 / 36.6 / 38.6 m if mirrored). In Game 3 the events sit exactly on the tracked player.

**PNGs** (`data/figures/metrica/`): the kick-off and t = 1500 s of both periods for each game. Game 2 P1 / P2 and Game 3 P2 show clean kick-off shapes with the ball at the centre spot. In Game 3 P1 the ball is 0.9 m from the centre and both teams are in their own halves. They were rendered with the unmodified `plot()` on a scratch copy without the null `in_play` column, before fix C was merged. Since `d88a63e`, `scripts/plot_frame.py` renders Metrica frames directly (checked on Game 2's kick-off).

### Re-validation after the shared fixes (`main` @ `d88a63e`, 2026-11-11)

`data/metrica` was rebased onto `main` with fixes A–D. The standardized output was not regenerated, because the converter is unchanged and fix D only changes wording.

| | Game 1 | Game 2 | Game 3 |
|---|---|---|---|
| Validator | **0 FAIL · 11 WARN · 100 PASS** | **0 FAIL · 11 WARN · 100 PASS** | **0 FAIL · 11 WARN · 100 PASS** |
| Event frames found in tracking (fix A) | 1,745 of 1,745 | 1,935 of 1,935 | 3,620 of 3,620 |
| **New WARN:** ball jumps > 50 m/s, in-play unknown, not split (fix B) | 154 of 88,096 steps (0.17%), max 1,321 m/s | 121 of 83,104 (0.15%), max 700 m/s | 106 of 97,277 (0.11%), max 500 m/s |

- **The event-frame FAIL is gone.** Every event frame is now checked against tracking frames.
- **The new WARN is fix B working as intended.** Before, these steps were all counted as "dead" because `in_play` is null, so the check never warned. They are single-frame ball jumps between consecutive tracked frames, e.g. Game 1's first frames, where the ball goes from the kick-off taker to the receiver. Without an in-play flag, live-ball glitches can't be told apart from dead-ball resets. **They are kept as delivered, not smoothed or removed.**
- The other 10 WARNs, frozen player-time (0.32% / 0.23% / 0.29%) and anomaly counts are unchanged.
- Tests: `tests/test_validate_dataset.py` passes 7 of 7; `tests/test_metrica_y_axis.py` passes 3 of 3.

## Summary of findings

- Games 1 and 2 are the main format. Game 3 has the same coordinate convention in a different container, plus richer metadata: stable player IDs, positions and substitution segments.
- Coordinates: x = 0 → 1 left to right; y = 0 → 1 **top to bottom** (README). Convert with `x_m = (x − 0.5) × 105` and `y_m = (0.5 − y) × 68`. The y flip is needed, and its direction is checked against Game 3's position labels (see §2).
- 25 Hz in all games (`Time [s] = Frame × 0.04` exactly; EPTS `FrameRate` 25). Frame numbers run on through half-time without a gap.
- Missing players are `NaN` only before a player comes on or after they go off. **No player has a gap while on the pitch.** The ball is `NaN` in 32–41% of frames.
- Player "numbers" look like **anonymized labels, not real shirt numbers** (see §4).
- **kloppy 3.19.1 loads all three games, but it is not safe to use as-is.** Its CSV loader flips y while its EPTS loader doesn't. Its CSV timestamps are off by one frame. It sets `starting=True` for every EPTS player. Its event loader relabels and splits events and inverts who committed fouls. Recommendation: write our own parser (§9).

---

## 1. Files and fields

```text
sample-data-master/
├── README.md
├── documentation/events-definitions.pdf          event type/subtype definitions (7 pages)
└── data/
    ├── Sample_Game_1/
    │   ├── Sample_Game_1_RawTrackingData_Home_Team.csv   32.8 MB
    │   ├── Sample_Game_1_RawTrackingData_Away_Team.csv   32.8 MB
    │   └── Sample_Game_1_RawEventsData.csv               1,745 events
    ├── Sample_Game_2/   (same three files)                1,935 events
    └── Sample_Game_3/
        ├── Sample_Game_3_metadata.xml    FIFA EPTS metadata
        ├── Sample_Game_3_tracking.txt    FIFA EPTS tracking, 53.4 MB
        └── Sample_Game_3_events.json     3,620 events
```

### Games 1 and 2: tracking CSV (one file per team)

Three header rows, then one row per frame:

| Row | Content |
|---|---|
| 1 | Team label (`Home` / `Away`) above each player's x column |
| 2 | A number above each player's x column (11, 1, 2, … for home; 25, 15, 16, … for away). Not labelled in the file. See §4 |
| 3 | `Period, Frame, Time [s], Player11, , Player1, , …, Ball, ` (each player has an x column and an unnamed y column) |

- Data columns: `Period` (1/2), `Frame` (1…N), `Time [s]`, then x, y per player, then ball x, y.
- **Home and away files align exactly:** same number of rows, and identical `Period`/`Frame`/`Time` on every row. The **ball columns are duplicated** in both files and are identical (NaN-aware) on every frame.
- Each file lists only players who appear: Game 1 14 + 14, Game 2 14 + **12**.
- **Header quirk:** Game 2 away has `Player 26` (with a space). All other labels are `PlayerN`.
- Values are given to 5 decimals (≈ 1 mm on a 105 m pitch). Missing = the literal string `NaN`.

### Games 1 and 2: events CSV

`Team, Type, Subtype, Period, Start Frame, Start Time [s], End Frame, End Time [s], From, To, Start X, Start Y, End X, End Y`

- `Team` is `Home`/`Away`. `From`/`To` are the tracking labels (`Player19`).
- `Subtype` holds several subtypes joined with `-` (e.g. `HEAD-ON TARGET-GOAL`).

### Game 3: EPTS metadata (XML)

- `GlobalConfig`: `TrackingType` = `Optical`, `ProviderName` = `Metrica Sports`, `FrameRate` = 25, and period boundary frames (`first_half_start` = 1, `first_half_end` = 69661, `second_half_start` = 69662, `second_half_end` = 143761; extra-time fields empty). `FileName` = `game_DEMO_1002_FIFATMA_FIFATMB_MetadataFifaFormat`, `FileDate` = 2020-05-08.
- `Session`: `Start` = `2019-02-21T03:30:07.000Z`, score `0`–`2` (local `FIFATMA` vs visiting `FIFATMB`), `FieldSize` 105 × 68, `Competition` "Demo".
- `Teams`: `FIFATMA` "Team A" (`attack_direction_first_half` = `right_to_left`), `FIFATMB` "Team B" (`left_to_right`).
- `Players`: 35 (17 + 18). Each has an `id` (`P3568`…`P3700`), a `Name` ("Player 11"), a `ShirtNumber`, and `position_type` (e.g. `Right Back`, `Attacking Left Midfielder (4,5)`). `position_x`/`position_y` are **formation template slots, not tracking**.
- `Devices`: one position sensor, channels x and y, unit `normalized`. No speed, distance or ball z channel.
- `DataFormatSpecifications`: **11 frame ranges, each with its own column layout** (22 player slots + ball x, y). A new range starts at every substitution, so the line layout changes mid-file.

### Game 3: EPTS tracking (text)

One line per frame: `frame:x,y;x,y;…(22 players):ball_x,ball_y`. Player order comes from the matching `DataFormatSpecification`. Frames 1–143761, contiguous; all lines parse against their segment.

### Game 3: events (JSON)

`{"metadata": [type/subtype dictionary], "data": [3620 events]}`. Each event has `index`, `team {name,id}`, `type {name,id}`, `subtypes` (null, an object, or a list), `start {frame,time,x,y}`, `end {frame,time,x,y}`, `period`, `from {name,id}`, `to`. Player and team IDs match the metadata.

### How the three games differ

| | Games 1, 2 | Game 3 |
|---|---|---|
| Container | 2 tracking CSV + events CSV | EPTS XML + EPTS text + events JSON |
| Player IDs | Per-game labels (`Player11`) | `P35xx` IDs + label name + `ShirtNumber` |
| Positions | None | `position_type` per player |
| Substitutions | Implicit: column becomes non-NaN / NaN; **1-frame overlap** | Explicit segment changes in metadata; no overlap |
| Period boundaries | From the `Period` column | In metadata (and matching the file) |
| Score, date | Not given | Given (0–2; session start 2019-02-21 03:30 UTC) |
| Event vocabulary | No `CARRY` | Adds `CARRY` (1,395 events; not defined in the PDF) |
| Coordinate clipping | Values clipped at −0.05 / 1.05 | No clipping seen |

---

## 2. Coordinate system and orientation

| | Source | Standard |
|---|---|---|
| Units | normalized, 0–1 on each axis (EPTS unit `normalized`) | metres |
| Origin | top-left corner, (0.5, 0.5) = kick-off spot (README) | centre spot |
| x | 0 → 1 left to right, along the length | −52.5 → +52.5 |
| y | 0 → 1 **top to bottom**, across the width | −34 → +34, +y up |
| Pitch | 105 × 68 m (README for Games 1–2; EPTS `FieldSize` for Game 3) | as stated |

**Conversion:** `x_m = (x − 0.5) × 105`, `y_m = (0.5 − y) × 68` (y is flipped). Events use the same normalized frame and are converted the same way.

**Evidence for the y direction.** The README states (0,0) top-left and (1,1) bottom-right. This was checked independently in Game 3: under that convention, a player's right side, facing their attacking direction, is +y when attacking +x. 13 of 14 wide players (full-backs and wide midfielders) are on the side their `position_type` implies in raw y. Example: Team B attacks left→right in P1, and its Right Back has mean y = 0.78 and its Left Back 0.20. The exception is one substitute labelled "Attacking Left Midfielder" (mean y 0.58 in P2). For Games 1 and 2 there are no positions to test. They agree with Game 3 in that substitutes enter at (0.5, ≈1.0) in all three games, which is the same touchline. That is consistent with one convention across files, but it is not proof. **kloppy's CSV loader flips y the other way** (see §9).

**Orientation (not normalized; teams swap at half-time in every game).** Derived from goalkeeper and team mean x per period, and in Game 3 checked against the metadata:

| Game | `home_attacks_positive_x` P1 | P2 | Evidence |
|---|---|---|---|
| 1 | `true` | `false` | home GK (Player11) mean x 0.125 in P1, 0.905 in P2 |
| 2 | `false` | `true` | home GK mean x 0.872 in P1, 0.123 in P2 |
| 3 | `false` | `true` | Team A (local) `attack_direction_first_half = right_to_left`; Team A GK at x = 0.847 on frame 1 |

"Home" in Game 3 = the EPTS local team (`idLocalTeam`). kloppy makes the same assumption.

**Out-of-range values (kept, not errors).** About 0.1–0.7% of player coordinates (per axis and team) lie outside [0, 1], up to 5% beyond the lines. In Games 1 and 2 the extreme values are **exactly −0.05 and 1.05** (G1: 734 y values; G2: 11 x and 1,023 y values), so the source appears to **clip** positions 5% outside the pitch. Game 3 has no clipping (min y −0.078). Event coordinates also go slightly outside [0, 1] (e.g. ball-out end points). A handful of exact `0` values exist (≤ 10 per team per game). They are consistent with 5-decimal rounding near a line and are not a missing-value code (missing is `NaN`).

## 3. Frame rate and time

- **25 Hz.** Games 1–2: `Time [s] == Frame × 0.04` on every row (max error 9e-13). Game 3: EPTS `FrameRate` 25, event `time == frame × 0.04` for all events. Frame numbers are contiguous (step 1) in all three files.
- Positions really change on almost every frame: only 0.5–0.7% of player steps have zero displacement (Games 1–2). Whether the source smoothed or interpolated to reach 25 Hz is **unknown**.
- **The source clock is game-continuous, not per period.** Frame numbers and `Time [s]` run straight through half-time with no gap: the half-time break is cut out, and P2's first frame is P1's last frame + 1. Per-period timestamps must therefore be computed: `(frame − first frame of period) / 25`.
- **Period boundaries:**

| Game | P1 frames | P1 length | P2 frames | P2 length | First kick-off after period start |
|---|---|---|---|---|---|
| 1 | 1–71268 | 47.5 min | 71269–145006 | 49.2 min | P1 0.0 s, P2 **34.6 s** |
| 2 | 1–67941 | 45.3 min | 67942–141156 | 48.8 min | P1 2.0 s, P2 2.0 s |
| 3 | 1–69661 | 46.4 min | 69662–143761 | 49.4 min | P1 14.4 s, P2 17.1 s |

  A period's first frame is **not** the kick-off. Tracking starts up to 35 s before it. This fits `DATA_FORMAT.md` (period start = first tracking frame) but should be noted. Game 3's metadata boundaries match the file and the event `period` values exactly.
- No extra time and no events outside the tracking range in any game, so no negative event timestamps arise.

## 4. Player and team IDs

- **Teams:** Games 1–2 only have `Home` / `Away`. Game 3 has `FIFATMA` "Team A" / `FIFATMB` "Team B", which are placeholders. No real team identity in any game, and no way to tell whether games share teams.
- **Players, Games 1–2:** a per-game label `PlayerN` and the number N in header row 2. Stable within a game, with exactly one column per player. **There is no evidence that `Player11` in Game 1 is the same person as `Player11` in Game 2.**
- **Players, Game 3:** `P35xx`/`P36xx` IDs, stable within the game, with `Name` "Player N" and `ShirtNumber` N.
- **The numbers are almost certainly anonymized labels, not real shirt numbers** (unconfirmed). In both CSV games the home team is numbered exactly 1–14 with the goalkeeper as 11, and the away team 15–28 with the goalkeeper as 25. In Game 3 Team A is 1–17 (GK 11) and Team B 18–35 (GK 28). Real squads don't number contiguously across two teams, or identically in two different games.
- **Positions:** Game 3 only (`position_type`: Goalkeeper, Right Back, Left Center Back (4), …). None in Games 1–2.
- **Starting XI** is not stated in Games 1–2. It can be derived from presence at frame 1 (exactly 11 per team in every game). In Game 3 it is the first `DataFormatSpecification`.
- **Substitutions** (no substitution events in any game):

| Game | Home / local | Away / visiting |
|---|---|---|
| 1 | 3 (one in P1 at frame 46706, two in P2) | 3 (P2) |
| 2 | 3 (P2) | 1 (P2) |
| 3 | **6** (2 at half-time) | **7** (1 at half-time) |

  - Games 1–2: at the substitution frame **both** players have a row at **identical coordinates**, at the halfway line on the y ≈ 1 touchline, so that team has 12 players for exactly one frame (G1: 6 frames, G2: 4). Otherwise exactly 11 per team.
  - Game 3: segments don't overlap. The incoming player starts within 0.002 normalized units (≈ 0.1 m) of the outgoing player's last position, and there are always exactly 11 per team.
- All listed players appear in tracking (no unused substitutes in the files).
- **Match officials:** not present in any file.

## 5. Missing tracking

- Representation: the literal `NaN` in CSV and EPTS, always for x and y together. No zeros or blanks are used for missing values.
- **Players:** `NaN` only outside a player's on-pitch interval. **Zero gaps inside any on-pitch interval in all three games.** Every on-pitch player has a position on every frame.
- **Ball:** `NaN` in **56,755 frames (39.1%)** in G1, **57,884 (41.0%)** in G2 and **46,325 (32.2%)** in G3. G1: 155 runs (median 7.8 s, max 132 s, 55 shorter than 1 s). G2: 169 runs (median 5.1 s). The missing ball is mostly dead-ball time, but not only that: 72% (G1) and 57% (G2) of NaN-ball frames fall inside dead-ball spells derived from events, leaving 16,072 and 24,851 NaN frames during apparent live play. **NaN therefore cannot serve as an in-play flag.**
- **Quality signals:**
  - **Duplicated positions:** in 4.9% (G1), 4.0% (G2) and 4.7% (G3) of frames, two different players have exactly the same (x, y), sometimes from opposite teams. This is consistent with occlusion merging (unconfirmed).
  - **Ball snapped to a player:** the ball equals some player's exact position in 0.9% / 0.4% / 0.4% of ball frames.
  - **Speed glitches:** single-frame player steps > 12 m/s: G1 434 of 3.19 M (0.014%, max 557 m/s), G2 1,073 of 3.11 M (0.035%, max 182 m/s), G3 763 of 3.16 M (0.024%, max 53 m/s). They are spread through the match. G1's largest (up to 22 m in one frame) are in the first second of P2. Ball step speed max 1,321 m/s (G1).
  - Median player step speed 1.4–1.5 m/s and p99.9 ≈ 8 m/s are plausible.
- The source gives **no per-frame quality indicator** (no estimated or interpolated flag).

## 6. Ball

- `x`, `y` only (normalized, same frame as players). **No `z`, no in-play status, no possession** in any game. kloppy confirms (`ball_z` None, `DatasetFlag(0)`).
- Missing in 32–41% of frames (§5).

## 7. Events

- **Types (all games):** `PASS`, `CARRY` (Game 3 only), `RECOVERY`, `BALL LOST`, `CHALLENGE`, `SET PIECE`, `BALL OUT`, `SHOT`, `FAULT RECEIVED`, `CARD`. Subtypes per the PDF (e.g. `INTERCEPTION`, `THEFT`, `HEAD`, `CROSS`, `GOAL KICK`, `KICK OFF`, `ON TARGET`, `GOAL`, `WON`/`LOST`, `RETAKEN`, `END HALF`).
- **Timing:** each event has a start and end **frame** on the tracking frame numbering. `Start/End Time [s]` = frame × 0.04, also game-continuous. The README says tracking and events are synchronized, and the data supports it: event start locations are a median **0.39 m** (G1), **0.38 m** (G2) and **0.10 m** (G3) from the tracked ball at the event's start frame (p90 1.2–1.6 m). Comparing against mirrored coordinates gives ~59 m, so **events are not direction-normalized**. They are in the same orientation as tracking.
- **Linkage:** every `From` player is on the pitch for their team at the event's start frame (all games). All `To` labels exist. Every event's `Period` matches the tracking period at its start frame.
- **Not usable as-is:**
  - G1's first `KICK OFF` row has `End Frame = 0`, `End Time = 0` (end before start). Treat as missing.
  - Kick-offs and some set pieces have NaN start coordinates (G1 81, G2 86, G3 91 events). Many events have NaN end coordinates.
  - CSV events have **no event ID**.
  - `CARRY` (Game 3) is not defined in the PDF.
  - `CARD` doesn't say yellow or red in the type. The subtype does (`YELLOW`).
- **Meaning to keep in mind:** `FAULT RECEIVED` is logged on the player who **was fouled** (PDF: "A fault is committed on the player in possession"). `BALL OUT` with subtype `GOAL` is an own goal.
- No substitution events, no retractions, no events outside tracking.

## 8. Provenance

| Question | Finding |
|---|---|
| Who produced it | Metrica Sports (README; EPTS `ProviderName`) |
| How | **Unknown.** Game 3's EPTS metadata says `TrackingType = Optical`, which rules out wearables for that game but doesn't distinguish in-stadium multi-camera from video-derived. No method is stated for Games 1–2 |
| Indirect clues (not proof) | No player ever has a gap, so either full-pitch coverage or source-side infilling. Identical positions for two players in ~4–5% of frames, consistent with occlusion merging. Positions clipped at 5% outside the pitch (Games 1–2) |
| Competition / level | **Unknown.** All games are anonymized. Game 3 is "Demo". Halves of 45–49 min suggest full-length adult (or U19) matches. Game 3 has **6 and 7 substitutions per team**, more than official competitions allowed in 2019 (3) or allow since 2020 (5), so Game 3 is probably a friendly or a competition with non-standard rules (unconfirmed). Games 1–2 have ≤ 3 subs per team, consistent with an official match but not proof |
| Date | Games 1–2: none. Game 3: session start `2019-02-21T03:30:07Z`. Local date unknown (03:30 UTC falls on 20 Feb in the Americas), and the file is a "DEMO" export, so it may not be reliable |
| Same teams across games? | Unknown |

## 9. Third-party loaders (checked 2026-11-11)

kloppy **3.19.1** installs cleanly on **Python 3.14.8** (pure Python + lxml 6.1.3; pandas needed for `to_df`). It was tested in a throwaway venv outside the repo. The repo venv and `requirements.txt` are untouched. floodlight and fast-forward-football don't install on 3.14 (see CLAUDE.md).

| Check | `load_tracking_csv` (G1, G2) | `load_tracking_epts` (G3) | `load_event` (G3 JSON) |
|---|---|---|---|
| Loads | yes (~10–12 s per game) | yes | yes. **No loader for the CSV events of G1–G2** |
| Invented zeros for missing values | **none.** NaN pattern identical to raw for every player and the ball | **none** | n/a |
| Invented possession | none (`ball_owning_team` None, flags 0) | none | **sets `ball_owning_team` on 3,258 of 3,594 events** (= the event's team; inferred, not source) |
| x | identical to raw | identical | identical (except the synthetic events below) |
| **y** | **`1 − raw y`**, with the default **and** with `coordinates="metrica"`, while labelled "top-left origin, top-to-bottom". Contradicts the README and kloppy's own EPTS loader | identical to raw | identical to raw |
| Timestamps | **first frame of each period = 0.04 s** (period start set to `(first frame − 1)/25`): one frame off our convention | first frame = 0 ✓ | absolute time matches raw |
| Units | stays normalized 0–1 unless converted; no speed in source (`_s`/`_d` all null) | same | same |
| Player fields | IDs `home_11` from header row 2; `starting = False` for all (a default, not data); no positions | **`starting = True` for all 35 players** (hard-coded; kloppy's source comments "Not sure if this is correct"); `position_type` reduced to GK / Unknown | — |
| Events | — | — | **90 `SET PIECE` rows dropped** (turned into qualifiers on 101 events); **`BALL LOST` → `PASS`** (288); **`BALL OUT` → `PASS` + a synthetic `BALL_OUT`** with the same ID at the end time and place (+64 events); **`FAULT RECEIVED` → `FOUL_COMMITTED`** with the **fouled** player as actor (12 of 12, meaning inverted); `CHALLENGE`, `CARD` → `GENERIC` |

**Recommendation: don't use kloppy for Metrica.** All three raw formats are simple, and the inspection already parses them exactly. Write `src/loaders/metrica.py` with a CSV path and an EPTS path that follows the per-segment layouts, plus a JSON event reader.

## 10. Fit with DATA_FORMAT.md (DRAFT): gaps and recommendations

Items that **need your decision** are in bold.

| # | Topic | Metrica situation | Recommendation |
|---|---|---|---|
| 1 | **Corpus fit** | Professional status and competition unknown; Game 3 is a "Demo" with 6–7 subs per team | **Include, but record in metadata/notes and DATASET_LIST that level and provenance are unverified. Tier decision is yours** |
| 2 | `tracking_type` | EPTS says `Optical`; nothing for G1–2 | `unknown` for all 3. Put "EPTS TrackingType: Optical" in `notes`. Change only if you can confirm the method from Metrica |
| 3 | `game_id` / `source_game_id` | No source game IDs (G3 has a file name `game_DEMO_1002_…`) | `metrica_sample_game_1/2/3`; `source_game_id` = folder name `Sample_Game_N`; G3 file name in `notes` |
| 4 | **`player_id` / `team_id`** | IDs are per-game, anonymized labels; the format's fallback `<game_id>_<home/away>_<jersey>` assumes a real jersey number | **Game-scoped IDs for every Metrica game: `metrica_sample_game_1_home_11` (CSV) and `metrica_sample_game_3_P3578` (EPTS); teams `metrica_sample_game_N_home/away`. Small wording change to DATA_FORMAT: the fallback uses "the source's per-game player label (e.g. jersey)", and anonymized IDs must be game-scoped** |
| 5 | **`jersey_number`, `name`** | Numbers look anonymized; names are placeholders ("Player 11") | **Leave both empty. Keep the label in `source_player_id`; explain in `notes`** |
| 6 | `position`, `starting` | G3 has `position_type`; starting XI is implicit | `position` = `position_type` as given (G3), empty for G1–2. `starting` = present on the first frame of P1 (G1–2) or in the first EPTS segment (G3). Basis in `notes` |
| 7 | Coordinates | Normalized, top-left origin, y down, 105 × 68 | `x_m = (x − 0.5)·105`, `y_m = (0.5 − y)·68`; `pitch_length_m` 105, `pitch_width_m` 68. Note that metres depend on the stated pitch size |
| 8 | Orientation | Not normalized; swaps at half-time | `periods` as in §2; converter checks GK side against kick-off / EPTS metadata and stops on disagreement (as IDSSE does) |
| 9 | Time | Source clock game-continuous; periods start before kick-off | `timestamp = (frame − first frame of period)/25`; never use `Time [s]` directly. Note the pre-kick-off lead (up to 34.6 s) |
| 10 | `quality_flag` | No source indication; clipping at ±0.05 (G1–2); duplicated positions; glitches | Leave **empty** (not `measured`, because the source doesn't describe its feed as observed). Record clipping, duplicates and glitches in `notes`. Keep values as delivered (no smoothing) |
| 11 | `speed` | Not in source | Leave empty. Do not compute |
| 12 | Substitution overlap frame (G1–2) | Outgoing and incoming player share one frame at identical coordinates (12 players) | Keep as delivered; note in `notes`. **The validator must not fail a frame with 12 players per team.** Flag to the IDSSE agent |
| 13 | `ball.parquet` | x, y only; NaN 32–41% | Rows only where the ball is present; `z`, `in_play`, `possession_team_id` empty. Don't derive `in_play` from NaN |
| 14 | `possession.csv` | Nothing per frame | Skip (OPTIONAL). Deriving from events would be interpretation |
| 15 | `events.csv` timing | Frames on the tracking numbering | `timestamp` from `Start Frame` with the tracking formula; `frame` = `Start Frame` |
| 16 | `event_type`, qualifiers | CSV subtypes joined by `-`; JSON subtypes null/object/list | `event_type` = snake_case `Type`; `source_event_type` = `Type`; `source_event_qualifiers` = JSON with `subtypes` as a list, `to` (receiver), `end_frame` and `end_time` |
| 17 | **End time and receiver** | Every event has an end frame; passes have a receiver | **Open: keep them in `source_event_qualifiers` (no schema change; my recommendation), or add OPTIONAL `end_frame` / `end_timestamp` / `receiver_player_id` columns to events.csv** |
| 18 | `source_event_id` | G3 has `index`; CSV has none | G3: `index`. CSV: empty (don't make IDs up); event row order is kept |
| 19 | `outcome` | Outcomes are buried in subtypes (`WON`, `GOAL`, `SAVED`, …) | Leave empty. Subtypes stay in qualifiers until a shared vocabulary exists |
| 20 | Invalid values | G1 kick-off `End Frame = 0`; NaN event coordinates | Treat as missing (empty), never 0 |
| 21 | `date`, `score` | G3 only; date's local day uncertain | `date` empty; raw session start in `notes`. `score` = "0-2" for G3 (from metadata), empty for G1–2 |
| 22 | `license` | None stated | `none stated (do not redistribute); README asks to acknowledge Metrica Sports in public use` |
| 23 | Officials | Not tracked | Nothing to drop. Note "officials not present in source" |

## Quality notes

- No player gaps while on the pitch, and no frame gaps. The ball is missing in a third or more of frames.
- Identical positions for two players in ~4–5% of frames, and rare single-frame jumps (≤ 0.035% of steps). Keep them; don't smooth.
- Positions are clipped at 5% outside the pitch in Games 1–2.
- Player numbers and names are anonymized. Nothing links players or teams across games.
- Only 3 games, of unknown level. Game 3 has unusually many substitutions.

## Files

```text
data/raw/metrica/sample-data-master.zip   the GitHub archive, exactly as downloaded (git-ignored, read only)
data/standardized/metrica/                output for all 3 games + validation_report.md (git-ignored)
data/figures/metrica/                     PNGs from scripts/plot_frame.py (git-ignored)
src/loaders/metrica.py                    parse CSV (Games 1-2) and EPTS (Game 3) straight from the zip
src/converters/metrica.py                 raw -> standardized format, all 3 games
tests/test_metrica_y_axis.py              y-direction regression test
```

No cache is needed: the loader reads the zip in ~1 s per game.

```bash
.venv/bin/python src/loaders/metrica.py                    # summary of all 3 games
.venv/bin/python src/converters/metrica.py --game 1 --game 2 --game 3   # ~30 s per game
.venv/bin/python scripts/validate_dataset.py --dataset metrica
.venv/bin/python tests/test_metrica_y_axis.py
```

## Getting the raw data

Download the repository archive from https://github.com/metrica-sports/sample-data (Code → Download ZIP, branch `master`) and save it unchanged as `data/raw/metrica/sample-data-master.zip`. The archive comment holds the commit hash (`e706dd5…`). Unpack only into `data/cache/metrica/`.
