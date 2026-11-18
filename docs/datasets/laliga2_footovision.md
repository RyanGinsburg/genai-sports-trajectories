# LaLiga 2 / Footovision (Gómez-Jordana et al.)

**PARKED — secondary, not converted (2 of 5 matches tracked, video-derived tracking, synthetic ball, inferred yards and y-flip, home/away unknown)**

**Tier 2: secondary.** Decided 2026-11-11 after Phase 1: parked, no converter, no
schema change. Only 2 of the 5 matches have player tracking. The tracking is
video-derived by the provider's own description, with held positions for
goalkeepers far from play and no per-row quality flag. The ball is synthetic
(interpolated between event locations). Coordinates are very likely in yards
with a mirrored y-axis. Home/away is unknown, and the frozen schema requires it.
The open decisions for a later revisit are listed under
[Open decisions](#open-decisions-if-revisited).

| | |
|---|---|
| **Source** | Mendeley Data: Gómez-Jordana, Milho, Ric, Amaro e Silva & Passos (2020), "Changes in landscapes of passing opportunities along a set of competitive football matches", V1, https://doi.org/10.17632/r4k9w8dhzc.1 |
| **Paper** | Gómez-Jordana, Amaro e Silva, Milho, Ric & Passos (2021), "Illustrating changes in landscapes of passing opportunities along a set of competitive football matches", *Scientific Reports* 11, https://doi.org/10.1038/s41598-021-89184-6 (PMC8105376) |
| **Competition** | Spanish second division (Segunda División), 2017/18 (paper). Not stated in the files |
| **Professional** | Yes |
| **Games (local)** | 5 matches (source game ids 292, 315, 323, 329, 351), one focus team (`554`) against 5 different opponents. **Player tracking for only 2 (329 = "4th game", 351 = "5th game")**. 315 and 323 have a ball file but no player positions; 292 has events only |
| **Tracking** | Footovision (Paris). The paper says "recorded at 25 fps by an opto-tracking system", with no further detail. Footovision describes its product as tracking from broadcast video. Exactly 25 Hz, positions change every frame |
| **`tracking_type`** | **`unknown`** (recommended). Video-derived per the provider, but broadcast vs. tactical camera is not established (see Provenance) |
| **All 22 players** | In the 2 tracked games: all 22 in every frame, no gaps. Whether off-screen positions were estimated is **unknown**: there is no flag |
| **Ball** | `x`, `y` only (no `z`, no in-play flag). **Synthetic**: a straight-line interpolation between event locations, not tracked. Plus a per-frame `team_id` |
| **Events** | Yes, all 5 games (1,856–2,472 per game). Frame-linked (`start_frame`/`end_frame`) on the tracking clock |
| **Raw format** | CSV (`;`-separated, except game 292's `events.csv`, which is `,`-separated). One zip, 66.6 MB (63.5 MiB) |
| **Access / license** | Free download from Mendeley Data. **CC BY 4.0**: cite the dataset and the paper above. No `SOURCE.txt` exists in `data/raw/laliga2_footovision/`, so no further terms were found |

## Status

- Downloaded: **yes**, `data/raw/laliga2_footovision/r4k9w8dhzc-1.zip` (sha256 `6ad2dc2e…6f7892c37`). Unpacked read-only to `data/cache/laliga2_footovision/unzipped/`
- Inspected: **yes** (Phase 1, 2026-11-11), all 5 games. Main test: the "4th game" (329), the first with tracking
- Standardized: **no. Parked** (2026-11-11): not converted, no converter written
- y-axis: **raw y is mirrored** relative to our convention (flip needed). Evidence: left/right position labels (below). No regression test yet (no converter)
- Units: **very likely yards**. Three independent indications, but no source statement (below)

## Files and fields

The zip contains one folder per match (`1st game` … `5th game`) and lookup tables at the root:

| File | Content |
|---|---|
| `event_types_with_description.csv` | `event_id;name;Description`: 22 types. Negative = fouls/cards (−11 FOUL CONTACT … −1400 FOUL REFEREE RED CARD); 0 DRIVE, 1 PASS, 2 CROSS, 3 FREE KICK, 4 SHOT, 5 THROW IN, 6 HEADER, 7 CORNER, 11 GOAL KICK, 12 KICK OFF, 13 FOUL KICK, 50 BALL RECOVERY, 1000 GOAL. A copy also sits in `1st game/` (identical) |
| `attack_type.csv` | 0 TRANSITION, 1 POSITIONAL ATTACK, 2 DIRECT PLAY, 3 COUNTERATTACK, 4 FAST ATTACK (with French names) |
| `defense_type.csv` | 0 TRANSITION, 1 HIGH PRESSING, 2 MEDIUM RETREAT, 3 OWN FIELD RETREAT, 4 INTENSIVE RETREAT |
| `player_line_type.csv` | 0 UNDEFINED, 1 KEEPER, 2 DEFENDER, 3 MIDFIELD, 4 ATTACKER |
| `player_wing_type.csv` | 0 AXIAL, 1 LEFT WING, 2 RIGHT WING |
| `<game>/game_details.csv` | One row: `id`, `pitch_length`, `pitch_width`, `video_fps` (25), `time` (kick-off clock time, e.g. `19:30:00`), and per half `htN_frame_start`, `htN_frame_end`, `kick_off_htN`, `last_event_htN` (ht3/ht4 empty). `name` and `date` are **empty** |
| `<game>/teams_details.csv` | Two team ids; `name` empty (game 315 has no `name` column) |
| `<game>/players_details.csv` | `player_id`, `name` (**empty**), `team_id`, `frame_start`, `frame_end` (on-pitch span), `position_line`, `position_wing`. **Game 329 has line = wing = 0 (UNDEFINED) for every player.** No jersey numbers |
| `<game>/players_positions.csv` | **Tracking**, only games 329 and 351: `frame;time;id;x;y`, one row per player per frame. `time` = `frame` / 25 exactly |
| `<game>/ball_positions_and_game_context.csv` | Games 315, 323, 329, 351: `frame;time;x;y;team_id` |
| `<game>/events.csv` | `start_x, start_y, end_x, end_y, event_type_id, player_id, target_player_id, start_frame, end_frame, team_id, success` |
| `<game>/dynamic_events.csv` | Three stacked sub-tables, each with its own header line: "competitive units info", "attack sequences info", "defense sequences info". These are analyst-style tactical labels (`attack_type_id`, `sequence_type_id`, with no lookup table for the latter). Not tracking |

Parsing quirks: trailing `;` on every line (games 315–351); lookup tables are quoted.

**Completeness.** Each game has both halves in its frame metadata. For the two
tracked games, tracking covers each half from `htN_frame_start` to `htN_frame_end`
(kick-off to end: 46.6 / 48.8 min in 329, 45.8 / 49.8 min in 351), so both are
complete matches. Note that `ht1_frame_end` is inclusive but `ht2_frame_end` is
exclusive in the tracking: the last tracked frame is `ht2_frame_end − 1`, while
the ball file includes `ht2_frame_end`.

## Why the download is only ~63 MB

The zip is 66.6 MB (63.5 MiB) and unpacks to 268 MB. **248 MB of that is the two
`players_positions.csv` files** (121 MB and 127 MB, compressing 4:1 to 30–31 MB
each). Each of the four ball files is about 4.8 MB. Within the two tracked games
nothing is trimmed or subsampled: every frame of both halves at 25 Hz, 22 players.
The size is small because **3 of the 5 matches have no player tracking in the
release**, although the paper's heat maps use positional data from all 5 matches.
The authors' GitHub repo (https://github.com/luisjordana/landscape-passing-opportunities)
holds only a 3-minute sample of game 351. It is identical row for row to the
Mendeley file (99,022 player rows and 4,501 ball rows, all equal).

## Coverage (games 329 and 351)

| | 329 ("4th game") | 351 ("5th game") |
|---|---|---|
| Frames (both halves) | 147,472 | 155,513 |
| Player rows | 3,244,390 | 3,421,292 |
| Players per frame | 22 in 147,466 frames; 23 in 6 | 22 in 155,507; 23 in 6 |
| Per team | 11, or 12 on 3 frames (substitution boundaries) | same |
| Gaps inside halves / duplicates / NaN | none / none / none | none / none / none |
| Players (team 554 + opponent) | 14 + 14 | 14 + 14 |
| Rows outside the pitch | 0.10% | 0.29% |

- **Goalkeepers**: included (identified by `position_line = 1` where labelled, and by position). **Referees: not included. Ball:** separate file (synthetic, see Ball).
- **Substitutions**: 3 per team per game. They appear as `players_details` spans (`frame_end` of the outgoing player = `frame_start` of the incoming player). In the tracking, the outgoing player's last row and the incoming player's first row are on the same frame, `frame_start − 1`, so there is **a one-frame overlap at different coordinates** (1.2–59 units apart). 11 of the 12 incoming players first appear near the halfway line at the high-`y` touchline, i.e. the bench side; one (351, player 3913) first appears in a goal area. The incoming row lies one frame before the span `players_details` declares.
- **Red cards**: none in the tracked games. Game 292 (events only) has one `FOUL CONTACT RED CARD`.
- **Anonymized**: no player or team names, no jersey numbers, no date. Home/away is **not stated anywhere** (team order in `teams_details.csv` is undocumented).
- **IDs**: integer `player_id` and `team_id`. **Stable across matches**: 18 players appear in more than one game, always with the same team, and the goalkeeper `3780` is `KEEPER` in every labelled game. Team 554 has 20 distinct players in total, which matches the paper's "20 participating players". → `id_scope = global`.

## Tracking provenance (key question)

| Evidence | What it shows |
|---|---|
| Paper, Methods | "coordinates of each player of both teams recorded at 25 fps by an opto-tracking system. The data was recorded and provided by Footovision (Paris, France)". No camera setup, processing or accuracy information |
| Footovision's own site (2021 page, "Performance Analysis from any broadcast feed…") | "the first company to deliver data tracking and match analysis from a video broadcast feed"; "do not require any speed camera or GPS tracking devices". Third-party profiles say "AI tracking … from tactical and broadcast video". This describes the company in general, not these 2017/18 matches |
| Authors' preprocessing code (`input_preprocessing.m`) | "the corner nearer to **the camera** is the 0 (longitudinal), 74.37 (lateral) point": one camera, singular |
| `game_details.video_fps = 25`; `frame` = video frame number | Frame numbers count from the start of a video file. They continue through half-time (13.6 / 10.3 min gap) |
| Data | 22 players in every frame with no gaps and no visibility or quality column. Outfield noise does not depend on distance from play (direction-reversal rate and acceleration percentiles flat across distance bins), so there is no visible off-screen regime. But **goalkeepers far from play are held at exactly identical coordinates** for up to 53 s (most frozen stretches, below), which fits "position held while not visible". Frame-to-frame jitter is higher than TRACAB: x-step direction reversals 2.9–3.6% vs 0.1% in IDSSE; 99th-percentile frame acceleration 57–75 vs 18 m/s² |

**Conclusion.** Positions are derived from video by Footovision. Nothing indicates
an in-stadium multi-camera system or wearables. **Whether the source was the TV
broadcast or a fixed tactical/panoramic camera is unknown, as is whether any
positions are estimated, extrapolated or gap-filled.** No row is flagged.
Recommendation: `tracking_type = "unknown"`, and `quality_flag` empty (there is
no basis for `measured`), with all of this recorded in `notes`. What would settle
it: a Footovision/LaLiga data description for 2017/18, or the authors (the
corresponding author is L. I. Gómez-Jordana, FMH Lisbon).

## Frame rate and timestamps

- `time` = `frame` / 25 **exactly** in every tracking and ball row (max difference 0). Frame steps are all 1 inside a half; one gap per game at half-time. No duplicates of (frame, id).
- Positions change on essentially every frame: 2.2–3.1% zero-move steps. Nonzero second differences are spread uniformly over frame mod 2…6, so there are **no keyframes or periodic updates** (unlike PFF's ~15 Hz). The share of exactly-zero second differences (20–22%) is similar to IDSSE's (16–17%), i.e. the cm rounding, not interpolation.
- The real measurement rate behind the 25 fps cannot be checked beyond this. The data are consistent with one position per 25 fps video frame.

## Coordinate system

| | Raw |
|---|---|
| Origin | Corner: x from 0 to `pitch_length`, y from 0 to `pitch_width` (centre spot ≈ (L/2, W/2); kick-off events at (57.3, 36.7) for L/2, W/2 = (57.4, 37.2)) |
| x | Along the length |
| y | Across the width; y = W is the bench/technical-area touchline (where substitutes enter) and, per the authors, the side nearest the camera |
| Precision | 0.01 units |
| Pitch | 114.83 × 74.37 (games 292–329), 107.71 × 72.21 (game 351) |
| Ball/event clipping | Ball and event x clipped to [−1, L+0.17] (e.g. −1.0 … 115.0); GOAL events have placeholder coordinates (−1 or 115, 37) |

**Units: very likely yards (not stated by the source; the authors' code treats them as metres).**

1. 114.83 × 74.37 is exactly 105 × 68 m in yards (105 / 0.9144 = 114.83; 68 / 0.9144 = 74.37). Game 351's 107.71 × 72.21 yd = 98.49 × 66.03 m.
2. At 5 of 7 kick-offs in the tracked games, the nearest non-kicking players stand 10.0–10.6 units from the centre spot. The centre circle has a radius of 10 yd = 9.15 m. The other two (9.71, 8.67) are encroachments.
3. At goal kicks, the nearest opponents (within the box width) cluster at 18.5–21 units from the goal line; only 2 of 38 fall between 16.5 and 18. The penalty area is 18 yd = 16.5 m deep.
4. Supporting, not proof: converting by 0.9144 makes the speed distribution match IDSSE (99.9th percentile 8.73 / 8.05 vs 8.02 m/s; median 1.54 / 1.37 vs 1.46).

**Proposed conversion** (not implemented): `x_m = (x − L/2) × 0.9144`,
`y_m = (W/2 − y) × 0.9144` (centre origin, y flipped), pitch in metres = L, W × 0.9144.

**y-axis direction: mirrored → flip.** Checked with the source's `position_wing`
labels (LEFT/RIGHT WING), which are role labels: they are per game, consistent
across games for the same player (e.g. `3390` LEFT in 4 games, `3810` RIGHT in 3),
and follow the player when the teams change ends. The attacking direction comes
from the team's mean x (goalkeeper side). Under our convention (+y = left of the
attacking direction), left-labelled players should have larger y when attacking
+x.

| Game | Half | Team | Attacks (raw x) | Mean raw y: LEFT / RIGHT | Raw axes |
|---|---|---|---|---|---|
| 351 | 1 | 475 | +x | 25.1 / 50.3 | mirrored |
| 351 | 1 | 554 | −x | 44.7 / 27.3 | mirrored |
| 351 | 2 | 475 | −x | 48.1 / 28.3 | mirrored |
| 351 | 2 | 554 | +x | 27.4 / 47.0 | mirrored |
| 329 | 1 | 554 | −x | 49.5 / 17.9 | mirrored (labels from other games: 329 has none) |
| 329 | 2 | 554 | +x | 32.5 / 59.5 | mirrored (same) |

All 6 agree. This matches the authors' own handling: they flip y
(`y = 74.37 − y`) because the data are "inverted". **Caveat:** wing labels are
somewhat inconsistent for a few players (e.g. `2566` is LEFT, RIGHT, LEFT in
games 292/315/323), and the source doesn't document how they were assigned. If the
source derived them from its own coordinates, they wouldn't be independent. That
seems unlikely, because they are per game but agree with the attacking direction in
both halves. Events carry no left/right attribute (throw-ins and corners have no
side), so no second independent check was possible. Settling it beyond doubt
would need match video, which would mean identifying the anonymized matches (not
attempted).

**Direction per half** (raw x, unchanged by the y flip): 329: team 554 attacks −x
in H1 and +x in H2 (opponent 6416 the opposite). 351: 554 attacks −x in H1 and +x
in H2 (475 the opposite). The teams swap ends at half-time; the coordinates aren't
normalized.

## Periods and kick-off

- Periods: `ht1`/`ht2` frame spans in `game_details.csv`; ht3/ht4 columns are empty (no extra time).
- **Frame 0 of each half (`htN_frame_start`) is NOT the kick-off.** Tracking starts 57–256 s before the source's `kick_off_htN` frame: 112.8 s / 57.5 s (329) and 256.0 s / 230.1 s (351). In that window players walk into position (mean 0.7–0.95 units/s vs 2.4–2.8 in the minute after kick-off), and only 3–10 players per team are in their own half at frame 0.
- At `kick_off_htN`, the source's first event (`KICK OFF`, `start_frame = kick_off_htN`) is taken by a player 0.25–0.7 units from the centre spot, with 8–11 players of each team in their own half. **The source's kick-off frame is physically right** in all 4 tracked halves. The ball can't confirm it, because the ball is synthetic and sits on the kick-off location from frame 0.
- Each half's tracking ends 36–52 s after `last_event_htN`.
- **Recommendation:** `period_start_basis = "first_tracked_frame"`, `kickoff_offset_s = (kick_off_htN − htN_frame_start) / 25`. That is 112.8 / 57.48 for 329 and 256.0 / 230.12 for 351 (and for the event-only games, if ever needed: 229.36 / 248.68 for 292, 99.84 / 165.88 for 315, 147.0 / 128.2 for 323). Keep the pre-kick-off tracking (the period clock starts at the first tracked frame, as the format requires) and note it.

## Missing data and anomalies

Missing positions: **none** in the tracked games (no NaN, no missing rows), and no
flag that would mark estimated ones. Anomaly preview via `src/anomalies.detect`
(run in memory on a scratch frame, nothing written), with positions converted to
metres on the yards assumption (source units in brackets):

| | 329 | 351 |
|---|---|---|
| Steps > 12 m/s | 893 (1,199), 28 players | 462 (675), 27 players |
| Steps > 50 m/s (`position_jump`) | 11 (14) | 7 (8) |
| Frozen ≥ 1 s (`frozen_position`) | 39 stretches, longest 53.1 s | 89, longest 28.6 s |
| **Frozen player-time / tracked player-time** | **0.21%** | **0.34%** |

- Jumps > 50 m/s come in out-and-back pairs on consecutive frames, e.g. player 3860 frames 169908 → 169910: 19.4 m out and back. They are **single-frame outliers**, not resets.
- Frozen stretches are mostly goalkeepers: 36 of 39 in 329 (3780, 3860) and 65 of 89 in 351 (3902, 3780). The median distance to the (synthetic) ball is 56–62 units. 2 and 22 of them fall in the pre-kick-off window.

## Ball

- Fields: `frame`, `time`, `x`, `y`, `team_id`. **No `z`, no in-play flag.** One row per frame through each half (100% of tracking frames, plus the frame `ht2_frame_end`).
- **The ball is not tracked. It is derived from the events.** At event `start_frame`/`end_frame` the ball sits exactly (≤ 1 cm) on the event coordinates 75–78% / 88–89% of the time. Inside an event it moves along the straight line from start to end at constant speed (within 2 cm) for 72–78% of passes and drives and ~100% of shots, kicks and corners. Between events of different teams it is frozen in 49–70% of > 1 s gaps. Event coordinates in turn equal the acting player's tracked position exactly at `start_frame` (78–79% within 1 cm; median 0). So the "ball" is a piecewise-linear path through the acting players' positions.
- `team_id`: −1 from `htN_frame_start` to `kick_off_htN − 1` (exactly), then always a team. Inside events it equals the event's team (100%). **During dead-ball gaps it is mostly the team of the *next* event (79–92%), not the last team in possession.** That is not the format's possession meaning.
- Ball steps > 50 units/s: 16–101 per game (max 75–671), consistent with interpolation artefacts.

## Events

- Format as above; types via `event_types_with_description.csv`. Counts per game (292/315/323/329/351): 1,856 / 2,160 / 2,472 / 2,307 / 2,290. Mostly PASS (~1,000) and DRIVE (~950); also throw-ins, crosses, shots, goal/corner/free kicks, fouls, cards, and GOAL markers (4/2/2/1/1).
- **Frame-linked**: `start_frame`/`end_frame` are on the same video-frame clock as tracking, and event locations coincide with tracked player positions at `start_frame`. Timestamps convert exactly: `(start_frame − htN_frame_start) / 25`. Events are sorted, and 85–88% start on the previous event's `end_frame` (a continuous ball-possession chain).
- `success` (1/0) is empty for events without an end (194–234 per game). `player_id` is empty for 37 (292) and 54 (351) events. `target_player_id = 0` appears in 292 (not a roster id). GOAL coordinates are placeholders. Event x is clipped like the ball's.
- `dynamic_events.csv`: competitive units and attack/defense sequences with tactical type labels. There is no place for these in the format.

## Speed, acceleration and derived fields

None in the source: positions only. Any speed would be ours, and the format wants
the source's. The authors computed velocities after Savitzky–Golay smoothing and
dropping the 95th-percentile speeds. That is their processing, not part of the
release.

## Parsers

- **kloppy 3.19.1** (latest release): no Footovision deserializer (tracking: hawkeye, metrica, pff, secondspectrum, signality, skillcorner, sportec, statsperform, tracab; events: datafactory, impect, metrica, sportec, statsbomb, statsperform, wyscout). Checked from the repository listing, not installed.
- **floodlight 1.2.0**: no Footovision reader, and it requires Python < 3.14 (repo venv: Python 3.14.8).
- The authors' Matlab importers (GitHub) hard-code half lengths, use 74.37 as the width even for game 351 (72.21), and smooth the data. Not suitable as a reference.
- The CSVs are simple enough to read with pandas (`sep=';'`, drop the trailing empty column; `,` for 292's events; split `dynamic_events.csv` at its section headers). Nothing in a library to verify.

## Fit with the current format (`docs/DATA_FORMAT.md`, `src/schema.py`, validator)

| # | Mismatch | Recommendation |
|---|---|---|
| 1 | **Games 292, 315, 323 have no player tracking** (`tracking.parquet` is REQUIRED) | Standardize only 329 and 351. Don't build anything from the synthetic ball or events of the other three |
| 2 | **Home/away unknown**; `home_team_id`, `away_team_id`, `home_attacks_positive_x` are REQUIRED | Needs a decision. Option A (format change): add an optional `home_away_known: false` and define home = first team in `teams_details.csv` as a stated placeholder. Option B: leave the dataset out until the format allows unknown roles. Don't guess from results |
| 3 | **Coordinates probably in yards** | Convert × 0.9144 (format unchanged), record the evidence in `notes`. **Confirm first**: it rescales everything by 9% |
| 4 | **y mirrored** | Flip y in the converter; add a `tests/test_laliga2_footovision_y_axis.py` based on the wing-label check above |
| 5 | **12 players per team on 3 frames per game, at different coordinates.** The validator FAILs (only identical coordinates are allowed) | Drop the incoming player's row at `frame_start − 1`, i.e. apply the source's own `players_details` span (start inclusive, end exclusive). That's 6 rows per game, noted. Don't relax the validator |
| 6 | `tracking_type` | `unknown` (allowed). Explain in `notes` |
| 7 | `quality_flag` | Leave empty: the source gives no indication, and there is no basis for `measured`. Note the held goalkeeper positions |
| 8 | **Synthetic ball** (no category in the format for "derived from events") | **Don't write `ball.parquet`** (PREFERRED, absence is allowed). Alternative: write it with `quality_flag = estimated` and a note, but downstream trajectory code would then treat it as a ball track |
| 9 | Ball `team_id` ≠ "last team in possession" during dead ball | Don't write `possession_team_id` or `possession.csv`. Possession is recoverable from events if needed later |
| 10 | Period start | `first_tracked_frame`, with `kickoff_offset_s` as above (57–256 s). Fits the format |
| 11 | `players.csv` | No `name`, no `jersey_number`. `position` from the line/wing labels (e.g. `DEFENDER/LEFT WING`; all `UNDEFINED` in 329). `starting` from `frame_start == ht1_frame_start`. `id_scope = global` |
| 12 | Events | Fit. `frame = start_frame`; `event_type` = snake_case of the lookup name; `outcome` = `success`; `end_frame`/`target_player_id` go in `source_event_qualifiers`; GOAL x/y left empty (placeholders kept in qualifiers) |
| 13 | `dynamic_events.csv` | Not converted (outside the format) |
| 14 | Metadata gaps | `date`, team names: unknown. `competition = "Segunda División"`, `season = "2017/2018"` (paper). Local kick-off time only in `notes` |

**Tier: secondary (tier 2), not core.** Evidence: video-derived by the provider's
description, with unknown estimation and no flags; the ball is synthetic;
units and y-axis come from inference, not documentation; only 2 matches have
tracking, both involving the same team; home/away is unknown. It is otherwise
clean (all 22 players in every frame, 0.2–0.3% frozen, 7–11 jumps > 50 m/s per
game), so it is usable for generalization tests.

**What a reviewer should check first:** (1) the yards conclusion (pitch sizes,
centre-circle and goal-kick distances); (2) the y flip (wing-label table);
(3) the decision on home/away (#2) and on dropping the ball (#8).

## Open decisions (if revisited)

Not decided. The dataset is parked, so none of these is needed now. Each one,
with the recommendation from Phase 1:

| # | Decision | Recommendation |
|---|---|---|
| 1 | **Home/away is unknown**, but `home_team_id`, `away_team_id` and `home_attacks_positive_x` are REQUIRED in the frozen schema | Either propose a schema change (an optional `home_away_known: false`, with home = the first team in `teams_details.csv` as a stated placeholder; this needs the project lead's approval under the freeze rules in `DATA_FORMAT.md`), or keep the dataset parked. Don't guess roles from results, and don't de-anonymize the matches |
| 2 | **Units and y-axis**: × 0.9144 (yards → metres) and flip y | Confirm both before converting: the yards evidence (pitch sizes, centre-circle and goal-kick distances) and the wing-label y check. If confirmed, convert in the converter (no schema change) and add a `tests/test_laliga2_footovision_y_axis.py` |
| 3 | **Synthetic ball** (event-interpolated) and its `team_id` (mostly the next event's team during dead ball) | Omit `ball.parquet`, `possession_team_id` and `possession.csv`. Alternative: keep the ball with `quality_flag = estimated` and a note |
| 4 | **Substitution overlap**: 12 players per team on 3 frames per game, at different coordinates (validator FAIL) | Drop the incoming player's extra row at `frame_start − 1`, applying the source's own `players_details` span (6 rows per game, noted). Don't loosen the validator |

## Files

```text
data/raw/laliga2_footovision/r4k9w8dhzc-1.zip     the download, untouched (git-ignored)
data/cache/laliga2_footovision/unzipped/          unpacked copy (git-ignored, safe to delete)
data/cache/laliga2_footovision/pos_4.parquet, pos_5.parquet   Parquet copies of the two position CSVs (scratch)
```

No converter, loader or inspection script yet. The Phase 1 analysis scripts are
scratch files, not committed.
