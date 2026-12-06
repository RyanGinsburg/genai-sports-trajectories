# IDSSE (Sportec / DFL Bundesliga)

**Tier 1: core corpus.** Reference dataset for the converter and validator.

| | |
|---|---|
| **Source** | IDSSE: official DFL data published with Bassek, Rein, Weber & Memmert (2025), "An integrated dataset of spatiotemporal and event data in elite soccer", *Scientific Data*, https://doi.org/10.1038/s41597-025-04505-y |
| **Competition** | Bundesliga (2 games) and 2. Bundesliga (5 games), season 2022/2023 |
| **Professional** | Yes |
| **Games (local)** | 7, the full release: 1. FC Köln vs FC Bayern München, VfL Bochum vs Bayer 04 Leverkusen, and 5 Fortuna Düsseldorf home games (vs Regensburg, Rostock, Nürnberg, St. Pauli, Kaiserslautern) |
| **Tracking** | TRACAB Gen5 in-stadium multi-camera optical tracking, **25 Hz**. Positions really change every frame |
| **`tracking_type`** | `stadium_optical` |
| **All 22 players** | Yes: every player in every frame, all observed (the only exception is after two red cards) |
| **Ball** | Yes, in every frame, with height (`z`), possession team and an in-play flag (ball in play 48–59% of the time) |
| **Events** | Yes: official DFL events for all 7 games (1,363–1,715 per game) |
| **Possession** | Per-frame ball-possession flag in the position data |
| **Raw format** | XML, 3 files per game (21 total, 2.4 GB) |
| **Access / license** | Free download from figshare: https://doi.org/10.6084/m9.figshare.28196177 (also via the `floodlight` and `kloppy` Python packages). **CC BY 4.0**; cite the paper above |

## Status

- Downloaded: **yes**, into `data/raw/idsse/`
- Inspected: **yes**. Findings were written up in an IDSSE vs PFF comparison (in the git history, `docs/DATASET_COMPARISON.md` §2); raw conventions re-checked on DFL-MAT-J03WMX (2026-11-11, below)
- Standardized: **7 of 7** (2026-11-11). Validation: 2 PASS, 5 WARN (position resets in the 2. Bundesliga games, see below); no FAIL
- y-axis: verified independently (throw-in `Side`), regression test `tests/test_idsse_y_axis.py` passes on all 7

## Raw file conventions (verified on DFL-MAT-J03WMX)

**Positions** (`DFL_04_03_positions_raw_observed_*.xml`): one `<FrameSet>` per
person per half (`GameSection`, `TeamId`, `PersonId`). `TeamId` is a club ID,
`referee` (3 officials) or `BALL`. Each `<Frame>` has:

| Attribute | Meaning |
|---|---|
| `N` | Frame number. Starts at 10000 (first half) and 100000 (second half); +1 per 40 ms, no gaps |
| `T` | UTC time, exact 40 ms steps. Each half's tracking spans exactly the official half length in the match information (`TotalTimeFirstHalf`, ms) |
| `X`, `Y` | Metres from the centre spot, 1 cm precision. Standard maths axes: no y flip is needed (all 52 throw-ins' `Side` left/right agree) |
| `Z` | Ball only: height in metres |
| `S` | Speed, **km/h** (correlates 0.999 with speed computed from positions) |
| `A` | Acceleration, m/s², clipped by the source at ±8 |
| `D` | Undocumented. Behaves like distance moved since the previous frame in cm (≈ S/3.6/25·100). Not used |
| `M` | Match minute (changes every 1,500 frames). Not used |
| `BallPossession` | Ball only: 1 = home, 2 = guest. Never empty: it means the **last team in possession, including dead-ball time** (92 of the 500 changes in J03WMX happen while the ball is dead) |
| `BallStatus` | Ball only: 1 = in play, 0 = not. The ball keeps being tracked when out of play, including off the pitch |

- **Kick-off:** frame 0 is DFL's official start of the half (each half's tracking spans exactly the official half length). Physically, only 2 of the 14 halves start with the ball on the centre spot (J03WMX both halves). In 10 the kick-off pass is already underway at frame 0 (ball 2.8–10 m from the spot, in play). J03WN1 and J03WOH second halves start with a dead ball 29–51 m away. *(Corrected 2026-11-11: Phase 1 had stated "frame 0 is the kick-off" from J03WMX alone.)*
- **Substitutions:** a player's FrameSet covers only their time on the pitch. At a substitution, the outgoing player's last frame and the incoming player's first frame are consecutive, with no overlap and no gap.
- **Direction:** home attacks −x in the first half and +x in the second in J03WMX. The goalkeepers' positions and the `KickOff` event's `TeamLeft`/`TeamRight` agree (the left team is at −x).

**Match information** (`DFL_02_01_matchinformation_*.xml`): teams, the full squad
(40 players including unused substitutes, with `Starting`; `PlayingPosition`
only for players with a role), pitch size, kick-off time (UTC), result, stadium, officials.

**Events** (`DFL_03_02_events_raw_*.xml`):

- `EventTime` is ISO 8601 with an explicit `+02:00` offset, so it converts to UTC unambiguously. It is a *logging* time: for shots the source also gives `CalculatedFrame`, which lines up exactly with tracking `N` and differs from `EventTime` by 0.3–7 s.
- `CalculatedFrame` (shots) and `StartFrame`/`EndFrame` (set pieces) are attributes of `<Event>` itself.
- Coordinates: corner origin (0–105, 0–68), same axis directions as tracking: x = `X-Position` − 52.5, y = `Y-Position` − 34. Use `X-/Y-Position`. `X-/Y-Source-Position` differs for 176 events and is a median 13 m from the tracked player, against 3.4 m for `X-/Y-Position`.
- Events are nested, e.g. `KickOff > Play > Pass` or `ThrowIn > Play > Pass`. Only `KickOff` and `FinalWhistle` carry `GameSection`.
- **`Delete` entries cannot be applied.** All 108 in J03WMX have unique `EventId`s, no reference to another event, and only 1 shares a timestamp with another event. Which events they retract is unknown.

## Third-party loaders (checked 2026-11-11)

| Library | Result |
|---|---|
| kloppy 3.19.1 | Has a Sportec / IDSSE loader. Positions match our parser exactly over all 145,967 frames of J03WMX. **Not used:** speed left in km/h; acceleration and UTC times dropped; missing `X`/`Y`/`Z` would become `0` and missing possession would become the away team; 31 s and 4.2 GB RAM per match (our loader: ~8 s); event times measured from the logged kick-off, not the tracking clock; `Delete` kept as a generic event |
| floodlight 1.2.0 | Does not install: requires Python < 3.14 and pandas < 3 |
| fast-forward-football 0.3.0 | Does not install: compiled builds for Python 3.11–3.13 only. It is built on kloppy |

## Conversion (`src/converters/idsse.py`)

Output follows [docs/DATA_FORMAT.md](../DATA_FORMAT.md). Rules:

- **Clock:** period start = first tracking frame; `timestamp = (N − first N) / 25`; `frame` = `N`.
- **Positions:** kept as delivered (already centre origin, metres, standard axes). Rounded back to the source's 1 cm after the loader's float32 cache.
- **speed** = `S` / 3.6 (m/s). **acceleration** = `A` (m/s², clipped at ±8). `D` and `M` dropped.
- **quality_flag** = `measured` on every row (source-observed, not interpolated by us; no accuracy claim). The basis is recorded in `notes`.
- **Officials** dropped (noted). **players.csv** lists only the players with tracking rows (32 of 40 in J03WMX); `name` = first + last name, `position` = DFL code (`TW`, `IVR`, `STZ`, …).
- **Ball:** `in_play` from `BallStatus`; `possession_team_id` from `BallPossession`. **possession.csv** = runs of that flag, `source = derived`.
- **Events:**
  - `EventTime` → UTC → tracking clock. Events between periods go to the following period (negative time).
  - `event_type` = snake_case of the outermost element (`KickOff` → `kick_off`).
  - `team_id` = first `Team` (else `WinnerTeam`); `player_id` = first `Player` (else `Winner`, else `PlayerOut`).
  - `outcome` = `Evaluation`; `frame` = `CalculatedFrame` or `StartFrame`.
  - Everything else goes into `source_event_qualifiers` as JSON (`{"event": {…}, "elements": [[tag, {attrs}], …]}`).
  - `Delete` → `event_type = delete`, noted in `metadata.json`.
- **Direction** is inferred from kick-off positions and checked against the `KickOff` event. The converter stops if they disagree.
- **`kickoff_offset_s` = 0** and **`period_start_basis` = `source_official_start`** for every period: the source's official half start. Each period where the ball is not on the centre spot at frame 0 gets a note in `metadata.json`; no physical offset is estimated.
- **`id_scope` = `global`**: DFL `PersonId`/`ClubId` are stable across matches (18 players appear in several games with consistent IDs and names).
- **`anomalies.csv`** (from `src/anomalies.py`): position jumps > 50 m/s and frozen stretches ≥ 1 s; counts in `notes`. Tracking is not modified.

```bash
.venv/bin/python src/converters/idsse.py --all             # ~1 min for 7 games
.venv/bin/python scripts/validate_dataset.py --dataset idsse
.venv/bin/python tests/test_idsse_y_axis.py
```

## Validation (all 7 games)

`scripts/validate_dataset.py --dataset idsse` writes the full report to
`data/standardized/idsse/validation_report.md`. Result: J03WMX and J03WN1 **PASS
(121/121)**, the five 2. Bundesliga games **WARN** (position resets), no FAIL.

`anomalies.csv` per game: position jumps 0 / 0 / 87 / 75 / 97 / 86 / 90 and frozen
stretches 321 / 487 / 368 / 356 / 567 / 225 / 388 (WMX, WN1, WOH, WOY, WPY, QQ, R9).
Frozen player-time as a share of tracked player-time: 0.46% / 0.89% / 0.72% / 0.76% /
0.99% / 0.61% / 0.73%.

| Game | Min | Player rows | Players per frame | Jumps > 12 m/s (of which > 50 m/s) | Events (delete) | Event vs `frame` offset, median / max |
|---|---|---|---|---|---|---|
| J03WMX Köln – Bayern | 97.3 | 3.21 M | 22 always | 16 (0) | 1,715 (108) | 3.5 / 7.2 s |
| J03WN1 Bochum – Leverkusen | 94.4 | 2.98 M | 21 for 92.5% (red card) | 239 (0) | 1,363 (83) | 5.6 / 18.5 s |
| J03WOH Düsseldorf – Regensburg | 91.5 | 3.02 M | 22 always | 191 (87) | 1,389 (52) | 3.1 / 14.6 s |
| J03WOY Düsseldorf – Rostock | 95.0 | 3.14 M | 22 always | 131 (75) | 1,489 (75) | 2.0 / 19.5 s |
| J03WPY Düsseldorf – Nürnberg | 97.5 | 3.22 M | 22 always | 189 (97) | 1,504 (60) | 1.7 / 6.3 s |
| J03WQQ Düsseldorf – St. Pauli | 94.9 | 3.08 M | 21 for 37.2% (red card) | 155 (86) | 1,586 (80) | 1.6 / 16.6 s |
| J03WR9 Düsseldorf – Kaiserslautern | 97.9 | 3.23 M | 22 always | 166 (90) | 1,452 (79) | 5.7 / 22.3 s |

Everywhere: exactly 25 Hz with no gaps; timestamps = (frame − first)/25; no
duplicates, NaNs or gaps inside on-pitch spans; never more than 11 per team;
speed / position-implied speed ≈ 1; direction matches the goalkeepers; event
frames all found in tracking; 18 players appear in more than one game with
consistent IDs and names. In total: 21.9 M player rows, 1.0 M ball rows, 10,498
events, 167 MB.

**Position resets in the 2. Bundesliga games (WARN).** 75–97 steps per game
(23–30 players) where a player moves 8–64 m between two frames (implied
50–1,600 m/s) and carries on from the new position. They are in the raw XML,
e.g. J03WR9 frame 177810 → 177811: (55.50, −10.84) → (−8.59, −10.50), with
`S` = 0 on both frames. About 40% follow a stretch where the position is frozen
(identical to the cm for ≥ 1 s), and some are two players swapping identities.
This fits "position held while the player was lost, then re-acquired". Neither
Bundesliga game has any. The source has no flag for this, so these rows are
`measured` like the rest. Frozen stretches of ≥ 1 s exist in all 7 games
(0.5–1% of player rows). **Downstream code should cut trajectories at steps
> 50 m/s.**

Other notes: J03WR9 has a `Delete` logged 36 min before kick-off (timestamp
−2,152 s, WARN, kept). The 16–239 jumps per game between 12 and 50 m/s are
single-frame glitches where the source's own speed stays normal.

`tests/test_validate_dataset.py` runs the validator on deliberately altered copies of J03WMX: a stale `anomalies.csv`, a one-frame Metrica-style substitution overlap (accepted), overlaps 10 cm apart or two frames long (rejected), empty ball `in_play`/`z` (accepted) and an empty ball `x` (rejected), plus these 16 broken copies. It
caught all 16 (km/h speed, corner origin, centimetres, flipped direction,
duplicates, a 12th player, NaN coordinates, bad `tracking_type`, a missing
column, a 10 s gap, a team switch, ms timestamps, unsorted rows, a bad
`quality_flag`, an edited `coordinate_system`, teleports). The y-axis test fails
on a fully mirrored copy (throw-in check) and on a tracking-only mirror
(event-vs-tracking check).

Frame plots: `scripts/plot_frame.py` (kick-off and mid-game checked visually for J03WMX).

## Quality notes

- No frame gaps, duplicates or missing values.
- **5 of the 7 games involve Fortuna Düsseldorf.** Any split by game will put the same team and players on both sides unless it is designed carefully.
- Rare single-frame position glitches exist in every game; the five 2. Bundesliga games also have position resets and identity swaps (see Validation).
- Event times are approximate. Use `frame` where present.

## Files

```text
data/raw/idsse/              the 21 XML files, exactly as downloaded (git-ignored)
data/cache/idsse/            Parquet cache written by the loader (git-ignored, safe to delete)
data/standardized/idsse/     output in the common format + validation_report.md (git-ignored)
src/loaders/idsse.py         parse position XML into Parquet; read match information
src/converters/idsse.py      raw -> standardized format
scripts/inspect_idsse.py     per-game quality report (prints a table)
```

Run from anywhere:

```bash
.venv/bin/python src/loaders/idsse.py       # parse all games once (~8 s each, in parallel)
.venv/bin/python scripts/inspect_idsse.py   # quality report
```

## Getting the raw data

Download the 21 XML files from figshare and put them directly in `data/raw/idsse/`:

```text
data/raw/idsse/DFL_02_01_matchinformation_<COMP>_<MATCH>.xml
data/raw/idsse/DFL_03_02_events_raw_<COMP>_<MATCH>.xml
data/raw/idsse/DFL_04_03_positions_raw_observed_<COMP>_<MATCH>.xml
```
