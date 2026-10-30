# IDSSE (Sportec / DFL Bundesliga)

**Tier 1: core corpus.**

| | |
|---|---|
| **Source** | IDSSE: official DFL data published with Bassek, Rein, Weber & Memmert (2025), "An integrated dataset of spatiotemporal and event data in elite soccer", *Scientific Data*, https://doi.org/10.1038/s41597-025-04505-y |
| **Competition** | Bundesliga (2 games) and 2. Bundesliga (5 games), season 2022/2023 |
| **Professional** | Yes |
| **Games (local)** | 7, the full release: 1. FC Köln vs FC Bayern München, VfL Bochum vs Bayer 04 Leverkusen, and 5 Fortuna Düsseldorf home games (vs Regensburg, Rostock, Nürnberg, St. Pauli, Kaiserslautern) |
| **Tracking** | TRACAB Gen5 in-stadium multi-camera optical tracking, **25 Hz**. Positions really change every frame |
| **All 22 players** | Yes: every player in every frame, all observed (the only exception is after two red cards) |
| **Ball** | Yes, in every frame, with height (`z`), possession team and an in-play flag (ball in play 48–59% of the time) |
| **Events** | Yes: official DFL events for all 7 games (1,363–1,715 per game) |
| **Possession** | Per-frame ball-possession flag in the position data |
| **Raw format** | XML, 3 files per game (21 total, 2.4 GB) |
| **Access / license** | Free download from figshare: https://doi.org/10.6084/m9.figshare.28196177 (also via the `floodlight` Python package). **CC BY 4.0**; cite the paper above |

## Status

- Downloaded: **yes**, into `raw/`
- Inspected: **yes**. Findings are in [docs/DATASET_COMPARISON.md](../../docs/DATASET_COMPARISON.md) §2
- Standardized: **not started**. `code/standardize.py` is a placeholder

## Quality notes

- No frame gaps, duplicates or missing values.
- Positions are given to 1 cm precision.
- Position coordinates are in metres from the centre spot, on a 105 × 68 m pitch. Teams swap ends at half-time.
- **Event files use a different convention** from position files: corner origin (0–105, 0–68) instead of centre origin, and local time instead of UTC. Both must be converted before events are joined to tracking.
- Event files include `Delete` entries that retract earlier events.
- The provided speed (`S`) is in km/h, so divide by 3.6.
- **5 of the 7 games involve Fortuna Düsseldorf.** Any split by game will put the same team and players on both sides unless it is designed carefully.
- Not yet checked: whether +y points the way [DATA_FORMAT.md](../../docs/DATA_FORMAT.md) expects.

## Files

```text
raw/            the 21 XML files, exactly as downloaded (git-ignored)
cache/          Parquet cache written by the loader (git-ignored, safe to delete)
standardized/   output in the common format (git-ignored)
code/
  idsse_loader.py   parse position XML into Parquet; read match information
  inspect_data.py   per-game quality report (prints a table)
  standardize.py    raw -> standardized format (not implemented yet)
```

Run from anywhere:

```bash
.venv/bin/python datasets/idsse/code/idsse_loader.py    # parse all games once (~7 s)
.venv/bin/python datasets/idsse/code/inspect_data.py    # quality report
```

## Getting the raw data

Download the 21 XML files from figshare and put them directly in `raw/`:

```text
raw/DFL_02_01_matchinformation_<COMP>_<MATCH>.xml
raw/DFL_03_02_events_raw_<COMP>_<MATCH>.xml
raw/DFL_04_03_positions_raw_observed_<COMP>_<MATCH>.xml
```
