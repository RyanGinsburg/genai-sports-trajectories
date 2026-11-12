# PFF FC / Gradient Sports: FIFA World Cup 2022

**Tier 2: secondary or generalization use only.** The tracking is derived from
broadcast video, and **63% of player positions are estimated** by PFF because the
player was off camera. It is not ideal core data.

| | |
|---|---|
| **Source** | PFF FC (with Gradient Sports), "Enhanced 2022 World Cup dataset" |
| **Competition** | FIFA Men's World Cup 2022 |
| **Professional** | Yes (international) |
| **Games (local)** | **22 with tracking**, out of the 64 listed in `competitions.csv`. Our download is probably incomplete. About 2,300 minutes |
| **Tracking** | Derived from broadcast video. **29.97 fps nominal**, but raw coordinates update only every other frame (**~15 Hz**). A smoothed copy updates every frame |
| **`tracking_type`** | `broadcast` |
| **All 22 players** | Rows for 11 per side in every frame, but **only 37% are `VISIBLE`**. The rest are `ESTIMATED` (off camera), including 85% of goalkeeper frames |
| **Ball** | Partial: missing in 35% of frames (raw) and 47% (smoothed). No in-play flag |
| **Events** | Yes (rich PFF events) for 15 of the 22 tracked games, spread over three releases (`Event Data/`, `Event Data/March 14, 2025/`, `Event Data/May 1, 2025/`) |
| **Possession** | Not inspected |
| **Other files** | Metadata for 6 of the 22 tracked games, rosters for 6, both for 3. 4 games have no auxiliary file at all |
| **Raw format** | bz2-compressed JSON lines for tracking (one object per frame, ~800 MB per game uncompressed); JSON for events, metadata and rosters; one CSV. 1.8 GB in total |
| **Access / license** | Free, but you have to request it through a form: https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset (also https://www.gradientsports.com/blog/enhanced-2022-world-cup-dataset). There is no anonymous download link. **No license or redistribution terms are stated**, so treat the data as not redistributable: don't commit it or share copies |

## Status

- Downloaded: **partially** (22 of 64 games), into `data/raw/pff_world_cup/`
- Inspected: **yes**. Findings are in [docs/DATASET_COMPARISON.md](../DATASET_COMPARISON.md) §1
- Standardized: **not started**. `src/converters/pff_world_cup.py` is a placeholder

## Quality notes (why Tier 2)

- **Estimated positions appear to use future information.** Off-camera stretches follow a near-straight line toward where the player reappears.
- **Smoothing appears centred in time.** The smoothed position at time *t* uses frames after *t*.
- Either of these leaks the future into a forecasting model's input. Only fully `VISIBLE` stretches are safe for trajectory prediction: about 214 player-hours of 6 s windows, biased toward players near the ball.
- Raw positions repeat on alternate frames, so frame-to-frame raw speeds are wrong.
- Some frames appear twice: 15,750 exact duplicate lines in total. The loader keeps the first copy.
- About 31 player-frames per game have no smoothed position.
- Players are keyed by home/away + shirt number. Player IDs are available for 16 of the 22 games, from metadata, rosters or events.
- Coordinates are in metres from the centre spot, on a 105 × 68 m pitch. Teams swap ends each period. Direction can be inferred from kick-off positions, and this agreed with metadata in all 11 games where it could be checked.

When standardizing: put `VISIBLE` → `measured` and `ESTIMATED` → `estimated` in
`quality_flag`, and decide whether to use the raw or smoothed coordinates.

## Files

```text
data/raw/pff_world_cup/            Tracking Data/, Event Data/, Metadata/, Rosters/, competitions.csv (git-ignored)
data/cache/pff_world_cup/          Parquet cache written by the loader (git-ignored, safe to delete)
data/standardized/pff_world_cup/   output in the common format (git-ignored)
src/loaders/pff_world_cup.py       parse tracking JSON into Parquet; gather metadata, roster and event info
src/converters/pff_world_cup.py    raw -> standardized format (not implemented yet)
scripts/inspect_pff_world_cup.py   coverage, per-game summary, update rate, smoothing and estimation tests
```

Run from anywhere:

```bash
.venv/bin/python src/loaders/pff_world_cup.py       # parse all games once (~70 s, all cores)
.venv/bin/python scripts/inspect_pff_world_cup.py   # quality report
```

## Getting the raw data

Request access through the form, then unzip so that `data/raw/pff_world_cup/` contains:

```text
Tracking Data/<game_id>.jsonl.bz2
Event Data/[<release>/]<game_id>.json
Metadata/<game_id>.json
Rosters/<game_id>.json
competitions.csv
```
