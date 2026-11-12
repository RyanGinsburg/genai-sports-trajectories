# Alfheim (Tromsø IL, ZXY Sport Tracking)

**Status: PARKED — secondary, not converted (one-team outfield coverage, one complete match, y direction unproven).**

**Tier: secondary (parked 2026-11-11).** Tracks one team only (Tromsø IL), outfield players only, and has no ball.

| | |
|---|---|
| **Source** | Simula "Soccer video and player position dataset": Pettersen et al. (2014), *Proceedings of the 5th ACM Multimedia Systems Conference (MMSys '14)*, 18–23, https://doi.org/10.1145/2557642.2563677. Dataset page: https://datasets.simula.no/alfheim/ |
| **Competition** | 3 Tromsø IL home matches at Alfheim Stadium, November 2013: vs Strømsgodset (2013-11-03), vs Anzhi (2013-11-07), vs Tottenham Hotspur (2013-11-28). The Anzhi and Tottenham matches are in the Europa League; the Strømsgodset league match is assumed to be Tippeligaen (not stated in the data) |
| **Professional** | Yes |
| **Games (local)** | 3. Strømsgodset has both halves. Anzhi has both halves but large gaps. Tottenham has a single 38.4-minute segment of one half |
| **Tracking** | ZXY Sport Tracking: a radio-based local positioning system. Players wear a sensor belt. **20 Hz** per tag |
| **`tracking_type`** | `wearable_sensor` |
| **All 22 players** | **No.** Only Tromsø IL outfield players wear tags. The opponent, the goalkeepers and the officials are not tracked. Usually 8–10 tags are on the pitch at once (see Coverage) |
| **Ball** | **No.** The only ball data in the release is manually annotated video pixel positions for the Tottenham match. These were not downloaded |
| **Events** | No |
| **Possession** | No |
| **Raw format** | Headerless CSV, 10 files (553 MB): a raw version and an interpolated version of each half |
| **Access / license** | Free download from https://datasets.simula.no/alfheim/. **Non-commercial research use only.** Player identities are randomized by the source. Quoting the dataset page: *"attempts to re-identify individual players, create player/club performance profiles, and similar, are not allowed."* Keep tag IDs anonymous. Never try to map them to people, and never build per-player or per-club profiles. Cite the paper above |

## Status

- Downloaded: **yes**, into `data/raw/alfheim/Alpheim/`. The folder name is the source's spelling. `data/raw/alfheim/SOURCE.txt` **does not exist**, so the terms above are taken from the dataset page (read 2026-11-11). The 1 Hz `*_agg_*.csv` files, the videos and the Tottenham ball annotations were not downloaded.
- Inspected: **yes** (Phase 1, 2026-11-11, all 10 files). Findings are below.
- Standardized: **no, and not planned for now.** Parked on 2026-11-11 as a secondary dataset, outside the core corpus. Reasons: only Tromsø outfield players are tracked, only one match (Strømsgodset) is complete, there is no ball, and the y direction is unproven. No converter will be written unless this is revisited. The open decisions are kept at the end for that case.
- The dataset paper could not be retrieved. Its old host (`home.ifi.uio.no`) is gone and the ACM copy was not fetched. **Field meanings and the coordinate convention below are therefore inferred from the data and the dataset page, not from the paper.**

## Raw file conventions (verified on all 10 files)

### Files

```text
data/raw/alfheim/Alpheim/
  2013-11-03_tromso_stromsgodset_{first,second}.csv        interpolated, 20 Hz grid
  2013-11-03_tromso_stromsgodset_raw_{first,second}.csv    raw
  2013-11-07_tromso_anji_{first,second}.csv                interpolated
  2013-11-07_tromso_anji_raw_{first,second}.csv            raw
  2013-11-28_tromso_tottenham.csv                          interpolated (one file, no half in the name)
  2013-11-28_tromso_tottenham_raw.csv                      raw
```

| Match / period | Rows (interp / raw) | Local time span | Length | Time with data | Distinct tags |
|---|---|---|---|---|---|
| Strømsgodset H1 | 623,517 / 625,703 | 18:01:09 → 18:48:22 | 47.2 min | 47.2 min, no gaps | 14 (1–3, 5–15) |
| Strømsgodset H2 | 647,162 / 649,643 | 19:04:33 → 19:53:16 | 48.7 min | 48.7 min, no gaps | 14 (1, 2, 4–15) |
| Anzhi H1 | 354,484 / 355,553 | 21:05:13 → 21:50:29 | 45.3 min | **28.6 min**. Gaps at 4.8–5.0, 5.0–11.1 and 24.2–34.5 min | 12 (1–3, 6–8, 10–13, 15, 16) |
| Anzhi H2 | 366,161 / 367,707 | 22:05:25 → 22:54:23 | 49.0 min | **31.7 min**. Gaps at 11.1–19.8 and 30.7–39.2 min | 17 (1–17) |
| Tottenham | 493,663 / 495,372 | 19:03:51 → 19:42:16 | **38.4 min** | 38.4 min, no gaps | 14 (1–14) |

Distinct tag IDs per match: Strømsgodset 15, Anzhi 17, Tottenham 14. Many of these are not players on the pitch (see Coverage).

### Columns

There is no header row. The 9 columns are the same in every file. The names below are our own, and the meanings are inferred from the data.

| # | Name | Meaning (how verified) |
|---|---|---|
| 1 | `timestamp` | Wall-clock time, `"YYYY-MM-DD hh:mm:ss[.ffffff]"`, with no time zone. Interpolated files: exact 50 ms grid, with trailing zeros dropped (`18:01:09.05`). Raw files: microseconds, asynchronous per tag (see below). Assumed local time (CET), because Anzhi H1 starts at 21:05:13 with a kick-off formation. Not verified against a documented kick-off time |
| 2 | `tag_id` | Integer sensor ID, 1–17. Randomized by the source. Stable **within** a match: `total_distance` and `energy` continue from the end of H1 into H2 for the same tag. Unknown whether the same ID means the same person across matches, and **we must not try to find out** |
| 3, 4 | `x`, `y` | Metres from a pitch corner. x runs along the length (about 0–105), y across the width (about 0–68). See Coordinates |
| 5 | `heading` | Radians, −π..π. Same angle convention as `direction`, and it tracks movement direction when running (circular R ≈ 0.5–0.7, mean offset ≈ 0). Probably body orientation |
| 6 | `direction` | Radians, −π..π. Direction of movement, **measured from +y towards +x**: `direction = atan2(Δx, Δy)` (circular R = 0.994 against displacement, mean offset < 0.01 rad, all 5 raw files). Exactly `0` whenever `speed == 0` |
| 7 | `energy` | Cumulative and never decreasing, so it is not "per sample". Unit undocumented. Continues across halves |
| 8 | `speed` | **m/s**. Matches speed from positions over 0.5 s windows (median ratio 1.016–1.018, r = 0.97). Maximum per file 9.8–13.3 m/s. Values above about 11 m/s are probably glitches; they have not been counted yet |
| 9 | `total_distance` | Cumulative metres. Increments equal the position displacement (median ratio 1.000). Continues across halves, including movement during half-time |

There are no NaNs or empty fields, no duplicate (timestamp, tag) rows, and no frame numbers.

### Raw vs interpolated

- **Raw:** one row per tag sample. Each tag reports about every 50 ms (per-tag median Δt = 0.050 s), but tags are out of phase, so almost every row has its own timestamp. 1–2 rows share a timestamp; there are no common frames. A stationary tag repeats identical coordinates.
- **Interpolated:** the source resampled every tag onto a shared 50 ms grid. Up to 14 tags share each timestamp. About 10% of values equal a raw value; the rest are new values. Each tag has 0.3–0.6% fewer rows than in its raw file (more for sparse tags).
- **The interpolated file does not fill gaps.** Where a tag's raw stream has a gap longer than 0.2 s, the interpolated file has at most one row inside the gap.
- **Small time offset:** the interpolated value at grid time *t* best matches the raw stream at about *t − 45 ms* (median position difference 3.7 cm, compared with 8 cm at zero lag). In other words, the interpolated positions are about one sample late relative to their timestamps.

## Coverage (the key question)

**Only Tromsø IL is tracked.** No file ever has more than 11 tags moving on the pitch at once. There is no team column, so the data alone cannot tell teams apart. All tags are assumed to be Tromsø, the home team, which is consistent with the dataset page ("Alfheim Stadium, the home arena for Tromsø IL").

- **Goalkeeper: not tracked.** No tag has a median x near either goal: the medians of on-pitch tags range from 33 to 72 m. The deepest tag in each frame has median x = 34 m (H1) or 73 m (H2), a defender's position.
- **Opponents: not tracked.**
- **Referees: not tracked.**
- **Substitutes:** some substitutes wear tags. They appear sitting at about (43–45, 66–67) or warming up along the far touchline (y ≈ 69–72), and some later enter the pitch. Other substitutions bring no new tag, so the number of tracked players drops.

Tags in each file, classified by our own position and movement checks:

| File | On-pitch players | Bench / warm-up | Parked off-pitch (speed always 0) | Stationary tag **inside** the pitch (not a player) |
|---|---|---|---|---|
| SG H1 | 1 (until 38.4 min), 2, 5, 7, 8, 9, 10, 13, 14, 15 | 6, 11 | 12 at (74.6, 71.1) | 3 at (38.3, 27.6), 25–31 min, 753 rows |
| SG H2 | 2, 5, 9, 13, 14, 15; 8 (until 43.2 min); 6 (about 31 min); 7 (21 min, gaps up to 214 s); 10 (31 min, one 362 s gap) | 4, 11 | 1 at (74.9, 71.5), 12 at (76.3, 71.9) | none |
| AN H1 | 2, 6, 7, 8, 10, 11, 12, 13, 15, 16 | none | 3 at (71.2, 71.9) | 1 at (28.8, 21.3), 459 rows |
| AN H2 | 2, 6, 10, 11, 12, 13; 7 (until 11.1 min); 15 (until 21.6 min); 8 and 16 (until 30.7 min) | 5, 9, 14 | 3 at (71.9, 72.4), 4 (8 rows) | 1 at (32.0, 20.8) for the whole half, 14,102 rows; 17 at (32.8, 24.7), 63 rows |
| TOT | 1, 2, 4, 6, 8, 11, 12, 14; 5 (16 min, ends at 35.6 min) | 7, 9, 10 | 3 at (75.5, 72.3), 13 at (71.1, 71.7) | none |

Tags that ever played on the pitch: Strømsgodset **11**, Anzhi **10**, Tottenham **9**.

**Number of tags on the pitch per second** (interpolated files; "on the pitch" = inside the lines ±1 m and moving more than 5 m per 30 s):

| File | Seconds with that many on-pitch tags | 5-min medians |
|---|---|---|
| SG H1 | 11: 151, **10: 2,035**, 9: 576, 8: 71, 7: 1 | 10 throughout, 9 from 40 min |
| SG H2 | 11: 20, 10: 274, **9: 1,588**, 8: 734, 7: 308 | 9 until 30 min, then 8, then 7 |
| AN H1 | 11: 11, **10: 1,647**, 9: 51, 8: 11 | 10 throughout, while data exists |
| AN H2 | 11: 82, **10: 579**, 9: 168, 8: 476, 7: 140, 6: 449, 5: 8 | 10, then 8, then **6 after 39 min** |
| TOT | 11: 3, 10: 34, 9: 951, **8: 1,247**, 7: 71 | 9 for the first 15 min, then 8 |

Tromsø has 10 outfield players on the pitch, and the goalkeeper is untracked. So **10 is complete outfield coverage**, which only SG H1 and AN H1 mostly reach. In AN H2 four tags stop at the start of the two data gaps (11.1 and 30.7 min) or at 21.6 min, and no new tags appear. Whether these are untagged substitutes or tag or system failures cannot be told from the data. Brief counts of 11 are tags near the touchline during warm-ups or substitutions.

## Coordinates

- **Source frame:** origin at a pitch corner, x along the length, y across the width, in metres.
- **Pitch size: 105 × 68 m (inferred).** For the 44 regular on-pitch tag-halves, the 0.1st and 99.9th percentiles are x −0.3 to 104.0 m and y −0.4 to 68.8 m. The density falls off sharply at those lines. The paper, which may state the size, was not available.
- Off-pitch areas: the bench and warm-up area is beyond **y = 68** (y ≈ 69–72), and parked tags sit at x ≈ 69–77. Some seated substitutes are recorded at y ≈ 66–67, about 1–2 m inside the touchline. This is unexplained and worth flagging, but regular players reach y = 68 as well.
- **Conversion to the standard frame:** `x_std = x − 52.5`, `y_std = y − 34`. No y flip, *if* the y-axis check below holds.

### y-axis direction: probable, **NOT PROVEN**

There are no events, ball or team-side labels, and using known left- or right-sided players would require identifying players, which the terms forbid. The evidence used:

1. **Camera homography (main evidence).** The dataset page publishes a field → camera-0 pixel homography:
   `[[4.9144, 24.4446, 50.4041], [-0.8752, 0.3847, 297.2819], [-0.01456, 0.01591, 1]]`.
   - Applied to field metres, it maps (0, 0) → pixel (50, 297), (0, 68) → (823, 155), (52.5, 0) → (1309, 1067) and (52.5, 68) → (1496, 211).
   - So y = 0 is the near touchline (bottom of the image, smallest projective depth) and y = 68 the far one (top).
   - x = 0 is on the left of the image and halfway is on the right. The inverse reading of the matrix gives nonsense.
   - A camera on the y = 0 side, looking towards +y, sees +x on its right. That means standard maths axes (+y is on your left when you face +x). **No flip is needed.**
   - Assumptions: the homography's "field" coordinates are the ZXY coordinates, which is how the Bagadus system used them, and the video is not mirrored.
   - Not checked against an actual video frame, because the videos were not downloaded.
2. **Internal consistency only.** `direction = atan2(Δx, Δy)` holds in every file. This shows the angle convention but cannot detect a mirrored frame.

To prove it, overlay the ZXY positions on a few panorama or camera-0 video frames and check that players appear where projected. A cheaper alternative is checking the paper's axis figure.

### Playing direction (Tromsø is home)

| Match | H1 | H2 | Evidence |
|---|---|---|---|
| Strømsgodset | attacks **+x** | attacks **−x** | First frame is a kick-off formation: 9 of 10 on-pitch tags at x < 52.5 (one at the centre circle) in H1, 9 of 9 at x > 52.5 in H2. The team stands still for about 10 s, then moves |
| Anzhi | attacks **+x** | attacks **−x** | Same check: 9 of 10 tags at x < 52.5 in H1, 9 of 10 at x > 52.5 in H2 |
| Tottenham | — | — | Segment attacks **−x (moderate confidence)**. The first frame is mid-play (3 tags on one side, 6 on the other, team moving at 1.9 m/s), so it is not a kick-off. The team's depth profile matches SG H2, where Tromsø defends x = 105: the deepest player's median x is 73.3 (SG H2: 73.4) and the most advanced player's median x is 50.0 (SG H2: 44.5). The opposite reading would put Tromsø's back line about 50 m from its own goal for the whole segment |

**Tottenham: which half is unknown.** The data is one continuous 38.4-minute segment with no gap, so it lies within one half. It does not start at a kick-off. A 19:03:51 start suggests the first half of an early-evening kick-off, but the kick-off time was not checked against a source.

## Quality notes

- Positions are only for Tromsø outfield players, and not all of them. See Coverage: tracked players on the pitch drop to 6–8 in some halves.
- Anzhi has **33.9 min of missing data** (H1 16.6 min, H2 17.3 min), at the same times for all tags, with no rows. This looks like a system outage.
- Per-tag dropouts also happen on the pitch: for example SG H2 tag 7 has 42 gaps, the longest 214 s, and TOT tag 5 has 31 gaps, the longest 112 s.
- Stationary "tags" inside the pitch (SG H1 tag 3; AN tags 1 and 17) are not players and must be excluded.
- Parked tags off the pitch (speed always 0) appear in every file. Some are tags of players substituted earlier, for example SG tag 1 in H2.
- `speed` has a few implausible maxima, up to 13.3 m/s.
- Timestamps carry no time zone and there are no frame numbers.

## Fit to `docs/DATA_FORMAT.md` and open questions (kept for if the dataset is revisited; all need approval before any conversion)

1. **Raw or interpolated as `tracking.parquet`?**
   - Raw: observed values with `quality_flag = measured`, but no shared frames. Each tag has its own timestamps.
   - Interpolated: a shared 20 Hz grid, but the values are resampled by the source and about 45 ms late.
   - The `interpolated` flag currently means "gap-filled between observations", which is not quite this case.
   - Similar to the open PFF raw-vs-smoothed question. Recommendation: interpolated, every row flagged `interpolated`, with the basis and the lag recorded in `notes`.
2. **Which rows are "players on the pitch"?** The source does not say.
   - Proposal: drop tags that never move (parked or stationary-inside-pitch), and drop bench and warm-up rows by a documented position rule.
   - This is our own inference, so it needs a rule that is approved and written down.
3. **`player_id` without jerseys.** The schema's fallback is `<game_id>_<home/away>_<jersey>`, but there are no jerseys. Proposal: `<game_id>_tag<NN>` (per-match scope, since cross-match identity is unknown and must not be inferred). `DATA_FORMAT.md` would need a line for this case.
4. **Team and game IDs.** The source has none. Proposal: `game_id = alfheim_<file stem>`, for example `alfheim_2013-11-03_tromso_stromsgodset`; `team_id` = `alfheim_tromso_il`, `alfheim_stromsgodset`, and so on. `tracked_team_ids` = Tromsø only.
5. **Tottenham `period`.** Unknown (see above). Options: `1` with a note, or check the kick-off time first.
6. **`orientation`:** the schema does not define its angle convention. The source `heading` is measured from +y towards +x. Proposal: define `orientation` in `DATA_FORMAT.md` as a standard maths angle from +x, counter-clockwise (= π/2 − heading). The alternative is leaving it out.
7. **Columns with no place in the schema:** `direction`, `energy` and `total_distance`. Proposal: drop them, since they can be derived from positions or have undocumented units.
8. **Other notes:** there is no `ball.parquet`, `events.csv` or `possession.csv`, and no `frame` column (the source has no frame numbers). The y-axis remains unproven until checked against video or the paper.

## Files

```text
data/raw/alfheim/Alpheim/    the 10 CSV files, exactly as downloaded (git-ignored)
docs/datasets/alfheim.md     this file
```

There is no loader, converter or inspection script yet. Phase 1 was done with scratch scripts that were not committed.

## Getting the raw data

From https://datasets.simula.no/alfheim/, download the "ZXY data raw (20Hz)" and "ZXY data interpolated (20Hz)" files for each match and half. Put them in `data/raw/alfheim/Alpheim/` with their original names (listed above). The `*_agg_*.csv` (1 Hz) files are not needed.
