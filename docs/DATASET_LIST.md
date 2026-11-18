# Dataset inventory

A running list of every tracking dataset we have looked at. Each dataset gets an
entry only once it has actually been inspected. Details are in each
`docs/datasets/<name>.md`.

## Tiers

| Tier | Definition | Use |
|---|---|---|
| **1** | Professional, full-pitch, all-player tracking, with every position actually observed | Core corpus: priority |
| **2** | Professional, but partial, broadcast-derived, noisy or estimated tracking | Secondary or generalization testing |
| **3** | Amateur, college or youth, or otherwise outside the core scope | Fallback or special validation only |

## Summary

| Dataset | Tier | Tracking type | Games (local) | FPS | All 22 observed | Ball | Events | Downloaded | Inspected | Standardized |
|---|---|---|---|---|---|---|---|---|---|---|
| [IDSSE](datasets/idsse.md) | 1 | `stadium_optical` | 7 | 25 | Yes | Yes | Yes | Yes | Yes | 7 of 7 |
| [PFF World Cup 2022](datasets/pff_world_cup.md) | 2 | `broadcast` | 22 of 64 | 29.97 (~15 Hz real) | No (63% estimated) | Partial | 15 of 22 | Partial | Yes | No |
| [Metrica sample data](datasets/metrica.md) | not assigned (professional status unverified) | `unknown` | 3 | 25 | Unknown (no gaps; motion smoother than TRACAB) | Partial (32–41% missing) | Yes | Yes | Yes | 3 of 3 |
| [WCSF Groningen](datasets/wcsf_groningen.md) | 2 | `unknown` (README: "optical") | 1 | 10 (from 25 Hz; 50% of rows `interpolated` by the source) | Unknown (22 every frame, no gaps; y sign unconfirmed) | Yes (100% of frames, no z) | No | Yes | Yes | 1 of 1, converted with caveats: 10 Hz; half of rows source-interpolated; y sign unconfirmed; internal-only license |
| [LaLiga 2 / Footovision](datasets/laliga2_footovision.md) | 2 (parked) | `unknown` (video-derived) | 5 (2 with player tracking) | 25 | Unknown (22 every frame, no flags; goalkeepers held) | Synthetic (interpolated from events) | Yes (5 of 5) | Yes | Yes | No (parked) |

**Next to download and inspect:** Metrica, Hammarby, Alfheim (Alfheim tracks one team only).

---

## IDSSE

- **Tier:** 1
- **Status:** standardized, 7 of 7 games (2 PASS, 5 WARN for position resets in the 2. Bundesliga games)
- **Competition:** Bundesliga + 2. Bundesliga, 2022/23
- **Professional:** yes
- **Games:** 7 (complete release; 5 are Fortuna Düsseldorf home games)
- **Tracking type:** `stadium_optical`
- **Full all-player tracking:** yes, in-stadium optical, all observed
- **FPS:** 25
- **Ball:** yes, every frame, with in-play flag
- **Events:** yes (official DFL)
- **Possession:** per-frame flag
- **Access / license:** figshare, CC BY 4.0
- **Notes:** cleanest data we have, but small. Event coordinates and time zone differ from the tracking data.

## PFF World Cup 2022

- **Tier:** 2
- **Status:** inspected; standardization not started
- **Competition:** FIFA Men's World Cup 2022
- **Professional:** yes
- **Games:** 22 local, of 64 released
- **Tracking type:** `broadcast`
- **Full all-player tracking:** no. Broadcast-derived; 63% of positions are estimated off-camera
- **FPS:** 29.97 nominal; raw coordinates update ~15 Hz
- **Ball:** partial (missing 35–47% of frames)
- **Events:** yes, for 15 of the 22 tracked games
- **Possession:** not inspected
- **Access / license:** request form; no stated license, so treat as not redistributable
- **Notes:** estimated positions and smoothing appear to use future frames. Use only fully visible windows, for generalization. Re-downloading might get all 64 games.

## Metrica sample data

- **Tier:** not assigned. **Professional status unverified**
- **Status:** standardized, 3 of 3 games. Validated on `main` @ `d88a63e`: each game 0 FAIL, 11 WARN, 100 PASS. WARNs include ball jumps > 50 m/s that can't be split into live and dead because the source has no in-play flag (154 / 121 / 106 per game; kept unsmoothed)
- **Competition:** unknown (anonymized; Game 3 is labelled "Demo" and has 6–7 substitutions per team)
- **Professional:** unverified
- **Games:** 3 (complete release): 2 CSV, 1 FIFA EPTS
- **Tracking type:** `unknown` (Game 3's EPTS metadata says only "Optical")
- **Full all-player tracking:** every on-pitch player in every frame. Motion is smoother than in IDSSE's TRACAB data: on a common 1 cm grid, exactly straight steps are ~1.75× as common for players and ~4–6× for the ball. Source smoothing or interpolation, or just less noise; unknown
- **FPS:** 25
- **Ball:** x, y only; missing in 32–41% of frames; no in-play flag
- **Events:** yes, all linked to tracking frames
- **Possession:** none
- **Access / license:** GitHub (metrica-sports/sample-data); no license stated, so treat as not redistributable and credit Metrica Sports
- **Notes:** anonymized, so IDs are game-scoped (`id_scope` `game`). Positions are clipped at 5% outside the pitch. About 5% of frames have two players at identical coordinates. kloppy is not used: it flips y in its CSV loader only and relabels events

## WCSF Groningen

- **Tier:** 2 (approved 2026-11-11)
- **Status:** converted, 1 of 1 game: 0 FAIL, 5 WARN (anonymized metadata). **Caveats:** 10 Hz; half of the rows interpolated by the source (flagged `interpolated`); y sign UNCONFIRMED (consistent handedness of the team/half frames is proven); internal-only license. Uses schema change log entry A/B (2026-11-11)
- **Competition:** claimed Eredivisie (repo owner, GitHub issue #5); anonymized, unverified
- **Professional:** claimed, unverified
- **Games:** 1 (complete release)
- **Tracking type:** `unknown` proposed (README says only "optical tracking system")
- **Full all-player tracking:** 11 + 11 on every frame, no gaps. Each team is in its own frame (own goal at −x, both halves): a 180° rotation per team and half, which the converter must undo. y direction: relative handedness verified, global sign only weakly supported
- **FPS:** 10, resampled by the source from 25 Hz: every other row is a linear midpoint of two 25 Hz samples. No position smoothing detectable; `speed` is a trailing 1 s mean
- **Ball:** x, y on 100% of frames, no z
- **Events:** none
- **Possession:** per-frame `AliveFlag` and `PossessionFlag` (manual labels by SciSports, per the owner). `PossessionFlag` is a default `2` during dead ball
- **Access / license:** GitHub (MatKempeGroningen/WCSF_SolutionRoom). No LICENSE file; the owner says "MIT" in an issue comment. Treated as internal use only
- **Notes:** de-mirrored by the converter. Original 25 Hz rows are `measured` and source midpoints `interpolated`. One row was dropped at each of three substitution overlaps that were not at identical coordinates. Dead-ball possession is carried forward (derived). Substitutes' flags lead by one frame, so flags are taken from starters

---

## Template for a new dataset

```text
## <Name>
- Tier:
- Status:            (found / downloaded / inspected / standardized)
- Competition:
- Professional:
- Games:
- Tracking type:     (stadium_optical / video_cv / wearable_sensor / broadcast / unknown)
- Full all-player tracking:
- FPS:
- Ball:
- Events:
- Possession:
- Access / license:
- Notes:
```
