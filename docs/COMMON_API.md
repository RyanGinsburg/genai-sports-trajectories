# Shared base API (`src/common/`)

Phase 2, step 0. Track A (hosted fine-tuning, IDSSE only) and Track B (local models,
all 11 matches) both use this code, so their windows, splits and metrics are the same.
numpy / pandas / pyarrow only. Everything reads `data/standardized/` and writes nothing
under `data/`. Nothing here uploads anything.

```python
from src.common.load import load_match
from src.common.normalize import normalize_match
from src.common.windows import extract_preset
from src.common import baselines, metrics

m, info = normalize_match(load_match("idsse_DFL-MAT-J03WMX"))
w = extract_preset(m, "pred_7s_5hz")                         # w.inputs (W,10,22,2), w.targets (W,25,22,2)
pred = baselines.constant_velocity(w.inputs, w.horizon_frames, w.rate_hz)
print(metrics.ade(pred, w.targets), metrics.fde(pred, w.targets))
```

**Pipeline order:** load (native rate) → `normalize_match` → `extract_windows` /
`extract_preset` (samples to `rate_hz` inside). Windows need the **native** match because
the exclusion filters look at every native frame. `resample_match` is for whole-table
use (e.g. a viewer export), not as a step before windowing.

**Units and frame:** metres, seconds, pitch-centre origin, x along the length, y across,
y positive to the left of +x (`docs/DATA_FORMAT.md`). After `normalize_match`, the home
team attacks +x in every period.

Scripts: `scripts/common_smoke.py` (end to end on one match),
`scripts/common_verify_audit.py` (reproduces the audit numbers), `python -m src.common.splits`
(clip counts per split). Setup, including the pre-commit hook: `docs/SETUP.md`. Tests: `tests/test_common_*.py`, plain runner
(`.venv/bin/python tests/test_common_windows.py`).

---

## `load.py`

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `load_match(game_id, tracking_columns=None)` | game_id, e.g. `idsse_DFL-MAT-J03WMX`; optional subset of tracking columns (required columns are always read) | `Match` | Checks the required metadata fields, files and columns of the frozen schema. Absent optional files are `None`: WCSF has no `events`, Metrica no `possession`. |
| `list_game_ids(datasets=DATASETS)` | dataset folder names | sorted game_ids | `DATASETS = ("idsse", "metrica", "wcsf_groningen")`: 11 matches |
| `game_dir(game_id)` | game_id | `Path` | `FileNotFoundError` if missing; `ValueError` for anything named DataStadium (excluded) |
| `frame_index(timestamp, fps)` | seconds since the period's first frame | int array `round(t * fps)` | Index 0 is the first tracking frame, **not** necessarily the kick-off |

`Match` fields: `game_id, dataset, metadata (dict), players, tracking, ball, events,
possession, anomalies` (DataFrames or `None`), `rate_hz` (rate the tables hold now),
`direction_normalized`, `info` (dict; `info["direction"]` after normalizing). Properties
`fps` (native, `tracking_fps_original`), `home_team_id`, `away_team_id`; `copy(**changes)`.

## `resample.py`

Stride resampling: keep every k-th native frame. No interpolation or smoothing; every
column, including `quality_flag`, is kept as is.

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `stride_for(native_hz, target_hz)` | rates in Hz | int k | `ValueError` unless exact: 25→5 = 5, 25→2.5 = 10, 10→5 = 2, 10→2.5 = 4 (also 1 for the native rate). 25→2, 25→3, 10→4, 10→3 raise. |
| `frames_for(seconds, rate_hz)` | s, Hz | int | `ValueError` unless whole frames (1 s at 2.5 Hz raises) |
| `resample_table(df, native_hz, target_hz, phase=0)` | table with `period`, `timestamp` | rows with `frame_index % k == phase` | `phase`: int or `{period: int}` in [0, k), relative to each period's frame 0 |
| `resample_match(match, target_hz, phase=0)` | native-rate `Match` | `Match` with tracking and ball resampled, `rate_hz` set | Events, possession and anomalies are kept unchanged (they are instants or intervals). Raises if already resampled. |
| `measured_share_by_phase(match, target_hz)` | `Match` | `{period: {phase: share measured}}` | Phase relative to the period's frame 0 |
| `best_phase(match, target_hz)` | `Match` | `{period: phase}` on the **windows timeline** | `{}` if all phases are equal (IDSSE: 100% measured; Metrica: no flag). WCSF at 2.5 Hz: `{1: 0, 2: 3}` |

## `normalize.py`

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `attack_direction(match)` | `Match` | `DirectionInfo` | From `metadata.periods[].home_attacks_positive_x`, accepted only if the data agree (home mean x < away mean x exactly when home attacks +x). Missing flag or disagreement → `determined=False` with a `reason`. Never guessed. |
| `normalize_match(match)` | native or resampled `Match` | `(Match, DirectionInfo)` | Periods where home attacks −x are rotated by 180°: (x, y) → (−x, −y) in tracking, ball and events (`x, y, end_x, end_y`). If not determined, the match comes back **unchanged** and the flag says so. |
| `normalize_xy(xy, home_sign)` | array `(..., 2)`, sign ±1 (scalar or per leading index) | array | Array form of the same rotation |
| `random_mirror(rng, *arrays, p=0.5)` | numpy Generator, arrays `(..., 2)` | `(flipped, *arrays)` | Augmentation: y → −y with probability p. Keeps the attack direction but **swaps left and right**: captions or labels that say left/right must be swapped by the caller. |
| `y_sign_confirmed(match)` | `Match` | bool | False for WCSF (from its metadata notes and `Y_SIGN_UNCONFIRMED_DATASETS`) |

`DirectionInfo`: `game_id, determined, home_sign {period: ±1}, data_agrees {period: bool},
y_sign_confirmed, reason`.

**Rotation, not mirror:** the 180° rotation keeps handedness, so a team's left wing stays
its left wing. **Result on the corpus:** the direction is determined in all 11 matches.
That includes WCSF, whose converter defines home attacking +x in P1 (the source gives each
team in its own frame), and the data agree.

## `ordering.py`

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `order_method(players, team_ids=None)` | players.csv | `(method, guessed)` | `gk_label+jersey` (IDSSE, guessed False); `gk_label+mean_position` (Metrica G3: GK labels, no jerseys; guessed True); `mean_position` (Metrica G1/G2, WCSF: no labels; guessed True) |
| `order_team(ids, players, method, mean_xy, attack_sign)` | one team's player_ids in a window, `{pid: (mean x, mean y)}`, ±1 | `(ordered ids, guessed)` | GK first, then jersey ascending (IDSSE) or the fallback |
| `assign_slots(window_players, players, method, mean_xy, attack_sign)` | `{"home": [...], "away": [...]}`, `{"home": ±1, "away": ±1}` | `({pid: slot}, guessed)` | Home 0..n_home−1, then away |
| `mean_positions(xy, valid, pids)` | `(T, P, 2)`, `(T, P)` | `{pid: (x, y)}` | Mean over valid frames |

**GK labels:** `TW` (IDSSE), `Goalkeeper` (Metrica G3).
**Fallback ("mean position in the window"):** depth = mean x × attack_sign (low depth =
near the team's own goal). GK = the deepest player. The others are sorted by depth
(defenders → forwards), then by mean y × attack_sign, then player_id. It is recomputed for
every window, so a player's slot can change between windows. If a window has no single
labelled GK although the match has labels (e.g. after a red card), that window falls back
to the heuristic and `order_guessed` is True for it.

## `windows.py`

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `extract_windows(match, *, rate_hz, input_s, horizon_s=0, stride_s=None, filters=None, dead_ball_max=0.20, phase="auto")` | **native-rate** `Match`; lengths in s; `stride_s` default = window length (no overlap); `filters` = names to apply (default all six; `[]` = none); `phase` `"auto"` (= `resample.best_phase`), int or `{period: int}` | `Windows` | Total length = `input_s + horizon_s` (Track A: `horizon_s=0`). Every length must be whole frames at `rate_hz` and at the native rate; the stride must be a multiple of the resampling stride. |
| `count_windows(...)` | same | `WindowCounts` | Filters only, nothing materialized. Logs the counts per reason (logger `src.common.windows`, INFO). |
| `extract_preset(match, name, split=None, **overrides)` / `count_preset` | preset name; `split` `"train"` / `"val"` / `"test"` / `None` | as above | `train` uses `train_stride_s`; `val`, `test` and `None` use `stride_s` (no overlap) |
| `preset_params(name, split=None)` | | dict of `extract_windows` arguments | |
| `frame_flags(match)`, `window_flags(ff, L, stride)` | | per-frame / per-window flags | Ported from `scripts/analysis/clip_budget.py` |

**Timeline:** P1 then P2 on the native grid. Windows start at frame 0 and step by the
stride, as in the audit.

**Filters**, evaluated on every native frame of the window (so the counts do not depend on
`rate_hz`). Defaults = the audit (feasibility report E2.2):

| Filter | Excluded if |
|---|---|
| `boundary` | the window spans two periods |
| `dead_ball` | > 20% of frames have `in_play == false`. If `in_play` is unknown on any frame (null or no ball row: all of Metrica), the flag is not set and the window counts as `dead_ball_unknown` |
| `lt22` | any frame has < 22 tracked players |
| `sub` | the roster changes inside the window (a first or last row that is not at a period edge: substitutions, sendings-off) |
| `anomaly` | any frame lies inside an `anomalies.csv` interval (any player) |
| `ball_miss` | any frame has no ball row |

**Presets** (decision 2026-11-29: overlapping train windows, non-overlapping val/test):

| Preset | rate | input | horizon | frames | `train_stride_s` (train) | `stride_s` (val, test) |
|---|---|---|---|---|---|---|
| `gen_20s_2p5hz` (Track A) | 2.5 Hz | 20 s | 0 | 50 | 10 s (50% overlap) | 20 s |
| `pred_7s_5hz` (Track B) | 5 Hz | 2 s | 5 s | 10 + 25 | 1 s | 7 s |

Overlapping train windows share frames, so they are not independent samples. Val and test
never overlap.

**Sampling phase** (decision 2026-11-29): `phase="auto"` by default, i.e.
`resample.best_phase`, which puts samples on `measured` rows where a match has both
`measured` and `interpolated` rows. It returns `{}` (phase 0) for IDSSE (100% measured) and
Metrica (no flag), so only **WCSF** changes: `{1: 0, 2: 3}` at 2.5 Hz and 5 Hz. The share of
`measured` samples is then 100% in P1 and 96.3% in P2 (`gen_20s_2p5hz`); with `phase=0`
P2 would be only 3.7%. The phase never changes the counts.

**`Windows`** (W windows, T samples, S slots):

| Field | Shape | Meaning |
|---|---|---|
| `xy` | (W, T, S, 2) float32 | positions in metres, NaN where the slot's player has no row |
| `valid` | (W, T, S) bool | `~isnan(xy)` |
| `quality` | (W, T, S) int8 | `QUALITY_CODES`: 0 measured, 1 estimated, 2 interpolated, −1 no row / no flag (all of Metrica) |
| `player_ids` | (W, S) object | slot → player_id (`""` for an unused slot) |
| `team`, `n_home_slots` | (S,) | 1 home / 0 away; home slots come first |
| `ball`, `ball_valid`, `ball_quality` | (W, T, 2), (W, T), (W, T) | ball x, y; ball rows can be missing (Metrica) |
| `in_play` | (W, T) int8 | 1 / 0 / −1 unknown |
| `period`, `t_start`, `start_native` | (W,) | period, period-clock time of the window start (s), timeline index |
| `order_method`, `order_guessed` | str, (W,) bool | see ordering |
| `direction_normalized`, `y_sign_confirmed` | bool, bool or None | None if the match was not normalized |
| `counts` | `WindowCounts` | `windows, usable, flagged {reason: n}` (flags overlap), `dead_ball_unknown, filters` |
| `inputs`, `targets` | views | `xy[:, :input_frames]`, `xy[:, input_frames:]` |

With the default filters every window has exactly 11 + 11 players on every sample
(`S = 22`). With filters off, S is the largest number per team over the windows
(padded with NaN).

## `splits.py` and `configs/split.json`

| Function | Output | Notes |
|---|---|---|
| `view(name)` | `{"train", "val", "test"}` lists | `idsse_only` or `all11` |
| `split_of(game_id, view)` | `"train"`/`"val"`/`"test"`/`None` | |
| `load_manifest()`, `validate_manifest(m)` | dict | Asserts: no match in two splits or listed twice, every game_id exists, and `idsse_only` holds only `upload_allowed_datasets` (`idsse`) |
| `leave_one_match_out(game_ids=None, val_game=None)` | yields `(test_id, folds)` | Default: the 11 matches of `all11`; `val_game` is kept out of train in every fold where it is not the test match |
| `clip_count_table(presets, views)` | `(table, per_match)` DataFrames | `python -m src.common.splits` prints it |

| View | train | val | test |
|---|---|---|---|
| `idsse_only` | J03WN1, J03WOY, J03WPY, J03WQQ, J03WR9 | J03WOH | J03WMX |
| `all11` | those 5 + Metrica G1, G2 + WCSF | J03WOH | J03WMX + Metrica G3 |

`clip_count_table(..., split_strides=True)`: train uses `train_stride_s`, val/test `stride_s`.
`split_strides=False` puts every split on `stride_s` (the audit's no-overlap counts).

Usable clips (default filters; train with `train_stride_s`, val/test without overlap):

| Preset | View | train | val | test |
|---|---|---|---|---|
| `gen_20s_2p5hz` | `all11` | 1,205 (IDSSE 770, Metrica 234, WCSF 201) | 88 | 194 (IDSSE 115, Metrica 79) |
| `gen_20s_2p5hz` | `idsse_only` | 770 | 88 | 115 |
| `pred_7s_5hz` | `all11` | 17,550 (IDSSE 10,249, Metrica 4,658, WCSF 2,643) | 339 | 815 (IDSSE 413, Metrica 402) |
| `pred_7s_5hz` | `idsse_only` | 10,249 | 339 | 413 |

The `gen_20s_2p5hz` train count equals the audit's 50%-overlap figure (E2.4). Without
overlap, train would be 606 (`gen`) / 2,525 (`pred`), as in the audit's 888 = 606 + 88 + 194.

## `metrics.py`

Arrays `pred`, `true`: (..., T, P, 2); `mask`: (..., T, P), defaulting to "ground truth
not NaN". A NaN prediction on a counted sample raises `ValueError`.

| Function | Output |
|---|---|
| `displacement(pred, true)` | (..., T, P) Euclidean error, m |
| `ade_per_agent` / `fde_per_agent` | (..., P): mean over the agent's counted frames / error at the final frame (NaN if not counted) |
| `ade(pred, true, mask=None)`, `fde(...)` | float, m: mean over agents (window × player), pooled over windows |
| `ade_fde_at(pred, true, horizon_frames, mask=None)` | `{h: (ADE, FDE)}` over frames 1..h of the horizon |

When every agent is fully present, ADE equals the mean over all (window, frame, player)
errors, which is the audit's definition.

## `baselines.py`

| Function | Inputs | Output | Notes |
|---|---|---|---|
| `constant_velocity(history, horizon_frames, rate_hz, vel_window_s=1.0)` | (..., T_in, P, 2) | (..., H, P, 2) | v = (p[−1] − p[−1−k]) / vel_window_s, k = vel_window_s × rate_hz; needs T_in > k. Off-grid windows raise (1 s at 2.5 Hz). |
| `stand_still(history, horizon_frames)` | same | same | repeats p[−1] |

Missing inputs propagate as NaN, so mask those agents out before scoring.

**Reference numbers** (J03WMX, anchors every 2 s, players present over [t0 − 1 s, t0 + 10 s],
63,922 pairs; `scripts/common_verify_audit.py` at 25 Hz, `scripts/common_smoke.py` at 5 Hz):

| ADE / FDE (m) | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| constant velocity, 25 Hz (= audit E6) | 0.37 / 0.82 | 0.92 / 2.13 | 3.21 / 7.51 | 7.94 / 17.80 |
| constant velocity, 5 Hz | 0.44 / 0.82 | 1.01 / 2.13 | 3.33 / 7.51 | 8.08 / 17.80 |
| stand still, 25 Hz (= audit E6) | 0.94 / 1.79 | 1.80 / 3.46 | 4.12 / 7.62 | 7.17 / 12.43 |
| stand still, 5 Hz | 1.08 / 1.79 | 1.94 / 3.46 | 4.24 / 7.62 | 7.27 / 12.43 |

FDE does not depend on the rate. ADE at 5 Hz is higher because it averages over
0.2, 0.4, … s instead of 0.04, 0.08, … s, which leaves out the earliest, smallest
errors. **Compare ADE only at the same rate.**

---

## Known gaps

- **WCSF y sign unconfirmed.** The rotation is exact, but whether +y is really the left
  touchline is unconfirmed (`docs/datasets/wcsf_groningen.md`). `y_sign_confirmed=False`.
  Left/right labels for this match may be mirrored.
- **WCSF sampling phase.** Half of WCSF's rows are source-interpolated. With the default
  `phase="auto"` (decided 2026-11-29), P1 samples are 100% `measured` and P2 samples 96.3%
  (2.5 Hz). The remaining 3.7% are P2 rows where the source's 25 Hz samples fall on even
  frames (cause not investigated, audit E2.1).
- **Guessed player order** in Metrica G1, G2 and WCSF (`mean_position`), and for the
  outfield players of Metrica G3. Slots are not stable identities across windows. The GK
  heuristic agrees with the WCSF goalkeepers named in the converter notes in 98/98 (home) and
  97/98 (away) `gen_20s_2p5hz` windows. The one miss is the last minute of the match, when
  the away GK is far upfield.
- **Metrica dead ball unknown** (`in_play` null everywhere): the `dead_ball` filter cannot
  apply there; only `ball_miss` removes windows, and whether an untracked ball means dead
  ball is not verified.
- **Red-card matches:** J03WN1 keeps 5 `gen_20s_2p5hz` clips (68 without `lt22`).
- **Off-grid horizons:** at 2.5 Hz, 1 s and 5 s are not whole frames. Baselines and
  `frames_for` raise rather than round.
- **IDSSE |x| capped at 55.5 m** in 6 of 7 matches (a possible source clip, audit E4e); not handled.
- `ordering` uses `players.csv` labels as delivered. IDSSE 2. Bundesliga identity swaps
  (75–97 position jumps per match) can briefly put an ID on the wrong body. Windows that
  overlap a flagged jump are removed by the `anomaly` filter; a swap that does not produce
  a jump > 50 m/s is not detected.
