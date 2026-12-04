# Clip text format (Track A)

Track A turns a 20 s clip (`gen_20s_2p5hz`: 50 frames at 2.5 Hz, 22 players + ball, IDSSE only)
into text a language model reads and writes, and parses model output back into
coordinates. Code: `src/trackA/serialize.py` (`serialize`, `serialize_frames`, `header`,
`parse`, `parse_header`). Tests: `tests/test_trackA_serialize.py`.

## Coordinates and slots

- Metres, pitch-centre origin, x along the length, y across, +y to the left of +x
  (`docs/DATA_FORMAT.md`), **after `common.normalize.normalize_match`: the home team attacks
  +x in both periods.**
- 23 positions per frame in a fixed order: home slots `H1..H11`, away slots `A1..A11`
  (`common.ordering`: goalkeeper first, then jersey number ascending; IDSSE labels the
  GK `TW`, so the order is not guessed), then the ball `B`.
- Slots are fixed within a clip. Across clips, the same slot can belong to a different player
  (e.g. after a substitution). The header says which jersey is in which slot.

## Header (2 lines)

```text
rate=2.5 round=1 variant=labeled frames=50
slots H1=#20 H2=#2 H3=#4 ... H11=#37 A1=#27 A2=#2 ... A11=#40
```

`round` is the rounding step in metres (1 or 0.5). An unknown jersey is written `#?`. In
training files the header is part of the **prompt**, and the frame lines are the **completion**.

## Frame lines: one per frame

| Variant | Example (first values) | Notes |
|---|---|---|
| `labeled` | `f0 H1:-46,-5 H2:-21,-32 ... A11:3,-28 B:0,-25` | Audit-style. Frame index `fN`, then `label:x,y`. **Not used for training** (Gate 2 decision); kept for the Gate 1 comparison |
| `nolabel` | `-46,-5 -21,-32 ... 3,-28 0,-25` | 23 pairs in slot order, ball last |
| `offset` | `14,35 39,8 ...` | Non-negative grid: `gx = round((x + 60) / r)`, `gy = round((y + 40) / r)` |
| `delta` (**training default, 0.5 m**) | keyframe (`offset` line) every 10 lines; `d 1,0 3,1 ...` in between | A `d` line holds the grid change since the previous line. `=gx,gy` inside a `d` line is absolute (after a missing value). Every segment (a whole clip, or a continuation) starts with a keyframe |

- **Rounding** `r` = 1 m (default) or 0.5 m. Values use round-half-to-even on the `r` grid,
  so the round-trip error is at most `r / 2` (tested). In metres, a decimal is printed only
  when needed (`40`, `40.5`, never `-0`). Grid variants write integers in units of `r`.
- **Missing value:** `_` in place of `x,y`. Usable clips have none (default filters), but
  `parse` accepts it.
- Lines are separated by `\n`. A training completion ends with the tokenizer's EOS
  (`<|im_end|>` for Qwen3.5-9B).

## `parse(text, rounding=None, variant=None, n_frames=None)`

It never raises. Header values are used when present, and explicit arguments override them.
It returns `ParseResult(xy (T,22,2), ball (T,2), frame_ok (T,), report, header)`. Rows follow
the frame lines. Unknown values are NaN.

A frame is **ok** when its line has exactly 22 players plus the ball, all numeric (or `_`).
Report keys:

| Key | Meaning |
|---|---|
| `n_lines`, `n_expected`, `n_ok`, `validity_rate` | frame lines found, frames expected (header/argument, else `n_lines`), ok frames, `ok[:n_expected].sum() / n_expected` |
| `counts` | per kind: `wrong_count` (≠ 23 values), `bad_token`, `duplicate_slot`, `frame_index` (missing or non-consecutive `fN`), `delta_no_base`, `frame_count` (lines ≠ expected), `truncated_last_line`, `missing_values` |
| `errors` | first 50 `(line_no, kind, detail)` |
| `out_of_pitch_players`, `out_of_pitch_ball`, `on_pitch_share` | values beyond the lines by more than 5 m. Reported only: they do not make a frame invalid |

An unlabeled line with the wrong number of values can't be aligned to slots, so the whole
line becomes NaN. In a labeled line, the values that are present are kept.

### Delta: clamping, resync and drift

- **Clamp.** Positions are clamped to the pitch plus 5 m, on integer grid bounds
  (`grid_box`: |x| ≤ 57.5 m, |y| ≤ 39 m at 0.5 m; |x| ≤ 57 m, |y| ≤ 39 m at 1 m). This happens
  both when encoding and when decoding, so the two sides agree. Later deltas accumulate from the
  clamped value, so a delta stream that runs away stays near the pitch.
  - Why 5 m and not the lines: in all 973 usable IDSSE clips, players reach at most 3.5 m (in y; 2.9 m in x)
    and the ball at most 3.1 m beyond the lines (0 values beyond 5 m). Clamping at the lines would
    change 1.6% of real ball samples and 0.18% of real player samples. `parse(...,
    clamp_margin_m=0)` gives strict clamping at the lines.
  - Clamping is on by default for delta only (`clamp=` overrides).
  - Report keys: `n_clamped_players`, `n_clamped_ball`.
- **Resync.** A keyframe line is absolute and resets every slot. A bad line (wrong count) breaks
  the chain: the following `d` lines report `delta_no_base` until the next keyframe.
- **Drift** (`report["drift"]`, per clip): `n_resyncs`, `resync_jump_player_mean_m` / `_p95_m` /
  `_max_m`, `resync_jump_ball_max_m`, `step_player_mean_m` (ordinary delta steps),
  `resync_excess_m` (= resync mean − step mean), and `n_player_resync_jumps_gt_4p8m`
  (> 12 m/s over one 0.4 s step).
  - On ground truth, a resync jump is just one step of real motion, so the excess is ≈ 0 (tested).
  - A model whose deltas drift between keyframes shows a positive excess and large jumps.

## Token counts (Gate 1)

Counted with the base-model tokenizer (`Qwen/Qwen3.5-9B`, `tokenizers` library, HF revision
`c202236`) by `scripts/trackA/token_counts.py`. Qwen splits every digit into its own token,
so the `labeled` format costs more than the audit's 142 cl100k pre-tokenizer pieces per
frame. The current numbers are in the Gate 1 summary and in
`data/processed/trackA/token_counts_*.json` (git-ignored, regenerate with the script).

## Viewer JSON

Written by `src/trackA/viewer_json.py` (real clips: `scripts/export_viewer_json.py`) and read
by `viewer/index.html`:

```json
{"schema": 1, "clip_id": "idsse_DFL-MAT-J03WMX/p1/000200", "game_id": "...", "source": "real|generated",
 "period": 1, "t_start": 20.0, "rate_hz": 2.5, "direction": "home attacks +x (normalized)",
 "pitch": {"length": 105.0, "width": 68.0},
 "teams": {"home": {"name": "...", "color": "#2a78d6"}, "away": {"name": "...", "color": "#eb6834"}},
 "slots": [{"slot": 0, "label": "H1", "team": "home", "jersey": 20}, ...],
 "frames": [{"t": 20.0, "p": [[x, y] | null, ... 22], "b": [x, y] | null}, ...],
 "caption": "..." | null, "validity": {...} | null, "extra": {}}
```

`t` is the period clock (seconds since the period's first tracking frame, not necessarily
the kick-off). Coordinates are rounded to 0.01 m.
