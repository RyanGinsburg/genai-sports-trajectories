# GenAI Sports Trajectory Prediction

Can a large language model learn to **generate professional soccer movement** (all 22
players and the ball) if you write tracking data as text, and can you **steer it with a
text prompt**? We fine-tuned a 9B open model on 7 Bundesliga matches and tested both on a
match it never saw.

**Short answer:** it produces realistic-looking movement, and one simple tag (speed) steers
it. A second tag (how often the ball crosses halfway) and long free-text captions did not.

## Demo

### ▶ [Open the interactive demo](https://ryanginsburg.github.io/genai-sports-trajectories/demo/)

Play, pause and scrub real and generated clips from the held-out match, and type a tempo
request ("a slow game", "frantic") to see which generated clip it maps to. It runs in the
browser, with no install and no server: everything is in one HTML file
([docs/demo/index.html](docs/demo/index.html)). The previews below are recordings of it;
click one to open that section.

### 1. The model continues real play

The model sees 8 s of real play from the held-out match and writes the next 12 s.
Left: what really happened. Right: the model's version, from the "generated" mark on the
timeline.

[![Real clip next to the model's continuation](docs/assets/demo_continue.gif)](https://ryanginsburg.github.io/genai-sports-trajectories/demo/#secCont)

### 2. "Play faster": steering with a speed tag

The same model, prompted with `Tags: speed 1.9`, `2.4` and `3.0` (mean player speed in m/s),
generates a whole 20 s clip each time; the real clip is on the right for scale.

[![Three generated clips at requested speeds 1.9, 2.4 and 3.0 m/s, next to the real clip](docs/assets/demo_speed.gif)](https://ryanginsburg.github.io/genai-sports-trajectories/demo/#secSpeed)

These four panels are one clip, and a single clip is noisy (here the two faster requests
come out almost the same). Over all 60 test clips the generated speed follows the request:
**1.94, 2.26 and 2.54 m/s** on average for requests of 1.9, 2.4 and 3.0 (95% CIs
[1.84, 2.03], [2.12, 2.41], [2.43, 2.67]). The response is real but compressed.

### 3. What didn't work: "a back-and-forth game"

Asking for 0, 1 or 3 ball crossings of the halfway line made no difference: the model
always generates about one crossing per 20 s, the real average. So prompts like "an
end-to-end game" can't be steered with this model.

<sub>Tracking data: IDSSE, official DFL data, CC BY 4.0 (Bassek et al. 2025, see
[Data and licences](#data-and-licences)). Positions are normalized (home team attacks
left to right) and resampled to 2.5 Hz; generated panels are model output, not DFL data.
The demo page is built by `scripts/trackA/build_demo.py --publish` from the model's
samples.</sub>

## Results

All numbers are on the held-out test match (DFL-MAT-J03WMX). Full write-up, with every
caveat: [docs/WRITEUP.md](docs/WRITEUP.md).

| | Result |
|---|---|
| Valid output | 96.8% of generated lines parse; 88% of continuation samples are fully valid |
| Realism | median speed 1.77 m/s (real 2.04); 99th percentile 6.73 (real 6.55); 94.8% of positions on the pitch (real 99.8%) |
| Continuation | beats constant velocity from 8 s on; standing still is still better at 12 s (table below) |
| Long captions | **ignored**: stated facts had no relation to the generated clip (Spearman about 0) |
| Speed tag | **steers**: dose-response slope +0.90 in the pilot (8 s clips), +0.55 in the two-tag model (20 s clips; not a like-for-like comparison) |
| Crossings tag | **does not steer**: slope −0.06 [−0.19, +0.06] |

Player position error in metres (ADE / FDE: average / final displacement), continuation
after 8 s of real play:

| method | 2 s | 4 s | 8 s | 12 s |
|---|---|---|---|---|
| fine-tuned model | 1.68 / 2.91 | 3.56 / 7.24 | **7.76** / 15.67 | 11.57 / 21.91 |
| constant velocity | **1.36 / 2.66** | **3.36** / 7.29 | 8.21 / 17.88 | 13.35 / 28.35 |
| stand still | 2.70 / 4.41 | 4.69 / 8.10 | 8.00 / **13.52** | **10.46 / 16.71** |

**Limits.** One test match; 60 clips per steering test; one sampling temperature (1.0).
Pass/fail criteria for the steering tests were fixed in writing before each run. The
planned comparison of text formats (change-per-frame vs plain coordinates) was not run.

## How it works

1. **Data.** 7 IDSSE matches (DFL, 25 Hz optical tracking) converted to one shared format
   ([docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)), split by match: 5 train, 1 validation,
   1 test ([configs/split.json](configs/split.json)).
2. **Clips.** 20 s windows, normalized so the home team attacks +x, resampled to 2.5 Hz,
   players in a fixed order (goalkeeper first, then jersey number).
3. **Text.** Each clip is written as text on a 0.5 m grid: a full-position keyframe, then
   each frame as the change from the previous one, with periodic keyframes
   ([docs/CLIP_TEXT_FORMAT.md](docs/CLIP_TEXT_FORMAT.md)). Optional first line: a tag such
   as `Tags: speed 2.4, ball halfway crossings 1`.
4. **Fine-tuning.** LoRA (rank 32) on Qwen/Qwen3.5-9B, hosted on River AI.
5. **Evaluation.** Generated text is parsed back to coordinates and scored against the real
   clip and simple baselines; tags are re-measured on the generated clip.

## Repository layout

```text
src/
  common/          shared base: load, resample, normalize, player ordering, windows,
                   splits, metrics, baselines (docs/COMMON_API.md)
  trackA/          clips -> text and back, captions and tags, River client helpers
  loaders/, converters/   raw provider files -> the shared format (IDSSE, Metrica, WCSF)
  schema.py        the shared format in code
scripts/
  trackA/          build training files, train/sample on River, evaluate, build the demo
  validate_dataset.py, inspect_idsse.py, plot_frame.py, export_viewer_json.py
viewer/
  demo_template.html   the demo page template (build_demo.py fills in the data)
  index.html           clip viewer: open it and drop in clip JSON files
configs/           match split, caption thresholds
data/standardized/idsse/   the 7 IDSSE matches in the shared format (Parquet)
docs/
  demo/index.html  the built demo page, served by GitHub Pages
  WRITEUP.md       results and caveats
  DATA_FORMAT.md, CLIP_TEXT_FORMAT.md, COMMON_API.md, SETUP.md
  datasets/        notes per dataset (source, conventions, quality checks)
  history/         project plan, full experiment log, earlier reports
tests/             plain-Python tests (no pytest)
```

## Quick start

Python 3.12 or newer (developed on 3.14).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
git config core.hooksPath .githooks        # pre-commit guard against committing data

# tests: each prints PASS, FAIL or SKIP (with the reason)
for f in tests/test_*.py; do .venv/bin/python "$f" || echo "FAILED: $f"; done

# build the training files from the IDSSE data (a one-time tokenizer download from
# Hugging Face, otherwise offline; output goes to the git-ignored data/processed/)
.venv/bin/python scripts/trackA/build_training_file.py
.venv/bin/python scripts/trackA/build_multitag.py

# look at real clips: export a few, then open viewer/index.html in a browser and drop
# in the JSON files from data/processed/viewer/test/
.venv/bin/python scripts/export_viewer_json.py --split test --n 5 --seed 0
```

Training and sampling run on River AI and cost money (about $64 for the whole project).
The River scripts (`scripts/trackA/river_train.py`, `river_sample.py`) are **dry runs by
default**: they validate the files and print the planned calls and cost. A real run needs
`pip install river-client==0.24.0`, `RIVER_API_KEY` in the environment, `--run` and a
`--max-usd` cap. Model samples are not in the repo, so the demo page can only be rebuilt
after sampling (the built page is committed in `docs/demo/`). Every command used is in
[docs/history/TRACK_A_LOG.md](docs/history/TRACK_A_LOG.md).

## Data and licences

- **IDSSE** (7 matches, included in `data/standardized/idsse/`): official DFL tracking
  data, licensed under CC BY 4.0. Please cite Bassek, Rein, Weber & Memmert (2025), "An
  integrated dataset of spatiotemporal and event data in elite soccer", *Scientific Data*,
  https://doi.org/10.1038/s41597-025-04505-y; data on figshare,
  https://doi.org/10.6084/m9.figshare.28196177.
- **Metrica** (3 matches) and **WCSF Groningen** (1 match): **not included.** Metrica
  states no licence, and WCSF Groningen is treated as internal use only, so neither may be
  redistributed. The converters and notes are included: download the originals as
  described in [docs/datasets/metrica.md](docs/datasets/metrica.md) and
  [docs/datasets/wcsf_groningen.md](docs/datasets/wcsf_groningen.md), then run
  `src/converters/<dataset>.py` locally. Tests that need them are skipped otherwise.
- Documents that mention "11 matches" were produced with all three datasets converted
  locally. The LLM experiments used IDSSE only.

## Status

- **LLM generation ("Track A" in the docs):** finished.
- **Coordinates vs movement tokens ("Track B"):** small Transformers trained locally on
  all 11 matches, comparing continuous coordinates with discrete movement tokens. Paused;
  work in progress is on branch `track-b/coords-vs-tokens`.

This repository was created on 2026-12-06 from the project's private repository, with the
Metrica and WCSF Groningen outputs removed from the whole history.
