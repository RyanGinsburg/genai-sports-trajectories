# GenAI Sports Trajectory Prediction

Tracking data records where all 22 players and the ball are, many times per second. We
wrote that data as text, taught a language model to continue a real play and to generate
new ones, and tested whether a text request such as "play faster" can steer what it
generates. We used 7 professional German matches: the model learned from some and was
tested on one it never saw (the "held-out" match).

**Short answer:** it produces realistic-looking movement, and one simple tag (a line such
as `Tags: speed 2.4` at the start of the prompt) steers it. A second tag (how often the ball
crosses halfway) and long free-text captions did not.

## Demo

### ▶ [Open the interactive demo](https://ryanginsburg.github.io/genai-sports-trajectories/demo/)

Play, pause and scrub real and generated clips, and type a tempo request ("a slow game",
"frantic") to see which generated clip it maps to. It is one HTML file
([docs/demo/index.html](docs/demo/index.html)); no install, no server. The previews below
are recordings of it; click one to open that section.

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
**1.94, 2.26 and 2.54 m/s** on average for requests of 1.9, 2.4 and 3.0 (confidence
intervals are on the demo page). The response is real but compressed.

### 3. What didn't work: "a back-and-forth game"

Asking for 0, 1 or 3 ball crossings of the halfway line made no difference: the model
always generates about one crossing per 20 s, the real average. So prompts like "an
end-to-end game" can't be steered with this model.

<sub>Tracking data: IDSSE, official DFL data, CC BY 4.0 (Bassek et al. 2025, see
[Data and licences](#data-and-licences)). Positions are normalized (home team attacks left
to right) and resampled to 2.5 positions per second; generated panels are model output, not
DFL data. The page is built by `scripts/trackA/build_demo.py --publish`.</sub>

## What we built

- **Data pipeline:** loaders, converters and a validator that bring 11 matches from 3 providers into one shared format ([src/loaders](src/loaders), [src/converters](src/converters), [src/schema.py](src/schema.py), [scripts/validate_dataset.py](scripts/validate_dataset.py)), plus normalization, resampling, windowing and match splits ([src/common](src/common)).
- **Text format and parser:** a compact encoding of 22 players and the ball (changes on a 0.5 m grid, with periodic full-position lines), and a parser that turns model output back into coordinates and reports why each bad line is invalid ([src/trackA/serialize.py](src/trackA/serialize.py)).
- **Fine-tuning on a hosted service:** training and sampling scripts that by default only print the plan and its cost (a dry run), and refuse a real run without a spend cap ([scripts/trackA/river_train.py](scripts/trackA/river_train.py), [river_sample.py](scripts/trackA/river_sample.py)).
- **Evaluation:** the model against simple baselines such as "every player stands still" ([scripts/trackA/evaluate.py](scripts/trackA/evaluate.py)), and steering tests whose pass/fail rules were written down before each run ([pilot_speed_eval.py](scripts/trackA/pilot_speed_eval.py), [multitag_eval.py](scripts/trackA/multitag_eval.py), rules in [docs/history/CAPTION_PLAN.md](docs/history/CAPTION_PLAN.md)).
- **Interactive demo:** one self-contained HTML file served by GitHub Pages ([scripts/trackA/build_demo.py](scripts/trackA/build_demo.py), [docs/demo](docs/demo)).
- **Tests:** plain-Python tests that skip, with the reason, when data isn't available ([tests](tests)).

## How it works

1. **Data.** 7 IDSSE matches (official data from the German Bundesliga and
   second division; camera tracking at 25 positions per second), converted to one
   shared format ([docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)) and split by match: 5 to
   train on, 1 to tune on (validation), 1 held out for testing
   ([configs/split.json](configs/split.json)).
2. **Clips.** 20 s windows, flipped so the home team always attacks the same way,
   resampled to 2.5 positions per second, players in a fixed order (goalkeeper first,
   then jersey number).
3. **Text.** Each clip is written as text on a 0.5 m grid: a full-position line (keyframe),
   then each frame as the change from the previous one, with periodic keyframes
   ([docs/CLIP_TEXT_FORMAT.md](docs/CLIP_TEXT_FORMAT.md)). Optional first line: a tag such
   as `Tags: speed 2.4, ball halfway crossings 1`.
4. **Fine-tuning.** Qwen/Qwen3.5-9B, an open language model, fine-tuned with LoRA (rank 32),
   a method that trains a small set of added weights instead of the whole model. Training
   and sampling ran on River AI, a hosted service.
5. **Evaluation.** Generated text is parsed back to coordinates and compared with the real
   clip and with two simple baselines: "constant velocity" (every player keeps moving as
   they were) and "stand still" (every player stops). Tags are re-measured on the
   generated clip.

## Results

All numbers are on the held-out test match (DFL-MAT-J03WMX). Statistics, error tables and
every caveat: [docs/WRITEUP.md](docs/WRITEUP.md).

| Question | What happened |
|---|---|
| Is the output valid? | Mostly. 96.8% of generated lines parse, and 88% of continuations are valid from start to end. |
| Does it look real? | Close. Median player speed 1.77 m/s (real 2.04), 99th percentile 6.73 m/s (real 6.55); 94.8% of positions are on the pitch (real 99.8%). |
| Does it predict the next 12 s? | Partly. It beats "constant velocity" from 8 s on, but "stand still" is better at 12 s: average player error 11.57 m for the model, 13.35 m for constant velocity, 10.46 m for stand still. |
| Can a speed tag steer it? | Yes. Asking for faster play gives faster play, but the response is compressed (see the demo). |
| Can a ball-crossings tag steer it? | No. It generates about one crossing per 20 s whatever is asked. |
| Does it follow long text captions? | No. The facts stated in a caption had no measurable relation to the clip it generated. |

"Average player error" is the distance between each generated player and where that player
really was, averaged over players and over the 12 s.

**Limits.** One test match; 60 clips per steering test; one sampling temperature (1.0, the
amount of randomness when generating). Pass/fail criteria for the steering tests were fixed
in writing before each run. The planned comparison of text formats (change-per-frame vs
plain coordinates) was not run.

## Repository layout

```text
src/  scripts/     the code above (src/trackA and scripts/trackA: the language-model work)
viewer/            demo page template; index.html, a viewer for exported clips
configs/           match split, caption thresholds
data/standardized/idsse/   the 7 IDSSE matches in the shared format (Parquet tables)
docs/              WRITEUP.md (results), format specs, datasets/ (per-dataset notes),
                   history/ (plan, experiment log)
```

## Quick start

Developed on Python 3.14.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
git config core.hooksPath .githooks        # pre-commit guard against committing data

# tests: each prints PASS, FAIL or SKIP (with the reason)
for f in tests/test_*.py; do .venv/bin/python "$f" || echo "FAILED: $f"; done

# build the training files from the IDSSE data (a one-time download of the model's
# tokenizer, its text-splitting rules, from Hugging Face; otherwise offline; output goes
# to the git-ignored data/processed/)
.venv/bin/python scripts/trackA/build_training_file.py
.venv/bin/python scripts/trackA/build_multitag.py

# look at real clips: export a few, then open viewer/index.html in a browser and drop
# in the JSON files from data/processed/viewer/test/
.venv/bin/python scripts/export_viewer_json.py --split test --n 5 --seed 0
```

Training and sampling run on River AI and cost money (about $64 for the whole project).
The River scripts (`scripts/trackA/river_train.py`, `river_sample.py`) are **dry runs by
default**: they validate the files and print the planned calls and cost without calling the
service. A real run needs `pip install river-client==0.24.0`, `RIVER_API_KEY` in the
environment, `--run` and a `--max-usd` cap. Model samples are not in the repo, so the demo page can only be rebuilt
after sampling (the built page is committed in `docs/demo/`). Every command used is in
the experiment log, [docs/history/TRACK_A_LOG.md](docs/history/TRACK_A_LOG.md).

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
  locally. The language-model experiments used IDSSE only.

## Status

- **Generating play with a language model** (this README): finished.
- **Comparing two ways of encoding movement for smaller models** (raw coordinates vs a
  fixed vocabulary of movement pieces), trained locally on all 11 matches: paused, work in
  progress on branch [`track-b/coords-vs-tokens`](https://github.com/RyanGinsburg/genai-sports-trajectories/tree/track-b/coords-vs-tokens).

This repository was created on 2026-12-06 from the project's private repository, with the
Metrica and WCSF Groningen outputs removed from the whole history.
