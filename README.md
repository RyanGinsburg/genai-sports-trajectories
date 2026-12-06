# GenAI Sports Trajectory Prediction

**Current phase: Professional Soccer Tracking Data Collection & Standardization
(Weeks 1–2).**

### Goal

We want to test whether short segments of soccer player movement can be
represented as **discrete movement tokens**, and whether predicting tokens works
as well as, or better than, predicting continuous `(x, y)` coordinates.

The first step is data. Weeks 1–2 build as large a standardized corpus as
possible from trustworthy professional all-player tracking datasets. Week 3 is
movement tokenization, and Week 4 is trajectory prediction. See
[PROJECT_PLAN.md](PROJECT_PLAN.md).

### How the repo is organized

Raw formats differ between datasets, so each has its own loader and converter,
but **every standardized output follows one shared format**:
[docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

```text
data/                        git-ignored except data/README.md and data/standardized/
  raw/<dataset>/             original files, exactly as downloaded, never modified
  cache/<dataset>/           loaders' Parquet caches (safe to delete)
  standardized/<dataset>/<game_id>/   converter output in the shared format
src/
  schema.py                  DATA_FORMAT.md as Python constants (used by converters + validator)
  anomalies.py               derives anomalies.csv (position jumps, frozen positions) for any dataset
  loaders/<dataset>.py       our own raw-file parsers (IDSSE, PFF)
  converters/<dataset>.py    raw -> standardized format, one per dataset
scripts/
  inspect_<dataset>.py       quality reports from the inspection phase
  compare_datasets.py        IDSSE vs PFF side by side
  validate_dataset.py        checks standardized output against the format (any dataset)
  plot_frame.py              draws one frame of a standardized game (PNG)
tests/
  test_<dataset>_*.py        regression tests, e.g. the IDSSE y-axis check (run with python)
  test_validate_dataset.py   the validator must catch deliberately broken copies
docs/
  DATA_FORMAT.md             the shared standardized format
  DATASET_LIST.md            inventory and tiers of all datasets
  DATASET_COMPARISON.md      IDSSE vs PFF findings
  datasets/<dataset>.md      per-dataset facts, status, quality notes, how to get the data
notebooks/
  dataset_exploration.ipynb  plots one player from each dataset
```

### Status

| Dataset | Tier | Tracking type | Downloaded | Inspected | Standardized |
|---|---|---|---|---|---|
| IDSSE | 1 | `stadium_optical` | Yes (7/7) | Yes | 7 of 7 |
| PFF World Cup | 2 | `broadcast` | Partial (22/64) | Yes | Not started |
| Metrica | – | – | Not yet | No | No |
| Hammarby | – | – | Not yet | No | No |
| Alfheim | – | – | Not yet | No | No |

No tokenization or ML code is in this repo. Exploratory work from before the
plan changed is kept outside the repo, in
`../genai-sports-trajectory-prediction-premeeting-archive/`.

### Adding a dataset

1. Download it into `data/raw/<dataset>/` (lowercase with underscores, e.g.
   `metrica`). Leave the files exactly as downloaded.
2. Start a Claude Code session in this repo and give it the dataset prompt.
   [CLAUDE.md](CLAUDE.md) gives every session the repo rules: where code,
   output and notes go, and that it must stop for review after each phase.

### Setup

Tested with Python 3.14; 3.12 or newer is recommended.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
git config core.hooksPath .githooks   # pre-commit data guard, once per clone (docs/SETUP.md)
```

Raw data is not in Git. Each `docs/datasets/<dataset>.md` explains how to get
it. Scripts can be run from any directory, for example:

```bash
.venv/bin/python scripts/inspect_idsse.py
```

### Git history note

Raw PFF files that were accidentally committed early on were removed from the
whole Git history on 2026-10-30. That rewrite changed every commit hash, so
clones made before then must be deleted and re-cloned. Never commit raw or cached
data. `data/standardized/` is committed on purpose (IDSSE only; see "Data and
licences" below).

On 2026-12-06 this public repository was created from the project's private
repository with the Metrica and WCSF Groningen standardized outputs removed from
the whole history, so commit IDs differ from the private copy.

### Data and licences

- **IDSSE** (7 matches, included in `data/standardized/idsse/`): official DFL
  tracking data, licensed under CC BY 4.0. Please cite Bassek, Rein, Weber &
  Memmert (2025), "An integrated dataset of spatiotemporal and event data in elite
  soccer", *Scientific Data*, https://doi.org/10.1038/s41597-025-04505-y; data on
  figshare, https://doi.org/10.6084/m9.figshare.28196177.
- **Metrica** (3 matches) and **WCSF Groningen** (1 match): **not included.**
  Metrica states no licence, and WCSF Groningen is treated as internal use only, so
  neither may be redistributed here. The converters and notes are included:
  download the originals as described in
  [docs/datasets/metrica.md](docs/datasets/metrica.md) and
  [docs/datasets/wcsf_groningen.md](docs/datasets/wcsf_groningen.md), then run
  `src/converters/<dataset>.py` locally. Never commit their output.
- Results and documents in this repo that mention "11 matches" were produced
  with all three datasets converted locally.
