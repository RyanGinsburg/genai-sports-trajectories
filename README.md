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

Each dataset lives in its own folder, with its own raw files, code and output.
Raw formats and code differ between datasets, but **every standardized output
follows one shared format**: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

```text
datasets/
  idsse/                 Tier 1: Bundesliga, 7 games, 25 Hz in-stadium tracking
  pff_world_cup/         Tier 2: World Cup 2022, 22 games, broadcast-derived
    README.md            facts, status, quality notes, how to get the data
    raw/                 original files (git-ignored)
    cache/               loader's Parquet cache (git-ignored)
    standardized/        common-format output (git-ignored)
    code/                loader, inspect_data.py, standardize.py
  compare_datasets.py    side-by-side comparison of the two
docs/
  DATA_FORMAT.md         the shared standardized format
  DATASET_LIST.md        inventory and tiers of all datasets
  DATASET_COMPARISON.md  IDSSE vs PFF findings
notebooks/
  dataset_exploration.ipynb   plots one player from each dataset
```

### Status

| Dataset | Tier | Downloaded | Inspected | Standardized |
|---|---|---|---|---|
| IDSSE | 1 | Yes (7/7) | Yes | Not started |
| PFF World Cup | 2 | Partial (22/64) | Yes | Not started |

No tokenization or ML code is in this repo. Exploratory work from before the
plan changed is kept outside the repo, in
`../genai-sports-trajectory-prediction-premeeting-archive/`.

### Setup

Tested with Python 3.14; 3.12 or newer is recommended.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Raw data is not in Git. Each dataset's README explains how to get it and where
to put it. Scripts can be run from any directory, for example:

```bash
.venv/bin/python datasets/idsse/code/inspect_data.py
```

### Git history note

Raw PFF files that were accidentally committed early on were removed from the
whole Git history on 2026-10-30. That rewrite changed every commit hash, so
clones made before then must be deleted and re-cloned. Never commit data.
