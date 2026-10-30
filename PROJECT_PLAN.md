# Project Plan

## Research question

> Can learned discrete movement tokens provide a useful representation for
> soccer player trajectory prediction compared with conventional
> continuous-coordinate representations?

Instead of modelling a trajectory only as coordinates,
`(x1, y1) -> (x2, y2) -> ...`, we turn short movement segments into tokens from a
learned vocabulary, `TOKEN_17 -> TOKEN_42 -> TOKEN_8 -> ...`, and compare
forecasting with tokens against forecasting with coordinates.

---

## Timeline

| Weeks | Focus |
|---|---|
| **1–2 (current)** | Data gathering, cleaning, standardization |
| 3 | Movement tokenization |
| 4 | Machine learning / trajectory prediction |

---

## Weeks 1–2: data

**Goal: build as large a standardized corpus as possible from trustworthy
professional all-player tracking datasets.**

1. **Find datasets.** Look for professional, full-pitch, all-player tracking data. Add each one to [docs/DATASET_LIST.md](docs/DATASET_LIST.md) once it has been inspected.
2. **Tier them.** Tier 1 means all positions are observed, Tier 2 means broadcast-derived or estimated, Tier 3 means amateur or out of scope. The definitions are in `DATASET_LIST.md`. Tier 1 comes first.
3. **Inspect each one.** Check frame rate, completeness, ball, events, coordinate conventions and quality problems. Record the findings in `datasets/<name>/README.md`.
4. **Standardize each one** into the shared format in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md), using that dataset's own `code/standardize.py`.

Done for each dataset means:
- its README is complete,
- every local game is in `standardized/`, with the REQUIRED files and fields,
- the inventory is up to date.

**Current state:**
- IDSSE (Tier 1) and PFF World Cup (Tier 2) are downloaded and inspected.
- Neither is standardized yet. IDSSE is next.
- Whether to re-download the full 64-game PFF release is still open.

Out of scope for Weeks 1–2: tokenization, models, train/test splits,
resampling, and normalizing playing direction. Standardized data stays at its
original frame rate and orientation.

---

## Week 3: movement tokenization

Turn standardized trajectories into short movement chunks and learn a token
vocabulary. K-means clustering of fixed-length chunks is the likely first
baseline. Measure how much error the conversion to tokens and back introduces.

## Week 4: trajectory prediction

Build a continuous-coordinate baseline and a token-sequence model. Compare them
on the same held-out games with ADE, FDE and RMSE, reporting results on fully
observed data separately.

---

## Working conventions

- Code is organized by dataset under `datasets/`. Shared code should only be added when two datasets genuinely need it.
- Raw and generated data never go into Git.
- Use task branches, merged into `main`.
