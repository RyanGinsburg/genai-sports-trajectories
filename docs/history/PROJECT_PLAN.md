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
| 1–2 (done) | Data gathering, cleaning, standardization |
| 3 | Movement tokenization (superseded by Phase 2, Track B) |
| 4 | Machine learning / trajectory prediction (superseded by Phase 2, Tracks A and B) |
| **Phase 2 (current)** | Shared base, then Track A and Track B in parallel (see below) |

---

## Weeks 1–2: data

**Goal: build as large a standardized corpus as possible from trustworthy
professional all-player tracking datasets.**

1. **Find datasets.** Look for professional, full-pitch, all-player tracking data. Add each one to [docs/history/DATASET_LIST.md](DATASET_LIST.md) once it has been inspected.
2. **Tier them.** Tier 1 means all positions are observed, Tier 2 means broadcast-derived or estimated, Tier 3 means amateur or out of scope. The definitions are in `DATASET_LIST.md`. Tier 1 comes first.
3. **Inspect each one.** Check frame rate, completeness, ball, events, coordinate conventions and quality problems. Record the findings in `docs/datasets/<name>.md`.
4. **Standardize each one** into the shared format in [docs/DATA_FORMAT.md](../DATA_FORMAT.md), with that dataset's own converter, `src/converters/<name>.py`.

Each dataset is handled by its own Claude Code session with the same prompt, in
two phases with a review gate after each step:

1. **Inspect and propose** (one match): report the fields, conventions and existing third-party loaders, and propose how the data maps onto the schema. *Wait for approval.*
2. **Convert one match and validate** it with `scripts/validate_dataset.py`. *Wait for review of the validation report.*
3. **Convert the remaining matches.**

Done for each dataset means:
- `docs/datasets/<name>.md` is complete, including its validation results,
- every local game is in `data/standardized/<name>/` with the REQUIRED files and fields, and passes validation,
- the inventory is up to date.

**Current state:**
- IDSSE (Tier 1) and PFF World Cup (Tier 2) are downloaded and inspected.
- IDSSE: all 7 games standardized and validated (5 WARN: position resets in the 2. Bundesliga games). PFF not standardized yet.
- Metrica, Hammarby and Alfheim are about to be downloaded.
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

## Phase 2: two tracks on a shared base (authorized 2026-11-29)

Weeks 1–2 (Phase 1, data) are closed with 11 standardized matches: IDSSE ×7
(25 Hz), Metrica ×3 (25 Hz), WCSF Groningen ×1 (10 Hz). The feasibility audit
is `docs/history/feasibility_report.md`. Phase 2 replaces the Week 3/4 plan above with
two tracks that run in parallel, each in its own chat and branch:

| | Track A: text-to-trajectory | Track B: coordinates vs movement tokens |
|---|---|---|
| Goal | Fine-tune a hosted LLM to generate player and ball trajectories from text prompts, plus a viewer | Research experiment: does a movement-token representation beat continuous coordinates? |
| Data | **IDSSE only** (CC BY 4.0) | All 11 matches |
| Models | Hosted fine-tuning; the agent only *prepares* the training files | Small Transformers trained locally on a Mac |
| Evaluation | Held-out IDSSE matches | ADE/FDE on held-out matches, plus robustness to missing data |
| Preset | `gen_20s_2p5hz` (20 s clips at 2.5 Hz) | `pred_7s_5hz` (2 s input, 5 s horizon at 5 Hz) |
| Split view | `idsse_only` | `all11` (+ leave-one-match-out) |

**Step 0, shared base (`src/common/`, `docs/COMMON_API.md`, `configs/split.json`).**
Both tracks use the same loading, resampling, attack-direction normalization,
player ordering, windowing and exclusion filters, split and metrics, so their
results are comparable.

**Authorized:** windowing, resampling, splits, serialization, baselines, local
model training (Track B), and preparing training files for hosted fine-tuning
(Track A).

**Still in force:**
- The schema (`docs/DATA_FORMAT.md`) is frozen, and converter output is not changed.
- Never touch `data/raw/`. No new data commits: `data/standardized/` stays as committed; nothing new under `data/`, and no clips, serialized text or model files in the repo (a pre-commit hook enforces this).
- Agents never upload data to third parties. Only the user or the research manager uploads.
- Metrica and WCSF are never prepared for upload (not licensed for redistribution).
- DataStadium files are excluded entirely.
- Each step stops at its approval gate.

---

## Working conventions

- Code is organized by dataset under `datasets/`. Shared code should only be added when two datasets genuinely need it. Phase 2 code shared by both tracks lives in `src/common/`.
- Raw and generated data never go into Git (`data/standardized/` stays as committed in `ec1b4c4`, IDSSE only in this public repo; no new data commits).
- Use task branches, merged into `main`.
