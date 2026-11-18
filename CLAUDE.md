# Repo rules for Claude Code sessions

Research repo: can professional soccer player trajectories be represented as
discrete movement tokens? **Current phase: data collection and standardization
only.** Do not write tokenization, model, training, train/test-split or
resampling code, even as a "next step". Stop and report when a task is done.

Usually one session works on **one dataset**, using the dataset prompt. Other
sessions may be working on other datasets at the same time.

## Where things go

| What | Where |
|---|---|
| Raw data (read only) | `data/raw/<dataset>/` |
| Loader caches | `data/cache/<dataset>/` |
| Standardized output | `data/standardized/<dataset>/<game_id>/` |
| Converter | `src/converters/<dataset>.py` (one file per dataset; shared helpers in `src/converters/common.py` only once two converters need them) |
| Our own raw parsers | `src/loaders/<dataset>.py` (IDSSE and PFF already have one) |
| Schema in code | `src/schema.py`: column lists, allowed values and the coordinate convention from `docs/DATA_FORMAT.md`. Used by converters and the validator; keep it in sync with the doc |
| Validator | `scripts/validate_dataset.py`: one script for all datasets, run as `--dataset <name> [--game <game_id>]` |
| Validation report | `data/standardized/<dataset>/validation_report.md` (generated), plus a short summary in the dataset's notes |
| Inspection scripts | `scripts/inspect_<dataset>.py` |
| Frame plots | `scripts/plot_frame.py --dataset <name> --game <game_id> --period P --timestamp T`, written to `data/figures/<dataset>/` (git-ignored) |
| Tests | `tests/test_<dataset>_*.py`, runnable with plain `.venv/bin/python` (pytest isn't installed) |
| Anomalies | `src/anomalies.py` writes the optional `anomalies.csv` (jumps > 50 m/s, frozen ≥ 1 s) from standardized tracking. Every converter should call it; never "fix" tracking instead |
| Validator tests | `tests/test_validate_dataset.py`: rerun after any validator change; all cases must stay caught |
| Dataset notes | `docs/datasets/<dataset>.md`: source, license, tracking type, conventions, quality notes, status. Copy the structure of `docs/datasets/idsse.md` |
| Inventory | Update the dataset's row and entry in `docs/DATASET_LIST.md` |

`<dataset>` is the folder name under `data/raw/`, lowercase with underscores.

## Rules

- **Never modify, move, rename or delete anything in `data/raw/`.** If an archive needs unpacking, unpack it to `data/cache/<dataset>/`.
- **Never commit `data/raw/`, `data/cache/` or `data/figures/`.** `.gitignore` excludes them; don't override that with `git add -f`. `data/standardized/` *is* committed (team decision, 2026-11-18) and the repo must stay private, because Metrica and WCSF can't be redistributed publicly. Commit re-converted output with the converter change that produced it.
- The output schema is [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) and is **frozen** (2026-11-11). Every dataset uses it as is. If a dataset doesn't fit, propose the change to the user and wait. An approved change must update `src/schema.py`, re-run `scripts/validate_dataset.py` on every converted dataset, and add a change-log entry to `DATA_FORMAT.md`. Never let one converter quietly diverge.
- **Phase 1 of every dataset must check the y-axis direction against evidence that doesn't depend on the coordinates themselves,** because `scripts/validate_dataset.py` cannot detect a mirrored y-axis: a converter that flips y consistently passes every check. Usable evidence includes the left/right side of throw-ins or wing play in the events, the left- or right-sided positions of known players (e.g. left back), or provider documentation confirmed by one of those. Record how it was checked in `docs/datasets/<dataset>.md`, and add a regression test like `tests/test_idsse_y_axis.py` once the converter exists.
- **Never assume a period's first frame (frame 0) is the kickoff.** Check it against the ball (on the centre spot, starting to move) and the events. Record the source's definition in `kickoff_offset_s` / `period_start_basis` and note any disagreement in `notes`. In IDSSE it held physically in only 4 of 14 halves.
- Don't invent missing values, player identities or events. Missing positions have no row; source-estimated or interpolated ones are kept and flagged in `quality_flag`.
- Keep source IDs and provenance (`source_*` columns, `frame`).
- The approval gates in the dataset prompt are real stops: end the turn and wait for the user.

## Shared files: edit with care

These are used by every dataset, and another session may be editing them too:
`docs/DATA_FORMAT.md`, `docs/DATASET_LIST.md`, `scripts/validate_dataset.py`,
`requirements.txt`. Make small, targeted edits rather than rewriting them. Keep
`validate_dataset.py` dataset-agnostic: it reads only standardized output,
never raw files.

## Python

- Use the repo venv: `.venv/bin/python`, `.venv/bin/pip`. Python 3.14.
- Scripts must run from any directory: put the repo root on `sys.path` (see `scripts/inspect_idsse.py`) and import as `from src.loaders import idsse`.
- Third-party loaders (kloppy, floodlight, etc.) are not installed. If you use one, pin the exact version in `requirements.txt`. floodlight and fast-forward-football don't install on Python 3.14 (checked 2026-11-11).
- **If you use kloppy for a dataset, check its output against the raw files** before relying on it, specifically:
  - **invented values:** kloppy can write `0` for missing coordinates, and can assign a default team when the source has no possession value. Missing must stay missing;
  - **units:** e.g. its Sportec loader leaves speed in km/h. Every speed in our output must be m/s.

  The IDSSE check is described in `docs/datasets/idsse.md`.
- Large tables are Parquet (pyarrow). Small tables are CSV.

## Git

Work on a branch named `data/<dataset>`, not on `main`. Commit only when the
user asks.
