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
| Validator | `scripts/validate_dataset.py`: one script for all datasets, run as `--dataset <name> [--game <game_id>]` |
| Validation report | `data/standardized/<dataset>/validation_report.md` (generated), plus a short summary in the dataset's notes |
| Inspection scripts | `scripts/inspect_<dataset>.py` |
| Dataset notes | `docs/datasets/<dataset>.md`: source, license, tracking type, conventions, quality notes, status. Copy the structure of `docs/datasets/idsse.md` |
| Inventory | Update the dataset's row and entry in `docs/DATASET_LIST.md` |

`<dataset>` is the folder name under `data/raw/`, lowercase with underscores.

## Rules

- **Never modify, move, rename or delete anything in `data/raw/`.** If an archive needs unpacking, unpack it to `data/cache/<dataset>/`.
- **Never commit anything under `data/`.** `.gitignore` already excludes it; don't override that with `git add -f`.
- The output schema is [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md). Every dataset uses the same schema. If a dataset doesn't fit it, propose the change to the user; once approved, update `DATA_FORMAT.md` itself. Never let one converter quietly diverge.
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
- Third-party loaders (kloppy, floodlight, etc.) are not installed yet. If you use one, pin the exact version in `requirements.txt`.
- Large tables are Parquet (pyarrow). Small tables are CSV.

## Git

Work on a branch named `data/<dataset>`, not on `main`. Commit only when the
user asks.
