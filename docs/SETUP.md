# Setup

Once per clone (or per new worktree's repository):

```bash
python3 -m venv .venv                      # Python 3.14
.venv/bin/pip install -r requirements.txt
git config core.hooksPath .githooks        # turn on the pre-commit data guard
```

## Pre-commit data guard

`git config core.hooksPath .githooks` makes git run `.githooks/pre-commit`, which calls
`scripts/check_no_data.py` on every commit. It blocks:

- anything added, changed or deleted under `data/` (`data/standardized/` stays as
  committed in `ec1b4c4`, IDSSE only in this public repo; no new data commits)
- any `.parquet` or `.csv` over 1 MB
- any file over 5 MB

The setting is local git config, so **every teammate has to run it once**; it is not
inherited from the repository. Check it with `git config --get core.hooksPath`
(expected: `.githooks`). Run the check by hand on staged changes with
`.venv/bin/python scripts/check_no_data.py`, or on files with
`.venv/bin/python scripts/check_no_data.py PATH ...`.

Do not bypass the hook (`git commit --no-verify`). If it blocks something you believe
should be committed, ask first (see `CLAUDE.md`, "Never commit data").

## Tests

Plain runner, no pytest:

```bash
for f in tests/test_*.py; do .venv/bin/python "$f" || echo "FAILED: $f"; done
```

Each test prints PASS, FAIL or SKIP. In a fresh clone some tests SKIP, each with the
reason:

- Metrica and WCSF Groningen tests: their data can't be redistributed, so it is not in
  this repo;
- tests on the Track A training files: build them first (IDSSE only, no network, a few
  minutes; the output is git-ignored under `data/processed/`):

  ```bash
  .venv/bin/python scripts/trackA/build_training_file.py
  .venv/bin/python scripts/trackA/build_training_file.py --mode caption
  .venv/bin/python scripts/trackA/build_pilot_speed.py
  .venv/bin/python scripts/trackA/build_multitag.py
  ```

- the demo build test: it needs the model samples from River, which cost money and are
  not in the repo.
