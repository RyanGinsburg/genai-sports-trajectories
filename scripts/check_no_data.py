"""Block data from being committed (pre-commit hook; see CLAUDE.md "Never commit data").

    .venv/bin/python scripts/check_no_data.py            # check the staged changes (hook mode)
    .venv/bin/python scripts/check_no_data.py PATH ...   # check files on disk

Rules (exit 1 and list every violation):
  1. nothing under data/ may be added, changed or deleted (data/standardized/ stays as
     committed in 10c38e4; no new data commits from Phase 2 on)
  2. no .parquet or .csv file over 1 MB, anywhere
  3. no file over 5 MB, anywhere
Sizes are those of the staged content (git cat-file -s :path) in hook mode.

Install once per clone:  git config core.hooksPath .githooks
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MB = 1024 * 1024
TABLE_LIMIT = 1 * MB
ANY_LIMIT = 5 * MB
TABLE_SUFFIXES = (".parquet", ".csv")


def violations(path: str, size: int | None, status: str = "A") -> list[str]:
    p = path.replace("\\", "/")
    out = []
    if p == "data" or p.startswith("data/"):
        out.append(f"{path}: under data/ ({'deleted' if status == 'D' else 'added/changed'}); data is never committed")
    if size is not None:
        if p.lower().endswith(TABLE_SUFFIXES) and size > TABLE_LIMIT:
            out.append(f"{path}: {size / MB:.2f} MB .parquet/.csv (limit 1 MB)")
        if size > ANY_LIMIT:
            out.append(f"{path}: {size / MB:.2f} MB (limit 5 MB for any file)")
    return out


def staged() -> list[tuple[str, str, int | None]]:
    res = subprocess.run(["git", "diff", "--cached", "--name-status", "-z", "--no-renames"],
                         capture_output=True, text=True, check=True)
    parts = [x for x in res.stdout.split("\0") if x]
    out = []
    for status, path in zip(parts[::2], parts[1::2]):
        size = None
        if status[0] != "D":
            s = subprocess.run(["git", "cat-file", "-s", f":{path}"], capture_output=True, text=True)
            size = int(s.stdout.strip()) if s.returncode == 0 else None
        out.append((status[0], path, size))
    return out


def main(argv: list[str]) -> int:
    if argv:
        items = [("A", a, Path(a).stat().st_size if Path(a).is_file() else None) for a in argv]
    else:
        items = staged()
    problems = [v for st, p, sz in items for v in violations(p, sz, st)]
    if problems:
        print("check_no_data: commit blocked (CLAUDE.md: never commit data)", file=sys.stderr)
        for v in problems:
            print("  " + v, file=sys.stderr)
        print("Unstage with: git restore --staged <path>", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
