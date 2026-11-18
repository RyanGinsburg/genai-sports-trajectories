"""Step 7 of the feasibility audit (plus environment facts the report relies on).

    .venv/bin/python scripts/analysis/sharing_check.py

Read-only. Checks:
  - whether scripts/check_no_data.py or any git hook exists, and the .gitignore data rules;
  - the `license` field in every standardized metadata.json;
  - LICENSE-like file names inside the raw Metrica archive and the raw WCSF folder
    (zip opened read-only for its file list; nothing is extracted or modified);
  - which tokenizer libraries are importable (none may be installed for this audit);
  - WCSF: on which frame parity the source's original (`measured`) rows lie, per period.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, STD_ROOT, frame_index, game_dirs  # noqa: E402

LICENSE_WORDS = ("license", "licence", "copying")


def main() -> None:
    print("scripts/check_no_data.py exists:", (REPO_ROOT / "scripts" / "check_no_data.py").exists())
    hooks = [p.name for p in (REPO_ROOT / ".git" / "hooks").glob("*") if not p.name.endswith(".sample")]
    print("active git hooks:", hooks or "none")
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    print(".gitignore data rules:", [l for l in gi if l.startswith(("data", "!data", "*."))])

    print("\nlicense field per game:")
    for d in game_dirs():
        print(f"  {d.name}: {json.loads((d / 'metadata.json').read_text())['license']}")

    raw = REPO_ROOT / "data" / "raw"
    z = raw / "metrica" / "sample-data-master.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
        lic = [n for n in names if any(w in n.lower() for w in LICENSE_WORDS)]
        print(f"\nmetrica archive: {len(names)} entries; license-like names: {lic or 'none'}; "
              f"README files: {[n for n in names if n.lower().endswith('readme.md')]}")
    w = raw / "wcsf_groningen"
    if w.exists():
        found = [str(p.relative_to(raw)) for p in w.rglob("*") if any(x in p.name.lower() for x in LICENSE_WORDS)]
        inner = []
        for zp in w.glob("*.zip"):
            with zipfile.ZipFile(zp) as zf:
                inner += [n for n in zf.namelist() if any(x in n.lower().rsplit("/", 1)[-1] for x in LICENSE_WORDS)]
        print(f"wcsf raw: license-like files {found or 'none'}; inside zips {inner or 'none'}")

    print("\ntokenizer libraries importable:",
          {m: importlib.util.find_spec(m) is not None for m in ("tiktoken", "tokenizers", "transformers",
                                                                "sentencepiece")})

    g = STD_ROOT / "wcsf_groningen" / "wcsf_groningen_match1"
    t = pd.read_parquet(g / "tracking.parquet", columns=["period", "timestamp", "quality_flag"])
    fps = json.loads((g / "metadata.json").read_text())["tracking_fps_original"]
    t["parity"] = frame_index(t.timestamp, fps) % 2
    print("\nWCSF quality_flag by period and frame parity (0 = even frame index in period):")
    print(pd.crosstab([t.period, t.parity], t.quality_flag).to_string())
    m = t[t.quality_flag == "measured"]
    for p, s in m.groupby("period").parity:
        print(f"  P{p}: {len(s):,} measured rows, {(s == 0).mean():.1%} on even, {(s == 1).mean():.1%} on odd frames")


if __name__ == "__main__":
    main()
