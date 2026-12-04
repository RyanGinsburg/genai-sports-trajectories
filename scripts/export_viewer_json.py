"""Export clips as viewer JSON for viewer/index.html (IDSSE only).

    .venv/bin/python scripts/export_viewer_json.py --split test --n 5 --seed 0
    .venv/bin/python scripts/export_viewer_json.py --split test --clip-id idsse_DFL-MAT-J03WMX/p1/000200

Real windows of the gen_20s_2p5hz preset (normalized: home attacks +x), written to
data/processed/viewer/<split>/ (git-ignored). Parsed model outputs are exported by
scripts/trackA/evaluate.py (Gate 3) through the same src/trackA/viewer_json.py.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA.clips import iter_clips  # noqa: E402
from src.trackA.viewer_json import clip_to_viewer, write  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-id", action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or REPO_ROOT / "data" / "processed" / "viewer" / a.split
    clips = list(iter_clips(a.split))
    if a.clip_id:
        pick = [c for c in clips if c.clip_id in set(a.clip_id)]
        missing = set(a.clip_id) - {c.clip_id for c in pick}
        if missing:
            raise SystemExit(f"clip ids not found in {a.split}: {sorted(missing)}")
    else:
        pick = sorted(random.Random(a.seed).sample(clips, min(a.n, len(clips))), key=lambda c: c.clip_id)
    for c in pick:
        print(write(clip_to_viewer(c), out))
    print(f"{len(pick)} of {len(clips)} {a.split} clips -> {out}")


if __name__ == "__main__":
    main()
