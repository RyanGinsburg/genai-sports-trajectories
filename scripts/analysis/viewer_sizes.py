"""Step 5 of the feasibility audit: standardized file sizes per match, and load time/memory.

    .venv/bin/python scripts/analysis/viewer_sizes.py

Read-only. Flags any single file over 100 MB. Also times loading one game's files
with pandas (what a viewer would have to do) and reports the in-memory size.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import game_dirs, load_game  # noqa: E402

FILES = ("metadata.json", "players.csv", "tracking.parquet", "ball.parquet", "events.csv", "possession.csv",
         "anomalies.csv")
LIMIT_MB = 100.0


def main() -> None:
    rows = []
    for d in game_dirs():
        r = {"game_id": d.name}
        for f in FILES:
            p = d / f
            r[f] = round(p.stat().st_size / 1e6, 2) if p.exists() else None
        r["total_MB"] = round(sum(v for k, v in r.items() if k in FILES and v), 2)
        rows.append(r)
    df = pd.DataFrame(rows)
    print("== file sizes (MB = 10^6 bytes; empty = file absent)")
    print(df.to_string(index=False))
    print(f"\ncorpus total: {df.total_MB.sum():.1f} MB; IDSSE total: "
          f"{df[df.game_id.str.startswith('idsse')].total_MB.sum():.1f} MB")
    long = df.melt(id_vars="game_id", value_vars=list(FILES), var_name="file", value_name="MB").dropna()
    over = long[long.MB > LIMIT_MB].values.tolist()
    print(f"files over {LIMIT_MB:.0f} MB: {over if over else 'none'}; largest single file: "
          f"{df[list(FILES)].max().max()} MB ({df[list(FILES)].max().idxmax()})")

    first = game_dirs()[0]
    t0 = time.perf_counter()
    g = load_game(first)
    dt = time.perf_counter() - t0
    mem = sum(v.memory_usage(deep=True).sum() for k, v in g.items() if isinstance(v, pd.DataFrame)) / 1e6
    print(f"\nloading all files of {first.name} with pandas: {dt:.1f} s, {mem:.0f} MB in memory (deep)")


if __name__ == "__main__":
    main()
