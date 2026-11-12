"""Parse the WCSF 2023 Solution Room (Groningen) tracking straight from the raw archive.

    python src/loaders/wcsf_groningen.py      # parse (or read the cache) and print a summary

Raw input: ``data/raw/wcsf_groningen/WCSF_SolutionRoom-main.zip`` (GitHub archive of
MatKempeGroningen/WCSF_SolutionRoom). The two positions CSVs are themselves zipped
inside it; both levels are read in memory. Nothing in ``data/raw/`` is unpacked or
modified. A Parquet cache is written to ``data/cache/wcsf_groningen/positions.parquet``.

Values are returned exactly as the source gives them (findings in
docs/datasets/wcsf_groningen.md):

* one row per player per frame; columns as in the source, plus ``period`` (1 = the
  FIRST_HALF file, 2 = SECOND_HALF) and ``row_index`` (the source's unnamed index);
* ``x``, ``y``, ``x_ball``, ``y_ball`` are in the **row's team frame** (own goal at
  -x, both halves; the away frame is the home frame rotated by 180 degrees);
* ``timestamp_ms`` is the source's match-continuous clock (period 2 starts at
  3,735,500 ms);
* ``speed`` / ``acceleration`` are the source's derived values (m/s, m/s^2);
* ``AliveFlag``, ``PossessionFlag``, ``team_game_phase`` as integers.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = REPO_ROOT / "data" / "raw" / "wcsf_groningen" / "WCSF_SolutionRoom-main.zip"
CACHE = REPO_ROOT / "data" / "cache" / "wcsf_groningen" / "positions.parquet"
PREFIX = "WCSF_SolutionRoom-main/"
HALVES = {1: "positions_FIRST_HALF.csv", 2: "positions_SECOND_HALF.csv"}
COLUMNS = ["x", "y", "speed", "acceleration", "group_id", "timestamp_ms", "AliveFlag",
           "PossessionFlag", "x_ball", "y_ball", "team_game_phase", "player_id"]
INT_COLUMNS = ["group_id", "timestamp_ms", "AliveFlag", "PossessionFlag", "team_game_phase", "player_id"]


def _read_half(outer: zipfile.ZipFile, name: str) -> pd.DataFrame:
    inner_bytes = outer.read(PREFIX + name + ".zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        with inner.open(name) as fh:  # the __MACOSX/._ resource fork is ignored
            df = pd.read_csv(fh)
    if list(df.columns) != ["Unnamed: 0", *COLUMNS]:
        raise ValueError(f"{name}: unexpected columns {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError(f"{name}: unexpected missing values")
    for c in INT_COLUMNS:
        if not (df[c] == df[c].round()).all():
            raise ValueError(f"{name}: non-integer values in {c}")
        df[c] = df[c].astype("int64")
    return df.rename(columns={"Unnamed: 0": "row_index"})


def load(use_cache: bool = True) -> pd.DataFrame:
    """All rows of both halves, as delivered, with ``period`` added."""
    if use_cache and CACHE.exists():
        return pd.read_parquet(CACHE)
    parts = []
    with zipfile.ZipFile(ARCHIVE) as outer:
        for period, name in HALVES.items():
            df = _read_half(outer, name)
            df.insert(0, "period", period)
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE, index=False)
    return out


def main() -> None:
    df = load(use_cache="--no-cache" not in sys.argv)
    for period, g in df.groupby("period"):
        ts = g.timestamp_ms
        print(f"period {period}: {len(g):,} rows, {ts.nunique():,} frames, "
              f"{ts.min():,}-{ts.max():,} ms, {g.player_id.nunique()} players")


if __name__ == "__main__":
    main()
