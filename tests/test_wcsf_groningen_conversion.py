"""Regression test: WCSF Groningen conversion decisions (approved 2026-11-11).

    python tests/test_wcsf_groningen_conversion.py   # plain runner, exit 1 on failure

1. quality_flag: original 25 Hz samples (1 cm grid) = measured, the source's midpoints
   = interpolated, about half each; ball the same.
2. Substitution overlaps: at most 11 per team on every frame; exactly the three
   documented rows were dropped, and they are listed in notes.
3. Possession: the live-frame value is the source's PossessionFlag; dead-ball frames
   carry the last live value; possession.csv is derived.
4. speed is m/s (matches position steps, trailing 1 s mean).
5. Resampling metadata (optional fields) and tracking_fps_original = 10.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.loaders import wcsf_groningen as loader  # noqa: E402

GAME = REPO_ROOT / "data" / "standardized" / "wcsf_groningen" / "wcsf_groningen_match1"
if not ((REPO_ROOT / "data/standardized/wcsf_groningen").is_dir() and (REPO_ROOT / "data/raw/wcsf_groningen").is_dir()):
    print("SKIP: needs data/raw/wcsf_groningen/ and data/standardized/wcsf_groningen/ (not redistributable, not in the public repo)")
    sys.exit(0)
TR = pd.read_parquet(GAME / "tracking.parquet")
BALL = pd.read_parquet(GAME / "ball.parquet")
POSS = pd.read_csv(GAME / "possession.csv")
META = json.loads((GAME / "metadata.json").read_text(encoding="utf-8"))
DROPPED = {(53454, "wcsf_groningen_match1_away_893108"), (56484, "wcsf_groningen_match1_home_889444"),
           (56740, "wcsf_groningen_match1_home_890443")}


def on_cm(v):
    return np.isclose(v * 100, np.round(v * 100), atol=1e-6)


def test_quality_flags():
    m = TR.quality_flag == "measured"
    assert set(TR.quality_flag.unique()) == {"measured", "interpolated"}
    assert 0.49 < m.mean() < 0.51, f"measured share {m.mean():.3f}"
    cm = on_cm(TR.x.to_numpy()) & on_cm(TR.y.to_numpy())
    assert cm[m].mean() > 0.999 and cm[~m].mean() < 0.4, (cm[m].mean(), cm[~m].mean())
    n_m, n_i = int(m.sum()), int((~m).sum())
    assert n_m + n_i == len(TR)
    note = next(n for n in META["notes"] if n.startswith("Tracking delivered at 10 Hz"))
    assert f"{n_m:,} measured + {n_i:,} interpolated = {len(TR):,}" in note, "notes carry stale flag counts"
    bm = BALL.quality_flag == "measured"
    assert (bm == (BALL.frame % 2 == 0)).all(), "ball measured frames are not the even 100 ms frames"


def test_substitution_overlaps_dropped():
    per = TR.groupby(["period", "frame", "team_id"]).size()
    assert per.max() == 11 and per.min() == 11, f"players per team {per.min()}..{per.max()}"
    raw = loader.load()
    side = np.where(raw.group_id == 1, "home", "away")
    raw_keys = set(zip(raw.timestamp_ms // 100, [f"wcsf_groningen_match1_{a}_{p}" for a, p in zip(side, raw.player_id)]))
    missing = raw_keys - set(zip(TR.frame, TR.player_id))
    assert missing == DROPPED, f"dropped rows {sorted(missing)}"
    note = next(n for n in META["notes"] if n.startswith("Substitution overlaps"))
    for frame, pid in DROPPED:
        assert str(frame) in note and pid.rsplit("_", 1)[1] in note


def test_possession_carried_forward():
    raw = loader.load()
    start = raw.groupby("player_id").timestamp_ms.transform("min") == 0
    src = raw[start & (raw.group_id == 1)].groupby("timestamp_ms")[["AliveFlag", "PossessionFlag"]].first()
    b = BALL.set_index(BALL.frame * 100)
    live = src.AliveFlag == 1
    team = src.PossessionFlag.map({1: "wcsf_groningen_match1_home", 2: "wcsf_groningen_match1_away"})
    assert (b.possession_team_id[live] == team[live]).all(), "live possession differs from the source"
    assert (b.in_play == live).all()
    exp = team.where(live).groupby(b.period).ffill()
    assert (b.possession_team_id.fillna("-") == exp.fillna("-")).all(), "dead-ball possession not carried forward"
    assert set(POSS.source) == {"derived"}


def test_speed_is_ms():
    t = TR.sort_values(["player_id", "period", "frame"])
    g = t.groupby(["player_id", "period"])
    contiguous = g.frame.diff() == 1
    step = (np.hypot(g.x.diff(), g.y.diff()) * 10).where(contiguous)
    trailing = step.groupby([t.player_id, t.period]).transform(lambda s: s.rolling(10, min_periods=10).mean())
    ok = trailing.notna() & (trailing > 0.5)
    ratio = np.median(t.speed[ok] / trailing[ok])
    assert abs(ratio - 1) < 0.01, f"speed / position-derived speed = {ratio:.3f}"


def test_resampling_metadata():
    assert META["tracking_fps_original"] == 10.0
    assert META["source_capture_fps"] == 25.0
    assert META["resampling"]["from_hz"] == 25.0 and META["resampling"]["to_hz"] == 10.0
    assert isinstance(META["smoothing"], str)
    assert META["tracking_type"] == "unknown" and META["id_scope"] == "game"
    assert "competition" not in META


def main() -> int:
    failed = 0
    for test in (test_quality_flags, test_substitution_overlaps_dropped, test_possession_carried_forward,
                 test_speed_is_ms, test_resampling_metadata):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
