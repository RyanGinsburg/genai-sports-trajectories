"""Regression test: IDSSE standardized output is not mirrored in y.

    python tests/test_idsse_y_axis.py          # plain runner, exit 1 on failure
    pytest tests/test_idsse_y_axis.py          # also works if pytest is installed

scripts/validate_dataset.py cannot detect a y mirror: a converter that flipped y
in tracking *and* events would pass every check. This test uses information
that doesn't depend on our coordinates, on every converted IDSSE game:

1. Throw-in side. DFL ``ThrowIn Side`` is "left"/"right" relative to the throwing
   team's attacking direction. With standard maths axes (+y on the left when facing
   +x), a team attacking +x throws in from its left at y > 0, and a team attacking
   −x throws in from its left at y < 0. Attacking direction comes from
   metadata ``periods`` (checked independently by the validator via goalkeepers).
2. Events vs tracking. Event positions must match the acting player's tracked
   position (+y) far better than the mirrored position (−y). This catches a flip
   applied to tracking but not to events, or the other way round.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STD = REPO_ROOT / "data" / "standardized" / "idsse"

MIN_THROW_INS = 10
MIN_AGREEMENT = 0.95       # share of throw-ins whose Side matches y with standard axes
MAX_EVENT_MEDIAN_M = 6.0   # event vs tracked player, as stored
MIN_MIRROR_MEDIAN_M = 15.0  # event vs tracked player, if y were mirrored


def games() -> list[Path]:
    return sorted(p for p in STD.glob("idsse_*") if (p / "events.csv").exists())


def throw_in_agreement(game: Path) -> tuple[int, float]:
    meta = json.loads((game / "metadata.json").read_text(encoding="utf-8"))
    home_pos = {p["period"]: p["home_attacks_positive_x"] for p in meta["periods"]}
    ev = pd.read_csv(game / "events.csv")
    ti = ev[(ev.event_type == "throw_in") & ev.y.notna() & (ev.y.abs() > 20)]
    agree = 0
    for _, r in ti.iterrows():
        q = json.loads(r.source_event_qualifiers)
        side = next(attrs["Side"] for tag, attrs in q["elements"] if tag == "ThrowIn")
        attacks_pos = home_pos[r.period] if r.team_id == meta["home_team_id"] else not home_pos[r.period]
        left_is_pos_y = attacks_pos  # standard axes: facing +x, left is +y; facing −x, left is −y
        expected = "left" if (r.y > 0) == left_is_pos_y else "right"
        agree += side == expected
    return len(ti), agree / len(ti) if len(ti) else float("nan")


def event_vs_tracking(game: Path) -> tuple[int, float, float]:
    ev = pd.read_csv(game / "events.csv")
    ev = ev[ev.player_id.notna() & ev.x.notna() & (ev.event_type == "play")]
    trk = pd.read_parquet(game / "tracking.parquet", columns=["period", "timestamp", "player_id", "x", "y"])
    ev = ev.assign(timestamp=(ev.timestamp * 25).round() / 25)
    trk = trk.assign(timestamp=(trk.timestamp * 25).round() / 25)
    m = ev.merge(trk, on=["period", "timestamp", "player_id"], suffixes=("", "_trk"))
    d = np.hypot(m.x - m.x_trk, m.y - m.y_trk)
    d_mirror = np.hypot(m.x - m.x_trk, -m.y - m.y_trk)
    return len(m), float(np.median(d)), float(np.median(d_mirror))


def test_throw_in_side_matches_standard_axes() -> None:
    assert games(), f"no converted IDSSE games under {STD}"
    for g in games():
        n, share = throw_in_agreement(g)
        assert n >= MIN_THROW_INS, f"{g.name}: only {n} throw-ins"
        assert share >= MIN_AGREEMENT, f"{g.name}: throw-in Side agrees in {share:.0%} (y mirrored?)"


def test_events_match_tracking_not_mirror() -> None:
    assert games(), f"no converted IDSSE games under {STD}"
    for g in games():
        n, med, med_mirror = event_vs_tracking(g)
        assert n > 100, f"{g.name}: only {n} events matched to tracking"
        assert med <= MAX_EVENT_MEDIAN_M, f"{g.name}: event-to-player median {med:.1f} m"
        assert med_mirror >= MIN_MIRROR_MEDIAN_M, f"{g.name}: mirrored median only {med_mirror:.1f} m"


def main() -> int:
    if not games():
        print(f"FAIL: no converted IDSSE games under {STD}")
        return 1
    failed = 0
    for g in games():
        n, share = throw_in_agreement(g)
        m, med, med_mirror = event_vs_tracking(g)
        print(f"{g.name}: throw-ins {n}, Side agrees {share:.0%} | play events {m}, "
              f"median to player {med:.1f} m (mirrored {med_mirror:.1f} m)")
    for test in (test_throw_in_side_matches_standard_axes, test_events_match_tracking_not_mirror):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
