"""Regression test: Metrica standardized output is not mirrored in y.

    python tests/test_metrica_y_axis.py        # plain runner, exit 1 on failure
    pytest tests/test_metrica_y_axis.py        # also works if pytest is installed

scripts/validate_dataset.py cannot detect a y mirror. Metrica's README says the
source y axis runs top to bottom; the converter flips it (y_m = (0.5 - y) * 68).
This test checks that flip against information that doesn't depend on it:

1. Position labels (raw Sample Game 3, the only game with positions). Pushed through
   the converter's own ``to_metres``: a right-sided player (Right Back, Right
   Midfielder, ...) is on the right of their attacking direction. With standard
   maths axes, a team attacking +x has its right at y < 0 and a team attacking -x
   at y > 0. The attacking direction comes from the EPTS metadata.
2. Bench side. Substitutes enter at the halfway line on the bench touchline. In raw
   Game 3 (converted with ``to_metres``) and in every converted CSV game this must be
   the same touchline, which ties the CSV games to the convention checked in 1.
3. Events vs tracking. In every converted game, event positions must match the acting
   player's tracked position far better than the mirrored position. This catches a
   flip applied to tracking but not to events, or the other way round.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.converters.metrica import to_metres  # noqa: E402
from src.loaders import metrica  # noqa: E402

STD = REPO_ROOT / "data" / "standardized" / "metrica"
SIDE_WORDS = {"Right": "right", "Left": "left"}
MIN_LABELLED = 10
MIN_AGREEMENT = 0.85         # 13 of 14 labelled wide players agree in raw Game 3
BENCH_MIN_ABS_Y = 28.0       # substitutes enter within ~6 m of the touchline (|y| <= 34)
MAX_EVENT_MEDIAN_M = 3.0     # event vs tracked acting player, as stored
MIN_MIRROR_MEDIAN_M = 10.0   # same, with y mirrored


def games() -> list[Path]:
    return sorted(p for p in STD.glob("metrica_*") if (p / "events.csv").exists())


def _side(position: str | None) -> str | None:
    if not position:
        return None
    hits = {v for k, v in SIDE_WORDS.items() if f"{k} Back" in position or f"{k} Midfielder" in position}
    return hits.pop() if len(hits) == 1 else None


def position_label_agreement() -> tuple[int, float]:
    t = metrica.read_epts_tracking(3)
    L, W = t.meta["pitch"]
    first_dir = {tid: v["attack_direction_first_half"] for tid, v in t.meta["teams"].items()}
    n = agree = 0
    for j, p in t.players.iterrows():
        side = _side(p.position_type)
        if side is None:
            continue
        for period in (1, 2):
            on = (t.period == period) & ~np.isnan(t.x[:, j])
            if on.sum() < 25 * 60 * 5:  # at least 5 minutes in that period
                continue
            _, y = to_metres(t.x[on, j], t.y[on, j], L, W)
            attacks_pos = (first_dir[p.team_source_id] == "left_to_right") == (period == 1)
            right_is_neg_y = attacks_pos  # facing +x the right is -y; facing -x it is +y
            observed = "right" if (np.mean(y) < 0) == right_is_neg_y else "left"
            n += 1
            agree += observed == side
    return n, agree / n if n else float("nan")


def raw_game3_bench_y() -> list[float]:
    t = metrica.read_epts_tracking(3)
    L, W = t.meta["pitch"]
    out = []
    halftime = t.meta["periods"][2][0]
    for seg in t.meta["segments"][1:]:
        if seg["start_frame"] == halftime:
            continue  # half-time changes happen off the pitch
        k = int(np.flatnonzero(t.frame == seg["start_frame"])[0])
        prev = set(t.meta["segments"][t.meta["segments"].index(seg) - 1]["players"])
        for pid in set(seg["players"]) - prev:
            j = int(np.flatnonzero(t.players.label == pid)[0])
            out.append(float(to_metres(t.x[k, j], t.y[k, j], L, W)[1]))
    return out


def converted_bench_y(game: Path) -> list[float]:
    trk = pd.read_parquet(game / "tracking.parquet", columns=["period", "timestamp", "player_id", "x", "y"])
    starters = set(pd.read_csv(game / "players.csv").query("starting == True").player_id)
    first = trk.sort_values(["period", "timestamp"]).groupby("player_id").head(1)
    subs = first[~first.player_id.isin(starters)]
    subs = subs[subs.x.abs() < 5]  # entered at the halfway line during play
    return subs.y.tolist()


def event_vs_tracking(game: Path) -> tuple[int, float, float]:
    ev = pd.read_csv(game / "events.csv").dropna(subset=["player_id", "x", "y", "frame"])
    trk = pd.read_parquet(game / "tracking.parquet", columns=["period", "frame", "player_id", "x", "y"])
    m = ev.merge(trk, on=["period", "frame", "player_id"], suffixes=("", "_trk"))
    d = np.hypot(m.x - m.x_trk, m.y - m.y_trk)
    d_mirror = np.hypot(m.x - m.x_trk, -m.y - m.y_trk)
    return len(m), float(np.median(d)), float(np.median(d_mirror))


def test_position_labels_match_standard_axes() -> None:
    n, share = position_label_agreement()
    assert n >= MIN_LABELLED, f"only {n} labelled wide player-periods"
    assert share >= MIN_AGREEMENT, f"position labels agree in {share:.0%} (y mirrored?)"


def test_bench_side_same_in_all_games() -> None:
    raw3 = raw_game3_bench_y()
    # one Game 3 "substitution" (frame 110299) swaps IDs in midfield; the rest enter at the touchline
    at_line = np.mean([abs(v) >= BENCH_MIN_ABS_Y for v in raw3]) if raw3 else 0.0
    assert at_line >= 0.8, f"Game 3 entries mostly not at a touchline: {raw3}"
    bench_sign = np.sign(np.median(raw3))
    assert games(), f"no converted Metrica games under {STD}"
    for g in games():
        ys = converted_bench_y(g)
        assert ys, f"{g.name}: no in-play substitutions found"
        # same tolerance as raw Game 3: its frame-110299 change is a handover in midfield
        on_bench_line = np.mean([abs(v) >= BENCH_MIN_ABS_Y and np.sign(v) == bench_sign for v in ys])
        assert on_bench_line >= 0.8 and np.sign(np.median(ys)) == bench_sign, \
            f"{g.name}: substitutes enter at y {ys}, Game 3 bench side is {bench_sign:+.0f}"


def test_events_match_tracking_not_mirror() -> None:
    assert games(), f"no converted Metrica games under {STD}"
    for g in games():
        n, med, med_mirror = event_vs_tracking(g)
        assert n > 100, f"{g.name}: only {n} events matched to tracking"
        assert med <= MAX_EVENT_MEDIAN_M, f"{g.name}: event-to-player median {med:.1f} m"
        assert med_mirror >= MIN_MIRROR_MEDIAN_M, f"{g.name}: mirrored median only {med_mirror:.1f} m"


def main() -> int:
    if not ((REPO_ROOT / "data/standardized/metrica").is_dir() and (REPO_ROOT / "data/raw/metrica").is_dir()):
        print("SKIP: needs data/raw/metrica/ and data/standardized/metrica/ (not redistributable, not in the public repo)")
        sys.exit(0)
    n, share = position_label_agreement()
    print(f"raw Game 3 position labels: {n} wide player-periods, {share:.0%} on the expected side")
    print(f"raw Game 3 substitutes enter at y = {[round(v, 1) for v in raw_game3_bench_y()]}")
    for g in games():
        m, med, med_mirror = event_vs_tracking(g)
        print(f"{g.name}: substitutes enter at y = {[round(v, 1) for v in converted_bench_y(g)]} | "
              f"events {m}, median to acting player {med:.2f} m (mirrored {med_mirror:.1f} m)")
    failed = 0
    for test in (test_position_labels_match_standard_axes, test_bench_side_same_in_all_games,
                 test_events_match_tracking_not_mirror):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
