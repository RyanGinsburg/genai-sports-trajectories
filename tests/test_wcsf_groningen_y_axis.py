"""Regression test: WCSF Groningen de-mirroring and y handedness.

    python tests/test_wcsf_groningen_y_axis.py     # plain runner, exit 1 on failure

scripts/validate_dataset.py cannot detect a y mirror. The source gives every team
in its own frame (own goal at -x in both halves), and the converter rotates the
away rows in P1 and the home rows in P2 by 180 degrees. **The global sign of y is
UNCONFIRMED** (see docs/datasets/wcsf_groningen.md §3). This test locks in what is
proven, so that a converter change that mirrors only one team, one period, or the
ball, or that swaps rotation for an x-only flip, fails:

1. Raw: the away ball is exactly the home ball rotated by 180 degrees on every frame
   (so the team frames share handedness).
2. Converted: the ball equals the raw home-row ball, rotated like the home team.
3. Converted: tracking equals the raw positions under the documented per-team,
   per-period rotation (on a sample of rows).
4. Converted: every wide player (|mean y| > 5 m, live play) is on the OPPOSITE side
   in P2 from P1 (a team changing ends is a 180 degree rotation in the stadium frame).
5. Converted: all P2 substitutions of both teams happen on the same touchline.
6. Converted: opponents are closer under the conversion than under an x-only flip.
7. Weak evidence for the global sign (documents the choice; not proof): in-play ball
   flights curl counter-clockwise at least half the time (54% at conversion; a
   right-footed bias gives 63% in IDSSE). A converter that flips y everywhere would
   drop this below 50% and fail.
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
HOME = "wcsf_groningen_match1_home"
P2_START_MS = 3_735_500


def _load():
    raw = loader.load()
    tr = pd.read_parquet(GAME / "tracking.parquet")
    ball = pd.read_parquet(GAME / "ball.parquet")
    meta = json.loads((GAME / "metadata.json").read_text(encoding="utf-8"))
    return raw, tr, ball, meta


if not ((REPO_ROOT / "data/standardized/wcsf_groningen").is_dir() and (REPO_ROOT / "data/raw/wcsf_groningen").is_dir()):
    print("SKIP: needs data/raw/wcsf_groningen/ and data/standardized/wcsf_groningen/ (not redistributable, not in the public repo)")
    sys.exit(0)
RAW, TR, BALL, META = _load()


def test_raw_teams_are_rotated_not_flipped():
    b = RAW.groupby(["period", "timestamp_ms", "group_id"])[["x_ball", "y_ball"]].first().unstack("group_id")
    assert np.allclose(b[("x_ball", 2)], -b[("x_ball", 1)]), "away x_ball != -home x_ball"
    assert np.allclose(b[("y_ball", 2)], -b[("y_ball", 1)]), "away y_ball != -home y_ball"


def test_ball_matches_raw_home_frame():
    h = RAW[RAW.group_id == 1].groupby(["period", "timestamp_ms"])[["x_ball", "y_ball"]].first().reset_index()
    sign = np.where(h.period == 2, -1.0, 1.0)
    b = BALL.sort_values(["period", "frame"])
    h = h.sort_values(["period", "timestamp_ms"])
    assert len(b) == len(h)
    assert np.allclose(b.x.to_numpy(), np.round(h.x_ball.to_numpy() * sign, 3), atol=1e-6)
    assert np.allclose(b.y.to_numpy(), np.round(h.y_ball.to_numpy() * sign, 3), atol=1e-6)


def test_tracking_matches_documented_rotation():
    s = RAW.sample(20_000, random_state=0)
    rot = ((s.period == 1) & (s.group_id == 2)) | ((s.period == 2) & (s.group_id == 1))
    sign = np.where(rot, -1.0, 1.0)
    side = np.where(s.group_id == 1, "home", "away")
    key = pd.DataFrame({"player_id": [f"wcsf_groningen_match1_{a}_{p}" for a, p in zip(side, s.player_id)],
                        "frame": (s.timestamp_ms // 100).to_numpy(),
                        "x_exp": np.round(s.x.to_numpy() * sign, 3), "y_exp": np.round(s.y.to_numpy() * sign, 3)})
    m = key.merge(TR[["player_id", "frame", "x", "y"]], on=["player_id", "frame"])
    assert len(m) >= len(key) - 3, "sampled raw rows missing from tracking"  # 3 dropped overlap rows
    assert np.allclose(m.x, m.x_exp, atol=1e-6) and np.allclose(m.y, m.y_exp, atol=1e-6)


def test_wide_players_switch_sides_with_ends():
    live = TR.merge(BALL[["period", "frame", "in_play"]], on=["period", "frame"])
    live = live[live.in_play]
    m = live.groupby(["player_id", "period"]).y.mean().unstack().dropna()
    wide = m[(m[1].abs() > 5) & (m[2].abs() > 5)]
    assert len(wide) >= 8, f"only {len(wide)} wide players"
    assert (np.sign(wide[1]) == -np.sign(wide[2])).all(), "a wide player keeps its stadium side across halves"


def test_p2_substitutions_on_one_touchline():
    span = TR.groupby(["player_id", "period"]).timestamp.agg(["min", "max"]).reset_index()
    p2 = span[span.period == 2]
    t_end = p2["max"].max()
    entries = p2[p2["min"] > 0]
    ys = [TR[(TR.player_id == r.player_id) & (TR.period == 2) & (TR.timestamp == r["min"])].y.iloc[0]
          for _, r in entries.iterrows()]
    exits = p2[p2["max"] < t_end]
    ys += [TR[(TR.player_id == r.player_id) & (TR.period == 2) & (TR.timestamp == r["max"])].y.iloc[0]
           for _, r in exits.iterrows()]
    assert len(ys) == 10, f"expected 5 substitutions (10 rows), found {len(ys)}"
    assert all(abs(y) > 30 for y in ys), f"substitution not at a touchline: {ys}"
    assert len({np.sign(y) for y in ys}) == 1, f"substitutions on both touchlines: {ys}"


def test_rotation_beats_x_flip():
    p1 = TR[TR.period == 1]
    frames = np.sort(p1.frame.unique())[::200]
    def med(df):
        out = []
        for _, g in df[df.frame.isin(frames)].groupby("frame"):
            h = g[g.team_id == HOME][["x", "y"]].to_numpy(); a = g[g.team_id != HOME][["x", "y"]].to_numpy()
            out.append(np.median(np.min(np.hypot(h[:, None, 0] - a[None, :, 0], h[:, None, 1] - a[None, :, 1]), axis=1)))
        return float(np.median(out))
    flipped = p1.copy()
    flipped.loc[flipped.team_id != HOME, "y"] *= -1
    assert med(p1) < 0.8 * med(flipped), "opponents are not closer under the rotation than under an x-flip"


def curl_share() -> tuple[int, float]:
    b = BALL[(BALL.frame % 2 == 0)].sort_values(["period", "frame"])  # original samples, 5 Hz
    k = b.frame.to_numpy() // 2
    seg = np.cumsum(np.r_[1, (np.diff(k) != 1) | (np.diff(b.period.to_numpy()) != 0)
                         | ~b.in_play.to_numpy()[1:] | ~b.in_play.to_numpy()[:-1]])
    x, y = b.x.to_numpy(), b.y.to_numpy()
    vx, vy = np.diff(x), np.diff(y); same = seg[1:] == seg[:-1]
    sp = np.hypot(vx, vy) * 5
    ang = np.degrees(np.arctan2(vx[:-1] * vy[1:] - vy[:-1] * vx[1:], vx[:-1] * vx[1:] + vy[:-1] * vy[1:]))
    ratio = sp[1:] / np.maximum(sp[:-1], 1e-9)
    good = same[:-1] & same[1:] & (sp[:-1] > 12) & (sp[1:] > 12) & (np.abs(ang) < 25) & (ratio > 0.6) & (ratio < 1.15)
    e = np.diff(np.r_[0, good.astype(np.int8), 0])
    tot = np.array([ang[s:t].sum() for s, t in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if t - s + 1 >= 4])
    tot = tot[np.abs(tot) > 2]
    return len(tot), float((tot > 0).mean())


def test_curl_weak_evidence_direction():
    n, share = curl_share()
    assert n >= 200, f"only {n} ball flights"
    assert share > 0.5, f"counter-clockwise share {share:.1%}: the y sign choice is no longer supported"


def test_metadata_says_unconfirmed():
    assert any("UNCONFIRMED" in n for n in META["notes"]), "notes must say the y sign is unconfirmed"


def main() -> int:
    n, share = curl_share()
    print(f"ball flights {n}, counter-clockwise {share:.1%}")
    failed = 0
    for test in (test_raw_teams_are_rotated_not_flipped, test_ball_matches_raw_home_frame,
                 test_tracking_matches_documented_rotation, test_wide_players_switch_sides_with_ends,
                 test_p2_substitutions_on_one_touchline, test_rotation_beats_x_flip,
                 test_curl_weak_evidence_direction, test_metadata_says_unconfirmed):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
