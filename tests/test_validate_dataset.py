"""Tests for scripts/validate_dataset.py on deliberately altered copies of a real game.

    python tests/test_validate_dataset.py      # plain runner, exit 1 on failure (~2 min)
    pytest tests/test_validate_dataset.py      # also works if pytest is installed

Uses data/standardized/idsse/idsse_DFL-MAT-J03WMX (convert it first). Every copy
lives in a temporary directory; the real output is never touched.

1. Broken copies (the original 16 plus newer cases): each must produce a FAIL or WARN
   on the named check.
2. Substitution overlap: a team may show 12 players only on a frame where one
   player's last frame meets another's first at identical coordinates (Metrica
   style). Nearby variants must still FAIL.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "scripts"), str(REPO_ROOT)]
import validate_dataset as v  # noqa: E402

GAME = REPO_ROOT / "data/standardized/idsse/idsse_DFL-MAT-J03WMX"
# A real substitution in J03WMX (home): outgoing last frame and incoming first frame are
# consecutive, 0.17 m apart, period 2, t = 985.48 -> 985.52
SUB_OUT, SUB_IN, SUB_PERIOD = "idsse_DFL-OBJ-0002BO", "idsse_DFL-OBJ-J01DVC", 2
SUB_TEAM = "idsse_DFL-CLU-000008"
PER_FRAME_CHECK = f"{SUB_TEAM}: ≤ 11 per frame (12 only at a substitution boundary)"


def run_copy(mutate, keep_anomalies: bool = False) -> v.Report:
    """Copy the game, apply ``mutate(tracking, meta, game_dir)``, validate the copy."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / GAME.name
        shutil.copytree(GAME, d)
        if not keep_anomalies:
            (d / "anomalies.csv").unlink(missing_ok=True)  # would also (correctly) flag the change
        t = pd.read_parquet(d / "tracking.parquet")
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        out = mutate(t, meta, d)
        (out if out is not None else t).to_parquet(d / "tracking.parquet", index=False)
        (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        rep, _ = v.validate_game(d, "idsse")
    return rep


def flagged(rep: v.Report, check_substring: str) -> list[tuple]:
    return [r for r in rep.rows if r[1] in ("FAIL", "WARN") and check_substring in r[2]]


def status_of(rep: v.Report, check_substring: str) -> set[str]:
    return {r[1] for r in rep.rows if check_substring in r[2]}


def _sorted(t: pd.DataFrame) -> pd.DataFrame:
    return t.sort_values(["period", "timestamp", "player_id"], kind="stable").reset_index(drop=True)


# --- broken copies ------------------------------------------------------------

def _twelfth(t, m, d):
    extra = t[(t.player_id == t.player_id.iloc[0]) & (t.period == 1)].head(500).copy()
    extra["player_id"] = "idsse_FAKE"
    return _sorted(pd.concat([t, extra]))


def _team_switch(t, m, d):
    pid = t.player_id.iloc[0]
    other = (set(m["tracked_team_ids"]) - {t.team_id.iloc[0]}).pop()
    t.loc[(t.player_id == pid) & (t.period == 2), "team_id"] = other


def _stale_anomalies(t, m, d):
    a = pd.read_csv(d / "anomalies.csv")
    a.iloc[:-1].to_csv(d / "anomalies.csv", index=False)


BROKEN = [
    ("speed in km/h", lambda t, m, d: t.assign(speed=t.speed * 3.6), "speed is m/s"),
    ("corner origin", lambda t, m, d: t.assign(x=t.x + 52.5, y=t.y + 34), "centre origin"),
    ("centimetres", lambda t, m, d: t.assign(x=t.x * 100, y=t.y * 100), "metres"),
    ("direction flipped in metadata", lambda t, m, d: m["periods"][0].update(home_attacks_positive_x=True), "direction"),
    ("duplicate rows", lambda t, m, d: _sorted(pd.concat([t, t.head(1000)])), "duplicate"),
    ("12th player, no substitution", _twelfth, "per frame"),
    ("NaN coordinates", lambda t, m, d: t.assign(x=t.x.where(t.index % 1000 != 0)), "NaN"),
    ("bad tracking_type", lambda t, m, d: m.update(tracking_type="optical"), "tracking_type"),
    ("missing team_id column", lambda t, m, d: t.drop(columns="team_id"), "required columns"),
    ("10 s gap", lambda t, m, d: t[~((t.period == 1) & (t.timestamp > 100) & (t.timestamp < 110))], "gaps"),
    ("player changes team", _team_switch, "one team"),
    ("timestamps in ms", lambda t, m, d: t.assign(timestamp=t.timestamp * 1000), "1/fps"),
    ("unsorted", lambda t, m, d: t.sample(frac=1, random_state=0), "sorted"),
    ("bad quality_flag", lambda t, m, d: t.assign(quality_flag="observed"), "quality_flag"),
    ("coordinate_system edited", lambda t, m, d: m["coordinate_system"].update(origin="corner"), "coordinate_system"),
    ("teleporting player", lambda t, m, d: t.assign(x=np.where(t.index % 50 == 0, -t.x, t.x)), "jumps"),
    ("id_scope missing", lambda t, m, d: m.pop("id_scope") and None, "required field `id_scope`"),
    ("bad period_start_basis", lambda t, m, d: m["periods"][0].update(period_start_basis="kickoff"),
     "period_start_basis allowed"),
]


def test_broken_copies_are_caught() -> None:
    missed = []
    for name, mutate, check in BROKEN:
        rep = run_copy(mutate)
        hit = flagged(rep, check)
        print(f"  {'CAUGHT' if hit else 'MISSED'} {name:32} {hit[0][1] + ': ' + hit[0][2] if hit else ''}")
        if not hit:
            missed.append(name)
    rep = run_copy(_stale_anomalies, keep_anomalies=True)
    hit = flagged(rep, "anomalies.csv matches tracking")
    print(f"  {'CAUGHT' if hit else 'MISSED'} {'stale anomalies.csv':32} {hit[0][1] + ': ' + hit[0][2] if hit else ''}")
    if not hit:
        missed.append("stale anomalies.csv")
    assert not missed, f"not caught: {missed}"


# --- substitution-boundary overlap ---------------------------------------------

def _overlap(dx: float = 0.0, frames: int = 1):
    """Give the incoming player rows on the outgoing player's last ``frames`` frames,
    at the outgoing player's coordinates shifted by ``dx`` metres."""
    def mutate(t, m, d):
        out_rows = t[(t.player_id == SUB_OUT) & (t.period == SUB_PERIOD)].sort_values("timestamp").tail(frames)
        first_in = t[(t.player_id == SUB_IN) & (t.period == SUB_PERIOD)].timestamp.min()
        assert np.isclose(first_in, out_rows.timestamp.max() + 0.04), "fixture: not a back-to-back substitution"
        new = out_rows.assign(player_id=SUB_IN, x=out_rows.x + dx)
        return _sorted(pd.concat([t, new]))
    return mutate


def test_substitution_overlap_allowed() -> None:
    rep = run_copy(_overlap())
    statuses = status_of(rep, PER_FRAME_CHECK)
    detail = [r[3] for r in rep.rows if PER_FRAME_CHECK in r[2] and "allowed" in r[3]]
    print(f"  one-frame overlap, identical coordinates: {statuses} {detail}")
    assert statuses == {"PASS"}, statuses
    assert detail, "overlap frame not reported as allowed"
    assert rep.worst() != "FAIL", [r for r in rep.rows if r[1] == "FAIL"]


def test_substitution_overlap_variants_rejected() -> None:
    for name, mutate in (("coordinates 10 cm apart", _overlap(dx=0.10)),
                         ("two-frame overlap", _overlap(frames=2))):
        rep = run_copy(mutate)
        statuses = status_of(rep, PER_FRAME_CHECK)
        print(f"  {name}: {statuses}")
        assert "FAIL" in statuses, f"{name} was accepted"


# --- nullable ball fields --------------------------------------------------------

def _ball(change):
    def mutate(t, m, d):
        b = pd.read_parquet(d / "ball.parquet")
        change(b).to_parquet(d / "ball.parquet", index=False)
    return mutate


def test_ball_in_play_and_z_may_be_null() -> None:
    rep = run_copy(_ball(lambda b: b.assign(in_play=b.in_play.astype("boolean").mask(b.index % 7 == 0),
                                            z=b.z.mask(b.index % 5 == 0))))
    ball_fails = [r for r in rep.rows if r[1] == "FAIL" and (r[0] == "ball" or "ball" in r[0])]
    print(f"  null in_play / z: worst {rep.worst()}, ball FAILs {ball_fails}")
    assert rep.worst() != "FAIL" and not ball_fails, ball_fails
    rep = run_copy(_ball(lambda b: b.assign(x=b.x.mask(b.index % 9 == 0))))
    hit = flagged(rep, "no NaN ball positions")
    print(f"  null ball x: {'CAUGHT' if hit else 'MISSED'}")
    assert hit, "a ball row without x was accepted"


def main() -> int:
    if not (GAME / "tracking.parquet").exists():
        print(f"FAIL: {GAME} not converted")
        return 1
    failed = 0
    for test in (test_broken_copies_are_caught, test_substitution_overlap_allowed,
                 test_substitution_overlap_variants_rejected, test_ball_in_play_and_z_may_be_null):
        print(test.__name__)
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
