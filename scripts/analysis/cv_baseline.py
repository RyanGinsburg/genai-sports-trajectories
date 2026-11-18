"""Step 6 of the feasibility audit: constant-velocity extrapolation on one IDSSE match.

    .venv/bin/python scripts/analysis/cv_baseline.py [--game idsse_DFL-MAT-J03WMX]

A kinematic rule, not a learned model. numpy/pandas only. For anchor times t0 every
2 s (native 25 Hz grid), each player's velocity is (p(t0) - p(t0 - 1 s)) / 1 s and the
prediction is p(t0) + v * dt. For horizons H = 1, 2, 5, 10 s:
  ADE = mean displacement error over all native frames in (t0, t0 + H]
  FDE = displacement error at t0 + H
in metres, averaged over (anchor, player) pairs where the player has a row on every
frame of [t0 - 1 s, t0 + 10 s] in the same period, so every horizon uses the same pairs.
Reported for all anchors and for anchors whose whole window is in play
(ball.in_play true on every frame). A constant-position rule (v = 0) and the ball
(same rule) are reported for scale.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import STD_ROOT, dense, load_game  # noqa: E402

HORIZONS = (1, 2, 5, 10)
ANCHOR_EVERY_S = 2


def errors(traj: np.ndarray, fps: int, zero_v: bool = False) -> dict[int, tuple[float, float]]:
    """traj: (n, T, 2) with T = 11 s * fps + 1 frames, index fps = t0. Returns {H: (ADE, FDE)}."""
    t0 = fps
    p0 = traj[:, t0]
    v = np.zeros_like(p0) if zero_v else (traj[:, t0] - traj[:, 0])   # per 1 s
    out = {}
    for H in HORIZONS:
        k = np.arange(1, H * fps + 1)
        pred = p0[:, None, :] + v[:, None, :] * (k[None, :, None] / fps)
        err = np.linalg.norm(traj[:, t0 + k] - pred, axis=2)
        out[H] = (float(err.mean()), float(err[:, -1].mean()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="idsse_DFL-MAT-J03WMX")
    a = ap.parse_args()
    g = load_game(STD_ROOT / "idsse" / a.game, tracking_cols=["period", "timestamp", "player_id", "team_id", "x", "y"])
    D = dense(g)
    fps = int(D["fps"])
    T = 11 * fps + 1
    N = len(D["period"])
    anchors = np.arange(fps, N - 10 * fps, ANCHOR_EVERY_S * fps)
    pl_trajs, pl_live, b_trajs, b_live = [], [], [], []
    for t0 in anchors:
        seg = slice(t0 - fps, t0 - fps + T)
        per = D["period"][seg]
        if per[0] != per[-1]:
            continue
        live = bool((D["in_play"][seg] == 1).all())
        P = np.transpose(D["pos"][seg], (1, 0, 2))           # (players, T, 2)
        ok = ~np.isnan(P).any(axis=(1, 2))
        pl_trajs.append(P[ok])
        pl_live += [live] * int(ok.sum())
        B = D["ball"][seg]
        if not np.isnan(B).any():
            b_trajs.append(B[None])
            b_live.append(live)
    P = np.concatenate(pl_trajs).astype(np.float64)
    B = np.concatenate(b_trajs).astype(np.float64)
    pl_live, b_live = np.array(pl_live), np.array(b_live)
    print(f"game {a.game}: {len(anchors)} anchors every {ANCHOR_EVERY_S} s; player pairs {len(P):,} "
          f"(in-play windows {int(pl_live.sum()):,}); ball windows {len(B):,} (in play {int(b_live.sum()):,})")
    rows = []
    for who, X, live in (("players", P, pl_live), ("ball", B, b_live)):
        for subset, mask in (("all", np.ones(len(X), bool)), ("in_play", live)):
            for rule, zv in (("const_velocity", False), ("const_position", True)):
                for H, (ade, fde) in errors(X[mask], fps, zero_v=zv).items():
                    rows.append({"object": who, "subset": subset, "rule": rule, "horizon_s": H,
                                 "ADE_m": round(ade, 2), "FDE_m": round(fde, 2), "n": int(mask.sum())})
    df = pd.DataFrame(rows)
    print(df.pivot_table(index=["object", "subset", "rule"], columns="horizon_s", values=["ADE_m", "FDE_m"]).to_string())
    # Text serialization at 1 m rounding: displacement between a position and its rounded value
    q = P[:, fps].reshape(-1, 2)
    qe = np.linalg.norm(q - np.round(q), axis=1)
    print(f"\nrounding players to 1 m (positions at t0): mean error {qe.mean():.3f} m, max {qe.max():.3f} m, n {len(qe):,}")


if __name__ == "__main__":
    main()
