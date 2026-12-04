"""Orientation check: matplotlib frames at shot events of one IDSSE match, raw vs normalized.

    .venv/bin/python scripts/trackA/render_orientation_pngs.py [--game idsse_DFL-MAT-J03WMX]

For each chosen shot, one PNG with two panels at the tracking frame nearest the shot:
left = coordinates as stored in data/standardized (no flip), right = after
common.normalize.normalize_match (Track A frame: home should attack +x in every period).
The shot location from events.csv is marked with an X; the shooter's team is in the title.
A shot is usually taken toward the goal the shooting team attacks, so you can judge the
direction from the picture. Written to data/figures/trackA/ (git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from plot_frame import AWAY, HOME, INK, INK_MUTED, SURFACE, draw_pitch  # noqa: E402
from src.common.load import load_match  # noqa: E402
from src.common.normalize import normalize_match  # noqa: E402
from src.trackA.allowlist import assert_allowed  # noqa: E402

OUT = REPO_ROOT / "data" / "figures" / "trackA"
# (period, team side, rank among that side's shots in that period): P1 home, P1 away, P2 home
DEFAULT_PICKS = ((1, "home", 5), (1, "away", 2), (2, "home", 1))


def frame_at(m, period: int, ts: float):
    t = m.tracking[m.tracking.period == period]
    times = np.unique(t.timestamp)
    tt = times[np.argmin(np.abs(times - ts))]
    pl = t[t.timestamp == tt]
    b = m.ball[(m.ball.period == period) & (np.isclose(m.ball.timestamp, tt))]
    return tt, pl, b


def panel(ax, m, period, ts, shot_xy, title):
    L, W = m.metadata["pitch_length_m"], m.metadata["pitch_width_m"]
    draw_pitch(ax, L, W)
    tt, pl, b = frame_at(m, period, ts)
    jersey = dict(zip(m.players.player_id, m.players.jersey_number))
    for team, col in ((m.home_team_id, HOME), (m.away_team_id, AWAY)):
        p = pl[pl.team_id == team]
        ax.scatter(p.x, p.y, s=150, c=col, edgecolors="white", linewidths=0.8, zorder=3)
        for _, r in p.iterrows():
            ax.text(r.x, r.y, str(int(jersey[r.player_id])), ha="center", va="center", fontsize=6.5,
                    color="white", weight="bold", zorder=4)
    if len(b):
        ax.scatter(b.x, b.y, s=45, c="white", edgecolors=INK, linewidths=1.2, zorder=5)
    ax.scatter([shot_xy[0]], [shot_xy[1]], marker="x", s=120, c=INK, linewidths=2, zorder=6)
    ax.set_xlim(-L / 2 - 4, L / 2 + 4)
    ax.set_ylim(-W / 2 - 6, W / 2 + 4)
    ax.set_aspect("equal")
    ax.set_xticks([-50, -25, 0, 25, 50])
    ax.set_yticks([-30, 0, 30])
    ax.tick_params(labelsize=7, colors=INK_MUTED)
    ax.set_xlabel("x (m)  →  +x", fontsize=8, color=INK_MUTED)
    ax.set_title(title, fontsize=9, color=INK)
    return tt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="idsse_DFL-MAT-J03WMX")
    a = ap.parse_args()
    assert_allowed(a.game)
    raw = load_match(a.game)
    norm, info = normalize_match(raw)
    meta = raw.metadata
    home, away = meta["home_team"], meta["away_team"]
    ev = raw.events
    shots = ev[ev.event_type == "shot_at_goal"].copy()
    shots["side"] = np.where(shots.team_id == raw.home_team_id, "home", "away")
    nshots = norm.events.loc[shots.index]
    OUT.mkdir(parents=True, exist_ok=True)
    flags = {int(p["period"]): p["home_attacks_positive_x"] for p in meta["periods"]}
    for k, (period, side, rank) in enumerate(DEFAULT_PICKS, 1):
        sel = shots[(shots.period == period) & (shots.side == side)]
        i = sel.index[rank - 1]
        s, ns = shots.loc[i], nshots.loc[i]
        team = home if side == "home" else away
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
        mm, ss = divmod(float(s.timestamp), 60)
        tt = panel(axes[0], raw, period, s.timestamp, (s.x, s.y),
                   f"RAW (as stored). metadata: home_attacks_positive_x = {flags[period]} in P{period}")
        panel(axes[1], norm, period, s.timestamp, (ns.x, ns.y),
              f"NORMALIZED (Track A). home sign P{period} = {info.home_sign[period]:+d}")
        fig.suptitle(f"{a.game}  P{period} {int(mm):02d}:{ss:04.1f}  shot by {team} ({side}, "
                     f"{'blue' if side == 'home' else 'orange'})  X = shot location from events.csv\n"
                     f"blue = {home} (home), orange = {away} (away); nearest tracking frame t = {tt:.2f} s",
                     fontsize=10, color=INK)
        fig.tight_layout()
        out = OUT / f"orientation_{k}_P{period}_{side}_shot_t{int(s.timestamp)}.png"
        fig.savefig(out, dpi=130, facecolor=SURFACE)
        plt.close(fig)
        print(f"{out}  (raw shot x = {s.x:+.1f}, normalized shot x = {ns.x:+.1f})")


if __name__ == "__main__":
    main()
