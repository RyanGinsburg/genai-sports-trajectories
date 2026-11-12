"""Plot one frame of a standardized game: players by team, ball, pitch outline.

    python scripts/plot_frame.py --dataset idsse --game idsse_DFL-MAT-J03WMX --period 1 --timestamp 0
    python scripts/plot_frame.py --dataset idsse --game idsse_DFL-MAT-J03WMX --period 1 --timestamp 1500 --in-play

Reads only data/standardized/<dataset>/<game_id>/ (any dataset). Snaps to the
nearest tracked timestamp (or, with --in-play, the first in-play frame at or
after it). Writes a PNG to data/figures/<dataset>/ (git-ignored) unless --out is given.
Coordinates are drawn exactly as stored: no flipping or normalization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
STD_ROOT = REPO_ROOT / "data" / "standardized"
FIG_ROOT = REPO_ROOT / "data" / "figures"

# Validated (dataviz validate_palette.js, light mode): categorical slots 1-2.
SURFACE = "#fcfcfb"
HOME, AWAY = "#2a78d6", "#eb6834"
INK, INK_MUTED, LINE = "#1f1f1e", "#6b6b68", "#c9c9c4"


def draw_pitch(ax, length: float, width: float) -> None:
    hl, hw = length / 2, width / 2
    kw = dict(fill=False, color=LINE, lw=1.2, zorder=1)
    ax.add_patch(Rectangle((-hl, -hw), length, width, **kw))
    ax.plot([0, 0], [-hw, hw], color=LINE, lw=1.2, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * hl - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, **kw))  # penalty area
        ax.add_patch(Rectangle((s * hl - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, **kw))     # goal area
        ax.add_patch(Rectangle((s * hl - (0 if s > 0 else 2), -3.66), 2, 7.32, **kw))          # goal
        ax.add_patch(Arc((s * (hl - 11), 0), 18.3, 18.3, theta1=127 if s > 0 else -53,
                         theta2=233 if s > 0 else 53, color=LINE, lw=1.2, zorder=1))
    ax.plot(0, 0, "o", color=LINE, ms=3, zorder=1)


def pick_frame(tracking: pd.DataFrame, ball: pd.DataFrame | None, period: int, ts: float,
               in_play: bool) -> float:
    times = np.unique(tracking.loc[tracking.period == period, "timestamp"])
    if in_play and ball is not None and "in_play" in ball:
        if ball.in_play.isna().all():
            raise SystemExit("--in-play: this game has no in_play values (all null); pick a timestamp instead")
        known = ball.in_play.fillna(False).astype(bool)  # null = unknown, never treated as in play
        live = ball[(ball.period == period) & (ball.timestamp >= ts) & known]
        if live.empty:
            raise SystemExit(f"no in-play frame at or after {ts} s in period {period}")
        ts = float(live.timestamp.iloc[0])
    return float(times[np.abs(times - ts).argmin()])


def plot(dataset: str, game: str, period: int, ts: float, in_play: bool, out: Path | None) -> Path:
    gdir = STD_ROOT / dataset / game
    meta = json.loads((gdir / "metadata.json").read_text(encoding="utf-8"))
    tracking = pd.read_parquet(gdir / "tracking.parquet")
    ball = pd.read_parquet(gdir / "ball.parquet") if (gdir / "ball.parquet").exists() else None
    players = pd.read_csv(gdir / "players.csv")
    t = pick_frame(tracking, ball, period, ts, in_play)
    fr = tracking[(tracking.period == period) & (tracking.timestamp == t)].merge(
        players[["player_id", "jersey_number"]], on="player_id", how="left")
    b = ball[(ball.period == period) & (ball.timestamp == t)] if ball is not None else pd.DataFrame()

    L, W = meta.get("pitch_length_m") or 105.0, meta.get("pitch_width_m") or 68.0
    home_pos = next(p["home_attacks_positive_x"] for p in meta["periods"] if p["period"] == period)
    fig, ax = plt.subplots(figsize=(11, 7.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    draw_pitch(ax, L, W)

    teams = [(meta["home_team_id"], meta.get("home_team", "home"), HOME, "o", home_pos),
             (meta["away_team_id"], meta.get("away_team", "away"), AWAY, "s", not home_pos)]
    for team_id, name, color, marker, attacks_pos in teams:
        g = fr[fr.team_id == team_id]
        arrow = "→ +x" if attacks_pos else "← −x"
        ax.scatter(g.x, g.y, s=150, c=color, marker=marker, edgecolors=SURFACE, linewidths=2, zorder=3,
                   label=f"{name} ({len(g)}), attacks {arrow}")
        for _, r in g.iterrows():
            if pd.notna(r.jersey_number):
                ax.annotate(str(int(r.jersey_number)), (r.x, r.y), xytext=(0, 9), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK, zorder=4)
    ball_txt = "no ball row"
    if len(b):
        r = b.iloc[0]
        ax.scatter([r.x], [r.y], s=70, c=INK, marker="o", edgecolors=SURFACE, linewidths=2, zorder=5,
                   label="ball")
        z = f", z {r.z:.2f} m" if "z" in b and pd.notna(r.z) else ""
        state = ("" if "in_play" not in b else ", in-play unknown" if pd.isna(r.in_play)
                 else ", in play" if bool(r.in_play) else ", dead ball")
        ball_txt = f"ball ({r.x:.1f}, {r.y:.1f}){z}{state}"

    frame_txt = f", source frame {int(fr.frame.iloc[0])}" if "frame" in fr and len(fr) else ""
    ax.set_title(f"{meta.get('home_team', '')} vs {meta.get('away_team', '')}  ·  {game}\n"
                 f"period {period}, t = {t:.2f} s{frame_txt}  ·  {ball_txt}",
                 fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel("x (m): along pitch length, origin at centre spot", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("y (m): across pitch width (+y left of +x)", color=INK_MUTED, fontsize=9)
    ax.set_xlim(-L / 2 - 4, L / 2 + 4)
    ax.set_ylim(-W / 2 - 4, W / 2 + 4)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-50, 51, 10))
    ax.set_yticks(np.arange(-30, 31, 10))
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=LINE, lw=0.4, alpha=0.5, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9,
              labelcolor=INK)
    fig.tight_layout()

    out = out or FIG_ROOT / dataset / f"{game}_p{period}_t{t:07.2f}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--timestamp", type=float, default=0.0)
    ap.add_argument("--in-play", action="store_true", help="first in-play frame at or after --timestamp")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    print(plot(a.dataset, a.game, a.period, a.timestamp, a.in_play, a.out))


if __name__ == "__main__":
    main()
