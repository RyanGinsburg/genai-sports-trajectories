"""Synthetic matches for the src/common tests (no files read or written)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.common.load import Match  # noqa: E402

HOME, AWAY = "syn_home", "syn_away"


def run(tests) -> int:
    """Plain runner: print PASS/FAIL per test, return exit code."""
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001 - report any failure
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


def synthetic_match(fps: float = 10.0, n_frames: int = 200, periods: tuple[int, ...] = (1, 2),
                    home_attacks_pos_x: tuple[bool, ...] = (True, False), labels: bool = True,
                    dataset: str = "syn", quality: str | None = "measured") -> Match:
    """22 players (11 per team) on every frame of every period, moving at constant velocity.

    Home players sit at negative x when home attacks +x (own goal at -x), so the data
    agree with the metadata. Player h0/a0 is the deepest (goalkeeper) of each team.
    Ball: on every frame, in_play True.
    """
    rows, brows = [], []
    players = []
    for side, team in (("h", HOME), ("a", AWAY)):
        for i in range(11):
            pid = f"{side}{i}"
            players.append({"player_id": pid, "team_id": team, "source_player_id": pid, "name": None,
                            "jersey_number": (20 - i) if labels else np.nan,
                            "position": ("GK" if i == 0 else f"P{i}") if labels else None,
                            "starting": True})
    for p, hpos in zip(periods, home_attacks_pos_x):
        hs = 1 if hpos else -1
        for f in range(n_frames):
            ts = f / fps
            for side, team in (("h", HOME), ("a", AWAY)):
                ts_sign = hs if side == "h" else -hs
                for i in range(11):
                    depth = -50 + 4 * i                      # 0 = deepest (GK)
                    x = ts_sign * depth + 0.1 * ts
                    y = -30 + 5 * i + 0.05 * ts
                    rows.append({"game_id": "syn", "period": p, "timestamp": ts, "player_id": f"{side}{i}",
                                 "team_id": team, "x": x, "y": y, "quality_flag": quality})
            brows.append({"game_id": "syn", "period": p, "timestamp": ts, "x": 0.2 * ts, "y": 0.0, "z": np.nan,
                          "in_play": True})
    pl = pd.DataFrame(players)
    if labels:
        pl.loc[pl.position == "GK", "position"] = "TW"
    meta = {"game_id": "syn", "source_dataset": dataset, "source_game_id": "syn", "tracking_fps_original": fps,
            "home_team_id": HOME, "away_team_id": AWAY, "tracked_team_ids": [HOME, AWAY],
            "tracking_type": "unknown", "coordinate_system": {}, "id_scope": "game",
            "periods": [{"period": p, "home_attacks_positive_x": h} for p, h in zip(periods, home_attacks_pos_x)],
            "notes": []}
    return Match(game_id="syn", dataset=dataset, metadata=meta, players=pl, tracking=pd.DataFrame(rows),
                 ball=pd.DataFrame(brows), events=None, possession=None, anomalies=None, rate_hz=fps)
