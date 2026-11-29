"""Canonical player order within a team: one slot per player.

Per-match method (order_method):
  "gk_label+jersey"         goalkeeper by label first, then jersey number ascending.
                            Requires a labelled GK and jersey numbers for every player
                            (IDSSE). guessed = False.
  "gk_label+mean_position"  labelled GK first, the rest by mean position (Metrica G3:
                            positions but no jerseys). guessed = True.
  "mean_position"           no labels (Metrica G1/G2, WCSF): GK = the player deepest
                            towards his own goal on average, then the rest by mean
                            position. guessed = True.

"Mean position" (the documented fallback) = sort by mean depth in the window,
depth = mean x * attack_sign (own goal at low depth), so defenders come before
forwards; ties (|diff| < 1e-9 m) by mean y * attack_sign, then player_id. It is
recomputed per window, so the same player may get a different slot in another window.
The GK heuristic picked the labelled GK in >= 99.44% of team-clips where labels exist
(feasibility_report E3).

If a window lacks a labelled GK although the match has labels (e.g. after a red card),
that window falls back to the heuristic and is marked guessed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GK_LABELS = frozenset({"TW", "Goalkeeper"})
METHOD_JERSEY = "gk_label+jersey"
METHOD_GK_MEANPOS = "gk_label+mean_position"
METHOD_MEANPOS = "mean_position"


def order_method(players: pd.DataFrame, team_ids: tuple[str, ...] | None = None) -> tuple[str, bool]:
    """(method, guessed) for a match, from players.csv."""
    pl = players if team_ids is None else players[players["team_id"].isin(team_ids)]
    pos = pl["position"].astype("string") if "position" in pl else pd.Series([pd.NA] * len(pl), dtype="string")
    is_gk = pos.isin(GK_LABELS).fillna(False)
    teams = pl["team_id"].unique()
    gk_per_team = all(bool(is_gk[pl["team_id"] == tm].any()) for tm in teams)
    jersey_all = "jersey_number" in pl and bool(pl["jersey_number"].notna().all())
    if gk_per_team and jersey_all:
        return METHOD_JERSEY, False
    if gk_per_team:
        return METHOD_GK_MEANPOS, True
    return METHOD_MEANPOS, True


def _by_mean_position(pids: list[str], mean_xy: dict[str, tuple[float, float]], sign: int) -> list[str]:
    def key(pid):
        x, y = mean_xy[pid]
        return (round(x * sign, 9), round(y * sign, 9), pid)
    return sorted(pids, key=key)


def order_team(player_ids: list[str], players: pd.DataFrame, method: str,
               mean_xy: dict[str, tuple[float, float]], attack_sign: int) -> tuple[list[str], bool]:
    """Order one team's players present in a window. Returns (ordered ids, guessed).

    mean_xy: {player_id: (mean x, mean y)} over the window (needed for the fallback).
    attack_sign: +1 if this team attacks +x in the window's period, else -1.
    """
    pl = players.set_index("player_id")
    pids = list(player_ids)
    if not pids:
        return [], False
    labelled = [p for p in pids if str(pl.at[p, "position"]) in GK_LABELS] if "position" in pl else []
    if method in (METHOD_JERSEY, METHOD_GK_MEANPOS) and len(labelled) == 1:
        gk, guessed = labelled[0], method != METHOD_JERSEY
    else:
        gk = _by_mean_position(pids, mean_xy, attack_sign)[0]      # deepest = heuristic GK
        guessed = True
    rest = [p for p in pids if p != gk]
    if method == METHOD_JERSEY and not guessed:
        rest = sorted(rest, key=lambda p: (int(pl.at[p, "jersey_number"]), p))
    else:
        rest = _by_mean_position(rest, mean_xy, attack_sign)
    return [gk] + rest, guessed


def assign_slots(window_players: dict[str, list[str]], players: pd.DataFrame, method: str,
                 mean_xy: dict[str, tuple[float, float]], attack_sign: dict[str, int]
                 ) -> tuple[dict[str, int], bool]:
    """Slots for all players in a window. window_players = {"home": [...], "away": [...]}.

    Home players get slots 0..n_home-1 in canonical order, away players follow.
    Returns ({player_id: slot}, guessed for this window).
    """
    slots, guessed, base = {}, False, 0
    for side in ("home", "away"):
        order, g = order_team(window_players[side], players, method, mean_xy, attack_sign[side])
        guessed |= g
        for i, pid in enumerate(order):
            slots[pid] = base + i
        base += len(order)
    return slots, guessed


def mean_positions(xy: np.ndarray, valid: np.ndarray, pids: list[str]) -> dict[str, tuple[float, float]]:
    """xy (T, P, 2), valid (T, P) -> {pid: (mean x, mean y)} over valid frames (NaN if none)."""
    out = {}
    for j, pid in enumerate(pids):
        v = valid[:, j]
        out[pid] = (float(xy[v, j, 0].mean()), float(xy[v, j, 1].mean())) if v.any() else (np.nan, np.nan)
    return out
