"""Attack-direction normalization: the home team attacks +x ("right") in every period.

Uses metadata periods[].home_attacks_positive_x. Where the home team attacks -x, the
period is rotated by 180 degrees: (x, y) -> (-x, -y). A rotation (not a mirror) keeps
handedness, so "left wing" stays the left wing of the attacking team.

The direction is only treated as determined if every period has the flag AND the data
agree with it (home mean x < away mean x exactly when home attacks +x, the audit's
check E4b). Otherwise nothing is changed and DirectionInfo.determined is False: never
guessed.

WCSF: the direction is determined (the converter built the stadium frame so that home
attacks +x in P1, and the data agree), but the global SIGN OF y is unconfirmed
(docs/datasets/wcsf_groningen.md). DirectionInfo.y_sign_confirmed is False there, so
left/right labels for that match may be mirrored. The rotation itself is still exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.common.load import Match

# Datasets whose metadata notes say the global y sign is unconfirmed. Kept as a constant
# and also detected from the notes text (tests check the two agree).
Y_SIGN_UNCONFIRMED_DATASETS = frozenset({"wcsf_groningen"})
_Y_UNCONFIRMED_NOTE = "y sign unconfirmed"


@dataclass
class DirectionInfo:
    game_id: str
    determined: bool
    home_sign: dict[int, int] = field(default_factory=dict)   # +1: home attacks +x as stored; -1: rotate
    data_agrees: dict[int, bool] = field(default_factory=dict)
    y_sign_confirmed: bool = True
    reason: str = ""


def y_sign_confirmed(match: Match) -> bool:
    noted = any(_Y_UNCONFIRMED_NOTE in str(n).lower() for n in match.metadata.get("notes", []))
    return not (noted or match.dataset in Y_SIGN_UNCONFIRMED_DATASETS)


def attack_direction(match: Match) -> DirectionInfo:
    """Read the attack direction per period from metadata and check it against the data."""
    info = DirectionInfo(match.game_id, determined=False, y_sign_confirmed=y_sign_confirmed(match))
    t = match.tracking
    periods = sorted(int(p) for p in t["period"].unique())
    meta_p = {int(pp["period"]): pp.get("home_attacks_positive_x") for pp in match.metadata.get("periods", [])}
    for p in periods:
        flag = meta_p.get(p)
        if not isinstance(flag, bool):
            info.reason = f"period {p}: home_attacks_positive_x missing in metadata"
            return info
        tp = t[t["period"] == p]
        hx = tp.loc[tp["team_id"] == match.home_team_id, "x"].mean()
        ax = tp.loc[tp["team_id"] == match.away_team_id, "x"].mean()
        # attacking +x means defending the -x goal, so on average sitting at lower x
        info.data_agrees[p] = bool((hx < ax) == flag)
        info.home_sign[p] = 1 if flag else -1
    if not all(info.data_agrees.values()):
        bad = [p for p, ok in info.data_agrees.items() if not ok]
        info.reason = f"periods {bad}: metadata direction disagrees with mean team positions"
        info.home_sign = {}
        return info
    info.determined = True
    info.reason = "metadata, confirmed by mean team positions"
    return info


def _rotate(df, sign_by_period: dict[int, int], cols: tuple[tuple[str, str], ...]):
    if df is None:
        return None
    s = df["period"].map(sign_by_period).fillna(1).to_numpy(dtype=float)
    out = df.copy()
    for cx, cy in cols:
        if cx in out:
            out[cx] = out[cx].to_numpy(dtype=float) * s
        if cy in out:
            out[cy] = out[cy].to_numpy(dtype=float) * s
    return out


def normalize_match(match: Match) -> tuple[Match, DirectionInfo]:
    """Return (match with home attacking +x in every period, DirectionInfo).

    If the direction is not determined, the match is returned unchanged with
    info.determined False. Rotates tracking x/y, ball x/y and events x/y, end_x/end_y.
    """
    if match.direction_normalized:
        raise ValueError(f"{match.game_id}: already normalized")
    info = attack_direction(match)
    if not info.determined:
        return match, info
    sg = info.home_sign
    xy = (("x", "y"),)
    return match.copy(
        tracking=_rotate(match.tracking, sg, xy),
        ball=_rotate(match.ball, sg, xy),
        events=_rotate(match.events, sg, (("x", "y"), ("end_x", "end_y"))),
        direction_normalized=True,
        info={**match.info, "direction": info},
    ), info


def normalize_xy(xy: np.ndarray, home_sign: int | np.ndarray) -> np.ndarray:
    """Array form: xy[..., 2] times the per-frame sign (+1 / -1), broadcast over leading axes."""
    s = np.asarray(home_sign, dtype=float)
    return np.asarray(xy, dtype=float) * s[..., None] if s.ndim else np.asarray(xy, dtype=float) * float(s)


def random_mirror(rng: np.random.Generator, *xy_arrays: np.ndarray, p: float = 0.5):
    """Augmentation: with probability p, mirror across the pitch's long axis (y -> -y).

    The attack direction (+x) is kept, but handedness flips: left and right swap. Any
    caption or label that mentions left/right must be swapped by the caller.
    Returns (flipped: bool, *arrays) with arrays copied only when flipped.
    """
    flip = bool(rng.random() < p)
    if not flip:
        return (False, *xy_arrays)
    out = []
    for a in xy_arrays:
        b = np.array(a, dtype=float, copy=True)
        b[..., 1] = -b[..., 1]
        out.append(b)
    return (True, *out)
