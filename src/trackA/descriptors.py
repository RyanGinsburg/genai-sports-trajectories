"""Clip descriptors for captions and for the steering test (IDSSE, normalized: home attacks +x).

One array-based function, describe(), serves real and generated clips, on the 2.5 Hz
samples the model sees (definitions follow scripts/analysis/captions.py (feasibility-audit scripts, kept in the git history), adapted):

  poss_changes        changes of possession between consecutive samples with a known
                      possessor. Real clips: ball.possession_team_id at each sample time
                      (possession_source "data"). Without it (generated clips): the proxy.
  poss_changes_proxy  same from a positions-only proxy: the team of the player nearest the
                      ball when within PROXY_RADIUS_M (2 m), carried forward otherwise.
  half_cross          ball crossings of x = 0 with a +-1 m hysteresis band (audit)
  att3_home/att3_away share of ball samples in the home / away team's attacking third
                      (x > L/6 / x < -L/6); pressure = the larger one, pressure_team = whose
  half_max            max share of ball samples in one half
  speed_mean          mean over the 22 players and the 0.4 s steps of |step| / 0.4 s (m/s);
                      speed_home, speed_away per team. The audit used 1 s displacements at 25 Hz.
  length/width        per team, per sample, x / y extent of the 10 outfield players (GK =
                      slot 0 / 11 from common.ordering, labelled TW in IDSSE), mean over samples;
                      team_area = mean of the two teams' mean(length x width) (m^2)
  carrier_opp_dist    median, over samples where the player nearest the ball is within 3 m,
                      of that player's distance to the nearest opponent (m)
  shot, shot_on_target, goal   IDSSE shot_at_goal events in [t_start, t_start + 20 s)
                      (on target = SuccessfulShot or SavedShot; goal = SuccessfulShot); real only
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.trackA.serialize import N_HOME, N_SLOTS

PROXY_RADIUS_M = 2.0
CARRIER_RADIUS_M = 3.0
HALF_BAND_M = 1.0
GK_SLOTS = (0, N_HOME)


def crossings(x: np.ndarray, band: float = HALF_BAND_M) -> int:
    state, n = 0, 0
    for v in x[~np.isnan(x)]:
        s = 1 if v > band else (-1 if v < -band else 0)
        if s and state and s != state:
            n += 1
        if s:
            state = s
    return n


def changes(seq: np.ndarray) -> int:
    v = seq[~np.isnan(seq)]
    return int((np.diff(v) != 0).sum()) if v.size > 1 else 0


def possession_proxy(xy: np.ndarray, ball: np.ndarray, radius: float = PROXY_RADIUS_M) -> np.ndarray:
    """(T,) 1 home / 0 away / NaN before the first touch: nearest player within radius, carried forward."""
    T = len(xy)
    team = np.r_[np.ones(N_HOME), np.zeros(N_SLOTS - N_HOME)]
    out = np.full(T, np.nan)
    cur = np.nan
    for t in range(T):
        if not np.isnan(ball[t]).any():
            d = np.linalg.norm(xy[t] - ball[t], axis=-1)
            if np.isfinite(d).any():
                j = int(np.nanargmin(d))
                if d[j] <= radius:
                    cur = team[j]
        out[t] = cur
    return out


def _team_shape(xy: np.ndarray, slots: list[int]):
    p = xy[:, slots]
    length = np.nanmax(p[..., 0], axis=1) - np.nanmin(p[..., 0], axis=1)
    width = np.nanmax(p[..., 1], axis=1) - np.nanmin(p[..., 1], axis=1)
    return float(np.nanmean(length)), float(np.nanmean(width)), float(np.nanmean(length * width))


def _speed(xy: np.ndarray, rate_hz: float) -> np.ndarray:
    return np.linalg.norm(np.diff(xy, axis=0), axis=-1) * rate_hz          # (T-1, P)


def describe(xy: np.ndarray, ball: np.ndarray, rate_hz: float, possession: np.ndarray | None = None,
             shots: pd.DataFrame | None = None, pitch=(105.0, 68.0)) -> dict:
    xy = np.asarray(xy, float)
    ball = np.asarray(ball, float)
    L = float(pitch[0])
    bx = ball[:, 0]
    bv = ~np.isnan(bx)
    nb = max(int(bv.sum()), 1)
    proxy = possession_proxy(xy, ball)
    home = list(range(N_HOME))
    away = list(range(N_HOME, N_SLOTS))
    out_h = [s for s in home if s not in GK_SLOTS]
    out_a = [s for s in away if s not in GK_SLOTS]
    sp = _speed(xy, rate_hz)
    lh, wh, ah = _team_shape(xy, out_h)
    la, wa, aa = _team_shape(xy, out_a)
    att3_h = float(((bx > L / 6) & bv).sum() / nb)
    att3_a = float(((bx < -L / 6) & bv).sum() / nb)
    pos_share = float(((bx > 0) & bv).sum() / nb)
    # carrier to nearest opponent
    dists = []
    team = np.r_[np.ones(N_HOME), np.zeros(N_SLOTS - N_HOME)]
    for t in range(len(xy)):
        if not bv[t]:
            continue
        d = np.linalg.norm(xy[t] - ball[t], axis=-1)
        if not np.isfinite(d).any():
            continue
        j = int(np.nanargmin(d))
        if d[j] <= CARRIER_RADIUS_M:
            opp = np.flatnonzero(team != team[j])
            dists.append(float(np.nanmin(np.linalg.norm(xy[t, opp] - xy[t, j], axis=-1))))
    d = {
        "poss_changes_proxy": changes(proxy),
        "half_cross": crossings(bx),
        "att3_home": att3_h, "att3_away": att3_a,
        "pressure": max(att3_h, att3_a), "pressure_team": "home" if att3_h >= att3_a else "away",
        "half_max": max(pos_share, 1 - pos_share) if bv.any() else float("nan"),
        "speed_mean": float(np.nanmean(sp)), "speed_home": float(np.nanmean(sp[:, home])),
        "speed_away": float(np.nanmean(sp[:, away])),
        "length_home": lh, "width_home": wh, "length_away": la, "width_away": wa,
        "team_area": (ah + aa) / 2,
        "carrier_opp_dist": float(np.median(dists)) if dists else float("nan"),
        "n_carrier_samples": len(dists),
    }
    if possession is not None:
        d["poss_changes"] = changes(np.asarray(possession, float))
        d["possession_source"] = "data"
        known = ~np.isnan(possession) & ~np.isnan(proxy)
        d["proxy_agreement"] = float((possession[known] == proxy[known]).mean()) if known.any() else float("nan")
    else:
        d["poss_changes"] = d["poss_changes_proxy"]
        d["possession_source"] = "proxy"
        d["proxy_agreement"] = float("nan")
    if shots is not None:
        d["shot"] = bool(len(shots))
        d["shot_on_target"] = bool(shots["on_target"].any()) if len(shots) else False
        d["goal"] = bool(shots["goal"].any()) if len(shots) else False
    else:
        d["shot"] = d["shot_on_target"] = d["goal"] = None
    return d


# ---------------------------------------------------------------- real clips (match context)

class MatchContext:
    """Per-match lookups for real clips: possession at sample times, shots in a clip."""

    def __init__(self, match):
        self.match = match
        self.fps = match.fps
        b = match.ball
        home = match.home_team_id
        code = np.where(b.possession_team_id == home, 1.0,
                        np.where(b.possession_team_id == match.away_team_id, 0.0, np.nan))
        fi = np.rint(b.timestamp.to_numpy() * self.fps).astype(np.int64)
        self.poss = {}
        for p in np.unique(b.period):
            m = (b.period == p).to_numpy()
            arr = np.full(int(fi[m].max()) + 1, np.nan)
            ok = fi[m] >= 0
            arr[fi[m][ok]] = code[m][ok]
            self.poss[int(p)] = arr
        ev = match.events
        s = ev[ev.event_type == "shot_at_goal"].copy() if ev is not None else pd.DataFrame()
        if len(s):
            q = s.source_event_qualifiers.fillna("")
            s["on_target"] = q.str.contains('"SuccessfulShot"') | q.str.contains('"SavedShot"')
            s["goal"] = q.str.contains('"SuccessfulShot"')
        self.shots = s

    def possession(self, clip) -> np.ndarray:
        arr = self.poss[clip.period]
        fi = np.rint(clip.t_start * self.fps).astype(np.int64) + np.rint(
            np.arange(clip.n_frames) * self.fps / clip.rate_hz).astype(np.int64)
        out = np.full(clip.n_frames, np.nan)
        ok = (fi >= 0) & (fi < len(arr))
        out[ok] = arr[fi[ok]]
        return out

    def shots_in(self, clip) -> pd.DataFrame:
        s = self.shots
        if not len(s):
            return s
        t1 = clip.t_start + clip.n_frames / clip.rate_hz
        return s[(s.period == clip.period) & (s.timestamp >= clip.t_start) & (s.timestamp < t1)]


def describe_clip(clip, ctx: MatchContext) -> dict:
    d = describe(clip.xy, clip.ball, clip.rate_hz, ctx.possession(clip), ctx.shots_in(clip), clip.pitch)
    d.update(clip_id=clip.clip_id, game_id=clip.game_id, split=clip.split, period=clip.period, t_start=clip.t_start)
    return d


# ---------------------------------------------------------------- per-split cache (reference ranges)

def split_descriptors(split: str, refresh: bool = False) -> pd.DataFrame:
    """Descriptors of every real clip of a split, cached at data/processed/trackA/descriptors_<split>.parquet
    (the same cache scripts/trackA/fit_caption_thresholds.py writes)."""
    from pathlib import Path  # noqa: PLC0415

    from src.trackA.clips import clips_from_match, load_normalized, split_games  # noqa: PLC0415
    p = Path(__file__).resolve().parents[2] / "data" / "processed" / "trackA" / f"descriptors_{split}.parquet"
    if p.exists() and not refresh:
        return pd.read_parquet(p)
    rows = []
    for g in split_games(split):
        m = load_normalized(g)
        ctx = MatchContext(m)
        rows += [describe_clip(c, ctx) for c in clips_from_match(m, split)]
    df = pd.DataFrame(rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return df
