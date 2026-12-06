"""Window extraction with the feasibility audit's usable-window filters.

Timeline: each match's periods are laid end to end on the NATIVE grid (P1 frames
0..n1-1, then P2, ...), frame index = round(timestamp * fps). Windows of
input_s + horizon_s seconds start at native frame 0 and step by stride_s. This is the
audit's timeline (scripts/analysis/clip_budget.py (feasibility-audit scripts, kept in the git history)), so counts match its tables.

Filters are evaluated on EVERY NATIVE frame inside the window (so counts do not depend
on rate_hz); each can be switched off. Defaults = the audit:
  boundary   window spans two periods
  dead_ball  > dead_ball_max (20%) of frames have ball.in_play == false. If in_play is
             unknown on any frame (null or no ball row: all of Metrica), the flag is not
             set and the window is counted as dead_ball_unknown instead
  lt22       any frame with fewer than 22 tracked players (both teams together)
  sub        the on-pitch roster changes inside the window (a player's first or last
             row that is not at a period edge: substitutions and sendings-off)
  anomaly    any frame inside an anomalies.csv interval (any player)
  ball_miss  any frame without a ball row

Sampling: frames start + phase + k * stride_for(fps, rate_hz), k = 0..T-1, with
T = (input_s + horizon_s) * rate_hz. phase is one offset or {period: offset}; it only
moves the samples inside the window (filters and counts are unchanged). Window starts
are multiples of the resampling stride on the concatenated timeline (checked), so the
phase relative to each period's frame 0 also depends on the earlier periods' lengths.
The per-sample quality_flag is returned. Default phase="auto" = resample.best_phase:
the phase per period with the most `measured` rows. It is {} (phase 0) for IDSSE (all
measured) and Metrica (no flag), and {1: 0, 2: 3} for WCSF at 2.5 and 5 Hz (decision
2026-11-29). With phase 0, WCSF P2 samples would be only 3.7% `measured` (gen_20s_2p5hz);
with auto they are 96.3% (P1: 100% either way).

Presets carry stride_s (val/test, no overlap) and train_stride_s (train, overlapping);
extract_preset / count_preset pick one by `split`.

The match must be at its native rate (filters need native frames). Normalize the
attack direction before extracting if wanted (normalize.normalize_match).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.common import ordering
from src.common.load import Match, frame_index
from src.common.resample import frames_for, stride_for

log = logging.getLogger(__name__)

FILTERS = ("boundary", "dead_ball", "lt22", "sub", "anomaly", "ball_miss")
DEAD_BALL_MAX = 0.20
QUALITY_CODES = {"measured": 0, "estimated": 1, "interpolated": 2}   # -1 = no row or no flag

PRESETS = {
    # Track A: 20 s clips at 2.5 Hz (50 frames); train 50% overlap, val/test none.
    "gen_20s_2p5hz": {"rate_hz": 2.5, "input_s": 20.0, "horizon_s": 0.0, "stride_s": 20.0, "train_stride_s": 10.0},
    # Track B: 2 s input (10 frames) + 5 s horizon (25 frames) at 5 Hz; train stride 1 s, val/test none.
    "pred_7s_5hz": {"rate_hz": 5.0, "input_s": 2.0, "horizon_s": 5.0, "stride_s": 7.0, "train_stride_s": 1.0},
}


# ---------------------------------------------------------------- native per-frame arrays

def _periods(match: Match) -> tuple[list[int], dict[int, int], dict[int, int]]:
    """Periods, frames per period (0..max index of tracking) and their offsets on the timeline."""
    fps = match.fps
    t = match.tracking
    per = sorted(int(p) for p in t["period"].unique())
    n = {p: int(frame_index(t.loc[t["period"] == p, "timestamp"].max(), fps)) + 1 for p in per}
    off, total = {}, 0
    for p in per:
        off[p], total = total, total + n[p]
    return per, n, off


def _timeline_index(df: pd.DataFrame, fps: float, off: dict[int, int], n: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(concatenated index, in-range mask) for rows of a table with period/timestamp."""
    fi = frame_index(df["timestamp"], fps)
    p = df["period"].to_numpy(dtype=np.int64)
    pmax = max(max(off), int(p.max()) if len(p) else 0) + 1
    off_lut = np.full(pmax, -10**12, np.int64)
    lim_lut = np.zeros(pmax, np.int64)
    for k in off:
        off_lut[k], lim_lut[k] = off[k], n[k]
    ok = (fi >= 0) & (fi < lim_lut[p])
    return off_lut[p] + fi, ok


def _codes(values: pd.Series, mapping: dict, missing: int) -> np.ndarray:
    """Vectorized dict lookup for a string column (unknown / null -> missing)."""
    keys = np.array(list(mapping), dtype=object)
    idx = pd.Index(keys).get_indexer(values.astype(object).to_numpy())
    lut = np.r_[np.array(list(mapping.values()), dtype=np.int64), missing]
    return lut[np.where(idx < 0, len(keys), idx)]


def frame_flags(match: Match) -> dict[str, np.ndarray]:
    """Per-native-frame indicator arrays on the concatenated timeline (audit definitions)."""
    if match.rate_hz != match.fps:
        raise ValueError(f"{match.game_id}: filters need the native rate ({match.fps} Hz), match is at {match.rate_hz}")
    fps = match.fps
    per, n, off = _periods(match)
    N = sum(n.values())
    t = match.tracking
    idx, _ = _timeline_index(t, fps, off, n)
    home = (t["team_id"] == match.home_team_id).to_numpy()
    away = (t["team_id"] == match.away_team_id).to_numpy()
    n_players = np.bincount(idx[home | away], minlength=N)[:N]
    ball = np.zeros(N, bool)
    in_play = np.full(N, -1, np.int8)
    if match.ball is not None:
        bi, ok = _timeline_index(match.ball, fps, off, n)
        bi = bi[ok]
        ball[bi] = True
        ip = match.ball["in_play"][ok]
        known = ip.notna().to_numpy()
        in_play[bi[known]] = ip[known].astype(bool).astype(np.int8).to_numpy()
    anom = np.zeros(N, bool)
    an = match.anomalies
    if an is not None:
        for p, s, e in an[["period", "start_time", "end_time"]].itertuples(index=False):
            if int(p) in off:
                a, b = max(int(frame_index(s, fps)), 0), int(frame_index(e, fps)) + 1
                anom[off[int(p)] + a: off[int(p)] + min(b, n[int(p)])] = True
    change = np.zeros(N, bool)   # roster at f differs from f-1 (within a period)
    period = np.empty(N, np.int64)
    for p in per:
        period[off[p]: off[p] + n[p]] = p
        tp = t[t["period"] == p]
        fi = pd.Series(frame_index(tp["timestamp"], fps), index=tp.index)
        span = fi.groupby(tp["player_id"]).agg(["min", "max"])
        change[off[p] + span["min"][span["min"] > 0].to_numpy()] = True
        change[off[p] + span["max"][span["max"] < n[p] - 1].to_numpy() + 1] = True
    return {"period": period, "lt22": n_players < 22, "dead": in_play == 0, "known": in_play >= 0,
            "noball": ~ball, "anom": anom, "change": change, "in_play": in_play,
            "fi": np.concatenate([np.arange(n[p]) for p in per]), "offsets": off}


def window_flags(ff: dict, L: int, stride: int, dead_ball_max: float = DEAD_BALL_MAX) -> pd.DataFrame:
    """Flags for windows of L native frames starting at 0, stride, 2*stride, ..."""
    N = len(ff["period"])
    starts = np.arange(0, N - L + 1, stride)
    ends = starts + L

    def wsum(x, s=starts, e=ends):
        c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
        return c[e] - c[s]

    known_all = wsum(ff["known"]) == L
    return pd.DataFrame({
        "start": starts,
        "boundary": ff["period"][starts] != ff["period"][ends - 1],
        "dead_ball": known_all & (wsum(ff["dead"]) / L > dead_ball_max),
        "dead_ball_unknown": ~known_all,
        "lt22": wsum(ff["lt22"]) > 0,
        "sub": wsum(ff["change"], starts + 1, ends) > 0,
        "anomaly": wsum(ff["anom"]) > 0,
        "ball_miss": wsum(ff["noball"]) > 0,
    })


# ---------------------------------------------------------------- parameters

def _auto_phase(match: Match, rate_hz: float, phase):
    if isinstance(phase, str):
        if phase != "auto":
            raise ValueError(f"phase must be an int, a {{period: int}} dict or 'auto', got {phase!r}")
        from src.common.resample import best_phase
        return best_phase(match, rate_hz)
    return phase


def _resolve(rate_hz, input_s, horizon_s, stride_s, fps, filters, phase):
    rstride = stride_for(fps, rate_hz)
    total_s = input_s + horizon_s
    n_in, n_h = frames_for(input_s, rate_hz), frames_for(horizon_s, rate_hz)
    L = frames_for(total_s, fps)
    step = frames_for(total_s if stride_s is None else stride_s, fps)
    if step < 1:
        raise ValueError("stride must be >= 1 native frame")
    if step % rstride:
        raise ValueError(f"stride {step} native frames is not a multiple of the resampling stride {rstride}")
    for ph in (phase.values() if isinstance(phase, dict) else [phase]):
        if not 0 <= int(ph) < rstride:
            raise ValueError(f"phase must be in [0, {rstride})")
    enabled = set(FILTERS) if filters is None else set(filters)
    unknown = enabled - set(FILTERS)
    if unknown:
        raise ValueError(f"unknown filters {sorted(unknown)}; choose from {FILTERS}")
    return rstride, n_in, n_h, L, step, enabled


@dataclass
class WindowCounts:
    game_id: str
    windows: int
    usable: int
    flagged: dict[str, int]           # per reason, flags overlap (do not sum)
    dead_ball_unknown: int
    filters: tuple[str, ...]
    usable_starts: np.ndarray = field(repr=False, default_factory=lambda: np.array([], np.int64))


def count_windows(match: Match, *, rate_hz: float, input_s: float, horizon_s: float = 0.0,
                  stride_s: float | None = None, filters=None, dead_ball_max: float = DEAD_BALL_MAX,
                  phase: int | dict[int, int] | str = "auto", _ff: dict | None = None) -> WindowCounts:
    """Apply the filters and count windows (nothing is materialized). Logs counts per reason.
    The phase never changes the counts; it is only validated here."""
    phase = _auto_phase(match, rate_hz, phase)
    rstride, n_in, n_h, L, step, enabled = _resolve(rate_hz, input_s, horizon_s, stride_s, match.fps, filters, phase)
    ff = frame_flags(match) if _ff is None else _ff
    w = window_flags(ff, L, step, dead_ball_max)
    on = [f for f in FILTERS if f in enabled]
    usable = ~w[on].any(axis=1) if on else pd.Series(True, index=w.index)
    c = WindowCounts(match.game_id, len(w), int(usable.sum()), {f: int(w[f].sum()) for f in FILTERS},
                     int(w["dead_ball_unknown"].sum()), tuple(on), w.loc[usable, "start"].to_numpy())
    log.info("%s: %d windows, %d usable; flagged %s; dead_ball_unknown %d; filters on %s",
             match.game_id, c.windows, c.usable, c.flagged, c.dead_ball_unknown, list(on))
    return c


# ---------------------------------------------------------------- materialized windows

@dataclass
class Windows:
    """Windows of one match. W windows, T = input_frames + horizon_frames samples, S slots.

    xy[w, t, s] (x, y) in metres, NaN where the slot's player has no row; valid = ~NaN.
    Slots 0..n_home_slots-1 are home players in canonical order (ordering.py), then away.
    quality: QUALITY_CODES per sample (-1 = no row or no flag).
    """
    game_id: str
    dataset: str
    rate_hz: float
    input_frames: int
    horizon_frames: int
    xy: np.ndarray
    valid: np.ndarray
    quality: np.ndarray
    player_ids: np.ndarray
    team: np.ndarray
    n_home_slots: int
    ball: np.ndarray
    ball_valid: np.ndarray
    ball_quality: np.ndarray
    in_play: np.ndarray
    period: np.ndarray
    t_start: np.ndarray
    start_native: np.ndarray
    order_method: str
    order_guessed: np.ndarray
    direction_normalized: bool
    y_sign_confirmed: bool | None
    counts: WindowCounts

    def __len__(self) -> int:
        return len(self.period)

    @property
    def inputs(self) -> np.ndarray:
        return self.xy[:, : self.input_frames]

    @property
    def targets(self) -> np.ndarray:
        return self.xy[:, self.input_frames:]


def _native_dense(match: Match, pids: list[str], off: dict[int, int], n: dict[int, int]):
    fps = match.fps
    N = sum(n.values())
    col = {pid: j for j, pid in enumerate(pids)}
    t = match.tracking
    idx, ok = _timeline_index(t, fps, off, n)
    j = _codes(t["player_id"], col, -1)
    if (j < 0).any():
        raise ValueError(f"{match.game_id}: tracking has player_ids missing from players.csv")
    xy = np.full((N, len(pids), 2), np.nan, np.float32)
    xy[idx[ok], j[ok], 0] = t["x"].to_numpy()[ok]
    xy[idx[ok], j[ok], 1] = t["y"].to_numpy()[ok]
    q = np.full((N, len(pids)), -1, np.int8)
    if "quality_flag" in t:
        qc = _codes(t["quality_flag"], QUALITY_CODES, -1).astype(np.int8)
        q[idx[ok], j[ok]] = qc[ok]
    bxy = np.full((N, 2), np.nan, np.float32)
    bq = np.full(N, -1, np.int8)
    if match.ball is not None:
        b = match.ball
        bi, bok = _timeline_index(b, fps, off, n)
        bxy[bi[bok], 0] = b["x"].to_numpy()[bok]
        bxy[bi[bok], 1] = b["y"].to_numpy()[bok]
        if "quality_flag" in b:
            bq[bi[bok]] = _codes(b["quality_flag"], QUALITY_CODES, -1).astype(np.int8)[bok]
    return xy, q, bxy, bq


def extract_windows(match: Match, *, rate_hz: float, input_s: float, horizon_s: float = 0.0,
                    stride_s: float | None = None, filters=None, dead_ball_max: float = DEAD_BALL_MAX,
                    phase: int | dict[int, int] | str = "auto") -> Windows:
    """Filter and materialize windows sampled at rate_hz. See the module docstring."""
    phase = _auto_phase(match, rate_hz, phase)
    rstride, n_in, n_h, L, step, enabled = _resolve(rate_hz, input_s, horizon_s, stride_s, match.fps, filters, phase)
    ff = frame_flags(match)
    counts = count_windows(match, rate_hz=rate_hz, input_s=input_s, horizon_s=horizon_s, stride_s=stride_s,
                           filters=filters, dead_ball_max=dead_ball_max, phase=phase, _ff=ff)
    per, n, off = _periods(match)
    pids = list(match.players["player_id"])
    is_home = (match.players["team_id"] == match.home_team_id).to_numpy()
    xy_n, q_n, b_n, bq_n = _native_dense(match, pids, off, n)
    T = n_in + n_h
    rel = np.arange(T) * rstride

    def phase_of(p: int) -> int:
        return int(phase.get(p, 0)) if isinstance(phase, dict) else int(phase)
    method, _ = ordering.order_method(match.players, (match.home_team_id, match.away_team_id))
    meta_sign = {int(pp["period"]): (1 if pp.get("home_attacks_positive_x") else -1)
                 for pp in match.metadata.get("periods", [])}
    dinfo = match.info.get("direction")

    starts = counts.usable_starts
    per_win = []
    for s in starts:
        p0 = int(ff["period"][s])
        fr = s + phase_of(p0) + rel
        xy = xy_n[fr]
        v = ~np.isnan(xy[..., 0])
        present = v.any(axis=0)
        hs = 1 if match.direction_normalized else meta_sign.get(p0, 1)
        sides = {"home": [pids[j] for j in np.flatnonzero(present & is_home)],
                 "away": [pids[j] for j in np.flatnonzero(present & ~is_home)]}
        mxy = ordering.mean_positions(xy[:, present], v[:, present], [pids[j] for j in np.flatnonzero(present)])
        slots, guessed = ordering.assign_slots(sides, match.players, method, mxy, {"home": hs, "away": -hs})
        per_win.append((fr, slots, guessed, len(sides["home"]), len(sides["away"])))

    nh = max([w[3] for w in per_win], default=0)
    na = max([w[4] for w in per_win], default=0)
    S, W = nh + na, len(per_win)
    out_xy = np.full((W, T, S, 2), np.nan, np.float32)
    out_q = np.full((W, T, S), -1, np.int8)
    out_ids = np.full((W, S), "", dtype=object)
    col = {pid: j for j, pid in enumerate(pids)}
    for w, (fr, slots, _, h, _a) in enumerate(per_win):
        for pid, sl in slots.items():
            dst = sl if sl < h else nh + (sl - h)
            out_xy[w, :, dst] = xy_n[fr, col[pid]]
            out_q[w, :, dst] = q_n[fr, col[pid]]
            out_ids[w, dst] = pid
    fr_all = np.array([w[0] for w in per_win], dtype=np.int64).reshape(W, T)
    ball = b_n[fr_all] if W else np.zeros((0, T, 2), np.float32)
    periods = ff["period"][fr_all[:, 0]] if W else np.zeros(0, np.int64)
    return Windows(
        game_id=match.game_id, dataset=match.dataset, rate_hz=float(rate_hz), input_frames=n_in, horizon_frames=n_h,
        xy=out_xy, valid=~np.isnan(out_xy[..., 0]), quality=out_q, player_ids=out_ids,
        team=np.r_[np.ones(nh, np.int8), np.zeros(na, np.int8)], n_home_slots=nh,
        ball=ball, ball_valid=~np.isnan(ball[..., 0]), ball_quality=bq_n[fr_all] if W else np.zeros((0, T), np.int8),
        in_play=ff["in_play"][fr_all] if W else np.zeros((0, T), np.int8),
        period=periods, t_start=(ff["fi"][fr_all[:, 0]] / match.fps) if W else np.zeros(0),
        start_native=starts.astype(np.int64) if W else np.zeros(0, np.int64),
        order_method=method, order_guessed=np.array([w[2] for w in per_win], bool),
        direction_normalized=match.direction_normalized,
        y_sign_confirmed=None if dinfo is None else dinfo.y_sign_confirmed,
        counts=counts,
    )


SPLIT_NAMES = (None, "train", "val", "test")


def preset_params(preset: str, split: str | None = None) -> dict:
    """Window parameters of a preset for a split: train uses train_stride_s (overlap),
    val / test / None use stride_s (no overlap)."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    p = dict(PRESETS[preset])
    ts = p.pop("train_stride_s")
    if split == "train":
        p["stride_s"] = ts
    return p


def count_preset(match: Match, preset: str, split: str | None = None, **overrides) -> WindowCounts:
    return count_windows(match, **{**preset_params(preset, split), **overrides})


def extract_preset(match: Match, preset: str, split: str | None = None, **overrides) -> Windows:
    return extract_windows(match, **{**preset_params(preset, split), **overrides})
