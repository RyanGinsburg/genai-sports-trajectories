"""Stride resampling (keep every k-th native frame). No interpolation, no smoothing.

Only exact integer strides are allowed: 25 Hz -> 5 Hz (5), 25 -> 2.5 (10),
10 -> 5 (2), 10 -> 2.5 (4). Any other combination raises ValueError.
Rows keep all their columns, including quality_flag, unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.load import Match, frame_index

_TOL = 1e-9


def stride_for(native_hz: float, target_hz: float) -> int:
    """Number of native frames per target frame; ValueError unless it is an exact integer >= 1."""
    if native_hz <= 0 or target_hz <= 0:
        raise ValueError(f"rates must be positive, got {native_hz} -> {target_hz}")
    s = native_hz / target_hz
    k = int(round(s))
    if k < 1 or abs(s - k) > _TOL:
        raise ValueError(f"{target_hz} Hz is not an exact stride of {native_hz} Hz (ratio {s:g})")
    return k


def frames_for(seconds: float, rate_hz: float) -> int:
    """Number of frames in `seconds` at `rate_hz`; ValueError unless exact."""
    f = seconds * rate_hz
    k = int(round(f))
    if abs(f - k) > 1e-6:
        raise ValueError(f"{seconds} s is not a whole number of frames at {rate_hz} Hz ({f:g})")
    return k


def _phase_of(period: int, phase: int | dict[int, int]) -> int:
    return phase.get(int(period), 0) if isinstance(phase, dict) else int(phase)


def resample_table(df: pd.DataFrame, native_hz: float, target_hz: float,
                   phase: int | dict[int, int] = 0) -> pd.DataFrame:
    """Keep rows whose period frame index (round(timestamp * native_hz)) % stride == phase.

    phase: one offset for all periods, or {period: offset}. Each offset must be in [0, stride).
    """
    k = stride_for(native_hz, target_hz)
    fi = frame_index(df["timestamp"], native_hz)
    ph = np.array([_phase_of(p, phase) for p in df["period"].to_numpy()]) if isinstance(phase, dict) \
        else np.full(len(df), int(phase))
    if ((ph < 0) | (ph >= k)).any():
        raise ValueError(f"phase must be in [0, {k}) for stride {k}")
    return df[(fi % k) == ph].reset_index(drop=True)


def resample_match(match: Match, target_hz: float, phase: int | dict[int, int] = 0) -> Match:
    """Resample tracking and ball of a native-rate match. Events/possession/anomalies are
    time intervals or instants and are kept as they are."""
    if match.rate_hz != match.fps:
        raise ValueError(f"{match.game_id}: already resampled to {match.rate_hz} Hz; resample from native")
    stride_for(match.fps, target_hz)
    tr = resample_table(match.tracking, match.fps, target_hz, phase)
    ball = None if match.ball is None else resample_table(match.ball, match.fps, target_hz, phase)
    return match.copy(tracking=tr, ball=ball, rate_hz=float(target_hz),
                      info={**match.info, "resample_phase": phase})


def best_phase(match: Match, target_hz: float) -> dict[int, int]:
    """{period: phase} that maximizes the share of `measured` rows, as an offset on the
    windows timeline (windows.extract_windows `phase`): period frame index
    = timeline index - period offset, so the period phase is shifted by the offset.

    Returns {} if the match has no quality_flag or every phase is equally measured
    (e.g. IDSSE, 100% measured): then phase 0 is as good as any.
    """
    from src.common.windows import _periods

    k = stride_for(match.fps, target_hz)
    share = measured_share_by_phase(match, target_hz)
    _, _, off = _periods(match)
    out = {}
    for p, by_ph in share.items():
        vals = [v for v in by_ph.values() if v == v]
        if not vals or max(vals) == min(vals):
            continue
        ph_period = max(by_ph, key=lambda q: by_ph[q] if by_ph[q] == by_ph[q] else -1)
        out[p] = (ph_period + off[p]) % k     # window starts are multiples of k on the timeline
    return out


def measured_share_by_phase(match: Match, target_hz: float) -> dict[int, dict[int, float]]:
    """{period: {phase: share of tracking rows with quality_flag 'measured'}} for each phase.

    Useful for WCSF, where half the rows are source-interpolated: the audit found that
    even phases hit only measured rows in P1 and odd phases 95.1% in P2.
    """
    k = stride_for(match.fps, target_hz)
    t = match.tracking
    if "quality_flag" not in t:
        return {}
    fi = frame_index(t["timestamp"], match.fps)
    meas = (t["quality_flag"] == "measured").fillna(False).to_numpy(dtype=bool)   # all-null flag (Metrica) -> not measured
    out = {}
    for p in sorted(t["period"].unique()):
        sel = (t["period"] == p).to_numpy()
        out[int(p)] = {ph: float(meas[sel & (fi % k == ph)].mean()) if (sel & (fi % k == ph)).any() else float("nan")
                       for ph in range(k)}
    return out
