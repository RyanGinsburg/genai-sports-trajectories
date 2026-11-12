"""Detect tracking anomalies in standardized tracking (any dataset) for anomalies.csv.

Derived by us from ``tracking.parquet``, which is never modified. Definitions
(docs/DATA_FORMAT.md, thresholds in src/schema.py):

* ``position_jump``: two consecutive rows of the same player, exactly one frame
  apart, whose implied speed exceeds ``ANOMALY_JUMP_SPEED`` (50 m/s). start = the
  row before the jump, end = the row after. ``jump_m`` = distance moved.
* ``frozen_position``: consecutive rows of the same player, each one frame
  apart, with exactly identical x and y for at least ``ANOMALY_FROZEN_MIN_S``
  (1 s) from the first to the last row of the stretch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import schema


def detect(tracking: pd.DataFrame, fps: float) -> pd.DataFrame:
    cols = ["player_id", "period", "timestamp", "x", "y"] + (["frame"] if "frame" in tracking else [])
    t = tracking[cols].sort_values(["player_id", "period", "timestamp"], kind="stable").reset_index(drop=True)
    pid, per, ts = t.player_id.to_numpy(), t.period.to_numpy(), t.timestamp.to_numpy()
    x, y = t.x.to_numpy(), t.y.to_numpy()
    frame = t.frame.to_numpy() if "frame" in t else None

    # step k links row k and row k + 1
    one_frame = (pid[1:] == pid[:-1]) & (per[1:] == per[:-1]) & np.isclose(np.diff(ts), 1 / fps, rtol=0.05)
    dist = np.hypot(np.diff(x), np.diff(y))
    rows = []

    for k in np.flatnonzero(one_frame & (dist * fps > schema.ANOMALY_JUMP_SPEED)):
        rows.append(_row("position_jump", k, k + 1, pid, per, ts, frame,
                         jump_m=round(float(dist[k]), 2), implied_speed_ms=round(float(dist[k] * fps), 1)))

    still = one_frame & (np.diff(x) == 0) & (np.diff(y) == 0)
    edges = np.diff(np.r_[0, still.astype(np.int8), 0])
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):  # steps s..e-1 still
        first, last = s, e  # rows s..e
        if ts[last] - ts[first] >= schema.ANOMALY_FROZEN_MIN_S - 1e-9:
            rows.append(_row("frozen_position", first, last, pid, per, ts, frame))

    out = pd.DataFrame(rows, columns=schema.columns("anomalies.csv"))
    for c in ("start_frame", "end_frame"):
        out[c] = out[c].astype("Int64")
    return out.sort_values(["period", "start_time", "player_id", "anomaly_type"], kind="stable").reset_index(drop=True)


def _row(kind, i, j, pid, per, ts, frame, jump_m=None, implied_speed_ms=None) -> dict:
    return {"anomaly_type": kind, "period": int(per[i]), "player_id": pid[i],
            "start_time": round(float(ts[i]), 3), "end_time": round(float(ts[j]), 3),
            "start_frame": int(frame[i]) if frame is not None else None,
            "end_frame": int(frame[j]) if frame is not None else None,
            "jump_m": jump_m, "implied_speed_ms": implied_speed_ms,
            "duration_s": round(float(ts[j] - ts[i]), 3), "source": "derived"}


def summary(anomalies: pd.DataFrame) -> dict[str, int]:
    counts = anomalies.anomaly_type.value_counts()
    return {k: int(counts.get(k, 0)) for k in sorted(schema.ANOMALY_TYPES)}
