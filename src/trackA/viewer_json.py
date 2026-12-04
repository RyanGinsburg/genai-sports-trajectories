"""Clip -> viewer JSON (schema in docs/CLIP_TEXT_FORMAT.md, "Viewer JSON"). Read by viewer/index.html."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.trackA.clips import AWAY_COLOR, HOME_COLOR
from src.trackA.serialize import LABELS, N_HOME, N_SLOTS

SCHEMA_VERSION = 1


def _xy(p) -> list | None:
    x, y = float(p[0]), float(p[1])
    if math.isnan(x) or math.isnan(y):
        return None
    return [round(x, 2), round(y, 2)]


def to_viewer(*, clip_id: str, game_id: str, period: int, t_start: float, rate_hz: float,
              xy: np.ndarray, ball: np.ndarray, jerseys, home_name: str = "", away_name: str = "",
              pitch=(105.0, 68.0), caption: str | None = None, source: str = "real",
              validity: dict | None = None, extra: dict | None = None) -> dict:
    xy = np.asarray(xy, float)
    ball = np.asarray(ball, float)
    T = xy.shape[0]
    return {
        "schema": SCHEMA_VERSION, "clip_id": clip_id, "game_id": game_id, "source": source,
        "period": int(period), "t_start": float(t_start), "rate_hz": float(rate_hz),
        "direction": "home attacks +x (normalized)",
        "pitch": {"length": float(pitch[0]), "width": float(pitch[1])},
        "teams": {"home": {"name": home_name, "color": HOME_COLOR}, "away": {"name": away_name, "color": AWAY_COLOR}},
        "slots": [{"slot": i, "label": LABELS[i], "team": "home" if i < N_HOME else "away",
                   "jersey": None if jerseys is None or jerseys[i] is None else int(jerseys[i])}
                  for i in range(N_SLOTS)],
        "frames": [{"t": round(float(t_start) + i / float(rate_hz), 2),
                    "p": [_xy(xy[i, s]) for s in range(N_SLOTS)], "b": _xy(ball[i])} for i in range(T)],
        "caption": caption, "validity": validity, "extra": extra or {},
    }


def clip_to_viewer(clip, caption: str | None = None, source: str = "real", validity=None, extra=None) -> dict:
    return to_viewer(clip_id=clip.clip_id, game_id=clip.game_id, period=clip.period, t_start=clip.t_start,
                     rate_hz=clip.rate_hz, xy=clip.xy, ball=clip.ball, jerseys=clip.jerseys,
                     home_name=clip.home_name, away_name=clip.away_name, pitch=clip.pitch,
                     caption=caption, source=source, validity=validity, extra=extra)


def safe_name(clip_id: str, suffix: str = "") -> str:
    return clip_id.replace("/", "__") + suffix + ".json"


def write(doc: dict, out_dir: Path, suffix: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / safe_name(doc["clip_id"], suffix)
    p.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return p
