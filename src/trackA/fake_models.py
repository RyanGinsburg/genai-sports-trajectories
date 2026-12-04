"""Offline stand-ins for the fine-tuned model, writing text exactly where River's samples go.

  gt  ground truth: continue prompts get the true continuation, caption prompts the true clip
      of the caption's source clip (the best a model could do; ADE = rounding error only)
  cv  constant velocity (common.baselines, vel_window_s = 0.8 s: 1 s is off-grid at 2.5 Hz)
      for continue prompts, players and ball; caption prompts are skipped (no history)

Used to prove scripts/trackA/evaluate.py end to end without calling River.
"""

from __future__ import annotations

import numpy as np

from src.common import baselines
from src.trackA.examples import frames_text

CV_WINDOW_S = 0.8


def cv_continuation(clip, in_frames: int) -> tuple[np.ndarray, np.ndarray]:
    hist = np.concatenate([clip.xy[:in_frames], clip.ball[:in_frames, None, :]], axis=1)   # (T_in, 23, 2)
    pred = baselines.constant_velocity(hist, clip.n_frames - in_frames, clip.rate_hz, vel_window_s=CV_WINDOW_S)
    return pred[:, :22], pred[:, 22]


def fake_text(prompt_rec: dict, clip, model: str) -> str | None:
    fmt, r = prompt_rec["format"], prompt_rec["rounding"]
    if prompt_rec["kind"] == "continue":
        k = prompt_rec["in_frames"]
        if model == "gt":
            return frames_text(clip.xy[k:], clip.ball[k:], fmt, r)
        if model == "cv":
            xy, ball = cv_continuation(clip, k)
            return frames_text(xy, ball, fmt, r)
    else:
        if model == "gt":
            return frames_text(clip.xy, clip.ball, fmt, r)
        if model == "cv":
            return None
    raise ValueError(f"unknown fake model {model!r}")
