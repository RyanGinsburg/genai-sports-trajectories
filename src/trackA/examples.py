"""Prompt / completion rendering for Track A training files and sampling (same text both ways).

Raw text, no chat template (as River's SFT guide renders examples with render(x)); the
completion ends with the tokenizer's EOS (<|im_end|>), appended as a token id, and the
loss covers the completion tokens and the EOS only.

Modes:
  continue  prompt = instructions + header + the first `in_s` seconds of frames;
            completion = the next `out_s` seconds (a fresh delta segment: starts with a keyframe)
  caption   prompt = instructions + caption + header; completion = all frames of the clip
"""

from __future__ import annotations

import numpy as np

from src.trackA.serialize import header, serialize_frames

FORMATS = ("delta", "nolabel")          # Gate 2 decision: the labeled format is not used for training
MODES = ("continue", "caption", "mixed")

_FORMAT_TEXT = {
    "delta": ("a keyframe line every 10 lines with 23 absolute x,y pairs on a non-negative grid "
              "(x = (metres + 60) / grid, y = (metres + 40) / grid); the other lines start with 'd' and give "
              "the change of each pair since the previous line"),
    "nolabel": "23 x,y pairs per line in metres",
}


def instructions(task: str, fmt: str, rounding: float) -> str:
    return (f"Task: {task}\n"
            f"Football tracking at 2.5 Hz, one line per frame: 11 home players (H1-H11), 11 away players "
            f"(A1-A11), then the ball. Format: {fmt}, {_FORMAT_TEXT[fmt]}; grid {rounding:g} m. "
            f"Pitch 105 x 68 m, centre (0, 0); the home team attacks toward +x.\n")


def frames_text(xy, ball, fmt: str, rounding: float) -> str:
    return serialize_frames(np.asarray(xy), np.asarray(ball), rounding, fmt)


def render_continue(clip, fmt: str, rounding: float, in_frames: int) -> tuple[str, str]:
    T = clip.n_frames
    out_frames = T - in_frames
    rate = clip.rate_hz
    prompt = (instructions(f"continue this clip for {out_frames / rate:g} s.", fmt, rounding)
              + header(rounding, fmt, clip.jerseys, rate, T) + "\n"
              + f"Observed, {in_frames / rate:g} s ({in_frames} frames):\n"
              + frames_text(clip.xy[:in_frames], clip.ball[:in_frames], fmt, rounding) + "\n"
              + f"Continuation, {out_frames / rate:g} s ({out_frames} frames):\n")
    completion = frames_text(clip.xy[in_frames:], clip.ball[in_frames:], fmt, rounding)
    return prompt, completion


def render_caption_prompt(caption: str, jerseys, fmt: str, rounding: float, n_frames: int = 50,
                          rate_hz: float = 2.5) -> str:
    return (instructions("generate a clip that matches the description.", fmt, rounding)
            + f"Description: {caption}\n"
            + header(rounding, fmt, jerseys, rate_hz, n_frames) + "\n"
            + f"Clip, {n_frames / rate_hz:g} s ({n_frames} frames):\n")


def render_caption(clip, caption: str, fmt: str, rounding: float) -> tuple[str, str]:
    prompt = render_caption_prompt(caption, clip.jerseys, fmt, rounding, clip.n_frames, clip.rate_hz)
    return prompt, frames_text(clip.xy, clip.ball, fmt, rounding)
