"""Clip text format (src/trackA/serialize.py, docs/CLIP_TEXT_FORMAT.md).

    .venv/bin/python tests/test_trackA_serialize.py
"""

from __future__ import annotations

import sys

import numpy as np

from common_fixtures import run
from src.trackA.clips import clips_from_match, load_normalized
from src.trackA.serialize import (KEYFRAME_EVERY, LABELS, MARGIN_M, OFFSET, PITCH, ROUNDINGS, VARIANTS, grid_box,
                                  header, parse, parse_header, serialize, serialize_frames)

EPS = 1e-9


def clamp_box(a, r):
    """Delta clamps to integer grid bounds of the pitch + 5 m (at 1 m: |x| <= 57, |y| <= 39)."""
    gb = grid_box(r)
    a = np.array(a, float)
    a[..., 0] = np.clip(a[..., 0], gb[0] * r - OFFSET[0], gb[1] * r - OFFSET[0])
    a[..., 1] = np.clip(a[..., 1], gb[2] * r - OFFSET[1], gb[3] * r - OFFSET[1])
    return a
_CLIPS = None


def real_clips(n=20):
    global _CLIPS
    if _CLIPS is None:
        _CLIPS = clips_from_match(load_normalized("idsse_DFL-MAT-J03WMX"), "test")
    return _CLIPS[:n]


def synthetic(T=23, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.stack([rng.uniform(-56, 56, (T, 22)), rng.uniform(-38, 38, (T, 22))], -1)
    xy[0, 0] = (52.5, -34.0)                  # pitch corners
    xy[0, 1] = (-52.5, 34.0)
    xy[1, 2] = (0.5, -0.5)                    # .5 ties (banker's rounding still within r/2)
    xy[1, 3] = (-0.25, 0.75)                  # .25 ties at 0.5 m
    xy[2, 4] = (-0.0, 0.0)
    ball = np.stack([rng.uniform(-60, 60, T), rng.uniform(-40, 40, T)], -1)
    return xy, ball


def test_round_trip_within_bound_real_and_synthetic():
    cases = [(c.xy, c.ball) for c in real_clips()] + [synthetic(seed=s) for s in range(5)]
    for v in VARIANTS:
        for r in ROUNDINGS:
            for xy, ball in cases:
                p = parse(serialize(xy, ball, r, v))
                assert p.report["n_ok"] == len(xy) and p.report["validity_rate"] == 1.0, (v, r, p.report)
                exy, eb = (clamp_box(xy, r), clamp_box(ball, r)) if v == "delta" else (xy, ball)   # delta clamps
                e = max(np.max(np.abs(p.xy - exy)), np.max(np.abs(p.ball - eb)))
                assert e <= r / 2 + EPS, (v, r, e)


def test_header_and_slot_map():
    c = real_clips(1)[0]
    s = serialize(c.xy, c.ball, 0.5, "labeled", c.jerseys, 2.5)
    h = parse_header(s)
    assert h["rounding"] == 0.5 and h["variant"] == "labeled" and h["n_frames"] == 50 and h["rate_hz"] == 2.5
    assert h["jerseys"] == c.jerseys and len(h["jerseys"]) == 22
    assert s.splitlines()[1].startswith("slots H1=#") and "A11=#" in s.splitlines()[1]
    assert header(1.0, "nolabel", None).splitlines()[1].split()[1] == "H1=#?"
    line = serialize_frames(c.xy[:1], c.ball[:1], 1.0, "labeled").split()
    assert line[0] == "f0" and [t.split(":")[0] for t in line[1:]] == LABELS


def test_missing_values_round_trip():
    xy, ball = synthetic(T=12)
    xy[3, 5] = np.nan
    xy[4, 5] = np.nan                        # gap, then reappears on a delta line
    ball[7] = np.nan
    for v in VARIANTS:
        p = parse(serialize(xy, ball, 1.0, v))
        assert np.isnan(p.xy[3, 5]).all() and np.isnan(p.ball[7]).all(), v
        assert np.nanmax(np.abs(p.xy - xy)) <= 0.5 + EPS and p.report["n_ok"] == 12, (v, p.report)
        assert p.report["counts"].get("missing_values") == 3, (v, p.report["counts"])


def test_corrupted_text_never_raises():
    c = real_clips(1)[0]
    good = {v: serialize(c.xy, c.ball, 1.0, v) for v in VARIANTS}
    for v, s in good.items():
        lines = s.splitlines()
        corrupt = {
            "empty": "", "none": None, "garbage": "hello world\n%%%\n<|im_end|>",
            "truncated": "\n".join(lines[:22])[:-15],    # 2 header lines + 20 frames, last one cut
            "drop_player": "\n".join(lines[:5] + [" ".join(lines[5].split()[:-2])] + lines[6:]),
            "bad_number": "\n".join(lines[:6] + [lines[6].replace(",", ",x", 1)] + lines[7:]),
            "extra_lines": s + "\n" + lines[-1] + "\nnonsense",
            "nan_tokens": s.replace(lines[4], lines[4].replace("1", "nan", 2)),
        }
        for name, txt in corrupt.items():
            p = parse(txt, rounding=1.0, variant=v, n_frames=50)
            rep = p.report
            assert p.xy.shape[1:] == (22, 2) and p.ball.shape[1:] == (2,), (v, name)
            assert 0.0 <= rep["validity_rate"] <= 1.0, (v, name, rep)
            if name in ("empty", "none", "garbage"):
                assert rep["n_ok"] == 0 and rep["validity_rate"] == 0.0, (v, name, rep)
            elif name == "truncated":
                assert rep["n_lines"] == 20 and rep["counts"].get("truncated_last_line") == 1, (v, rep)
                assert rep["counts"].get("frame_count") == 1, (v, rep)
            elif name == "drop_player":
                assert rep["counts"].get("wrong_count", 0) >= 1 and not p.frame_ok[3], (v, rep)   # lines[5] = frame row 3
            elif name == "extra_lines":
                assert rep["n_lines"] == 52 and rep["counts"].get("frame_count") == 1, (v, rep)
            else:
                assert rep["n_ok"] < 50 and rep["counts"].get("bad_token", 0) >= 1, (v, name, rep)


def test_wrong_count_and_out_of_pitch():
    xy, ball = synthetic(T=3)
    xy[1, 7] = (80.0, 0.0)                   # far outside: |x| > 52.5 + 5
    ball[2] = (0.0, 50.0)
    s = serialize(xy, ball, 1.0, "nolabel", with_header=False)
    p = parse(s, 1.0, "nolabel")
    assert p.report["out_of_pitch_players"] >= 1 and p.report["out_of_pitch_ball"] >= 1
    assert p.report["n_ok"] == 3                     # out of pitch is reported, not a parse failure
    short = "\n".join(" ".join(ln.split()[:21]) for ln in s.splitlines())
    p2 = parse(short, 1.0, "nolabel")
    assert p2.report["n_ok"] == 0 and p2.report["counts"]["wrong_count"] == 3 and np.isnan(p2.xy).all()


def test_delta_needs_keyframe():
    xy, ball = synthetic(T=KEYFRAME_EVERY + 3)
    lines = serialize_frames(xy, ball, 1.0, "delta").splitlines()
    assert not lines[0].startswith("d ") and lines[1].startswith("d ") and not lines[KEYFRAME_EVERY].startswith("d ")
    p = parse("\n".join(lines[1:5]), 1.0, "delta")          # no keyframe: deltas have no base
    assert p.report["n_ok"] == 0 and p.report["counts"].get("delta_no_base", 0) >= 1


def test_delta_real_clips_unclamped_and_no_drift():
    for c in real_clips():
        for r in ROUNDINGS:
            p = parse(serialize(c.xy, c.ball, r, "delta"))
            rep, d = p.report, p.report["drift"]
            assert rep["n_clamped_players"] == 0 and rep["n_clamped_ball"] == 0, rep
            assert d["n_resyncs"] == 4                                    # keyframes at lines 10, 20, 30, 40
            assert abs(d["resync_excess_m"]) < 1.0 and d["n_player_resync_jumps_gt_4p8m"] == 0, d


def test_delta_clamps_runaway_and_resyncs():
    T = 2 * KEYFRAME_EVERY + 1
    xy = np.zeros((T, 22, 2))
    ball = np.zeros((T, 2))
    lines = serialize_frames(xy, ball, 0.5, "delta").splitlines()
    # corrupt the delta lines of the first block: slot 0 runs +20 grid units (10 m) per line in x
    for i in range(1, KEYFRAME_EVERY):
        toks = lines[i].split()
        toks[1] = "20,0"
        lines[i] = " ".join(toks)
    p = parse("\n".join(lines), 0.5, "delta")
    hl = PITCH[0] / 2 + MARGIN_M
    assert np.nanmax(p.xy[:, 0, 0]) <= hl + EPS and p.xy[KEYFRAME_EVERY - 1, 0, 0] == hl      # clamped at the edge
    assert p.report["n_clamped_players"] >= 1 and p.report["n_ok"] == T
    assert p.xy[KEYFRAME_EVERY, 0, 0] == 0.0                         # keyframe resyncs to the true position
    d = p.report["drift"]
    assert d["resync_jump_player_max_m"] == hl and d["n_player_resync_jumps_gt_4p8m"] == 1, d
    assert p.xy[KEYFRAME_EVERY + 1, 0, 0] == 0.0                     # deltas after the keyframe start from it
    q = parse("\n".join(lines), 0.5, "delta", clamp=False)          # without clamping the run-away leaves the pitch
    assert np.nanmax(q.xy[:, 0, 0]) > hl and q.report["n_clamped_players"] == 0


if __name__ == "__main__":
    sys.exit(run([test_round_trip_within_bound_real_and_synthetic, test_header_and_slot_map,
                  test_missing_values_round_trip, test_corrupted_text_never_raises,
                  test_wrong_count_and_out_of_pitch, test_delta_needs_keyframe,
                  test_delta_real_clips_unclamped_and_no_drift, test_delta_clamps_runaway_and_resyncs]))
