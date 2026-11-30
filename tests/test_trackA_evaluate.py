"""evaluate.py end to end with fake models (ground truth, constant velocity); no network.

    .venv/bin/python tests/test_trackA_evaluate.py
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

from common_fixtures import REPO_ROOT, run
from src.common import baselines, metrics
from src.trackA import tokenizer as tok
from src.trackA.fake_models import CV_WINDOW_S, fake_text
from src.trackA.serialize import OFFSET, grid_box


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rs, ev = _load("river_sample"), _load("evaluate")
_CACHE = {}


def prompts_and_clips(fmt):
    if fmt not in _CACHE:
        recs = rs.build_prompts(fmt, 0.5, 8.0, 6, 0, k_steer=1)
        clips = {c.clip_id: c for c, _, _ in rs.test_clips()}
        _CACHE[fmt] = (recs, clips)
    return _CACHE[fmt]


def fake(fmt, model):
    recs, clips = prompts_and_clips(fmt)
    out = []
    for r in recs:
        t = fake_text(r, clips[r["clip_id"]], model)
        if t is not None:
            out.append({**{k: v for k, v in r.items() if k != "prompt"}, "sample_index": 0,
                        "text": t + tok.eos_token(), "model": f"fake-{model}"})
    return out


def test_ground_truth_fake():
    with tempfile.TemporaryDirectory() as td:
        rep = ev.evaluate(fake("delta", "gt"), Path(td), export_viewer=True)
        assert len(list((Path(td) / "viewer").glob("*.json"))) == rep["n_samples"]
    assert rep["validity"]["validity_rate_mean"] == 1.0 and rep["validity"]["fully_valid_share"] == 1.0
    c = rep["continuation"]
    assert c["n_samples"] == 115 and c["n_fully_valid"] == 115 and c["horizon_frames"] == 30
    for h, row in c["all_filled"]["model"].items():
        assert row["ade"] <= 0.25 and row["fde"] <= 0.25 * np.sqrt(2), (h, row)      # rounding error only
        assert row["ade"] < c["all_filled"]["constant_velocity"][h]["ade"]
    for pair, pr in rep["steering"].items():
        for col, m in pr["metrics"].items():
            assert m["direction_as_expected"], (pair, col, m)
    assert rep["validity"]["delta"]["clips_with_resync_jump_gt_4p8m"] == 0


def test_cv_fake_equals_baseline():
    for fmt in ("nolabel", "delta"):
        rep = ev.evaluate(fake(fmt, "cv"), Path(tempfile.mkdtemp()), export_viewer=False)
        _, clips = prompts_and_clips(fmt)
        T, C = [], []
        gb = grid_box(0.5)
        lo = np.array([gb[0] * 0.5 - OFFSET[0], gb[2] * 0.5 - OFFSET[1]])
        hi = np.array([gb[1] * 0.5 - OFFSET[0], gb[3] * 0.5 - OFFSET[1]])
        for c in clips.values():
            h = np.concatenate([c.xy[:20], c.ball[:20, None]], 1)
            cv = baselines.constant_velocity(h, 30, 2.5, vel_window_s=CV_WINDOW_S)[:, :22]
            T.append(c.xy[20:])
            C.append(np.clip(cv, lo, hi) if fmt == "delta" else cv)               # delta clamps to pitch + 5 m
        direct = metrics.ade_fde_at(np.array(C), np.array(T), [5, 10, 20, 30])
        got = rep["continuation"]["all_filled"]["model"]
        for (h, (a, f)), key in zip(direct.items(), ("2s", "4s", "8s", "12s")):
            assert abs(got[key]["ade"] - a) <= 0.25 and abs(got[key]["fde"] - f) <= 0.36, (fmt, key, got[key], a, f)
        if fmt == "nolabel":                    # unclamped: the evaluator's own CV row is the same baseline
            assert abs(rep["continuation"]["all_filled"]["constant_velocity"]["12s"]["ade"] - direct[30][0]) < 1e-9


def test_invalid_output_is_counted_and_filled():
    s = fake("delta", "gt")[:3]
    s[0] = {**s[0], "text": "garbage"}
    lines = s[1]["text"].splitlines()
    s[1] = {**s[1], "text": "\n".join(lines[:12])}                          # truncated after 12 frames
    rep = ev.evaluate(s, Path(tempfile.mkdtemp()), export_viewer=False)
    c = rep["continuation"]
    assert c["n_samples"] == 3 and c["n_fully_valid"] == 1
    assert 0 < rep["validity"]["validity_rate_mean"] < 1
    assert c["fully_valid_only"]["model"]["12s"]["ade"] <= 0.25


def test_best_of_k_min_ade():
    cv = [x for x in fake("nolabel", "cv")][:5]         # nolabel: no clamping, so sample 0 equals the CV baseline
    gt = {x["id"]: x for x in fake("nolabel", "gt") if x["kind"] == "continue"}
    samples = []
    for x in cv:                                    # per prompt: sample 0 = CV, 1 = ground truth, 2 = CV
        samples += [{**x, "sample_index": 0}, {**gt[x["id"]], "sample_index": 1}, {**x, "sample_index": 2}]
    rep = ev.evaluate(samples, Path(tempfile.mkdtemp()), export_viewer=False)
    bk = rep["continuation"]["best_of_k"]
    assert bk["n_prompts"] == 5 and bk["k"] == [3]
    for h in ("2s", "4s", "8s", "12s"):
        assert bk["min_over_k"][h]["ade"] <= 0.25                                   # the GT sample wins
        assert abs(bk["single_sample"][h]["ade"] - bk["constant_velocity"][h]["ade"]) <= 0.25   # sample 0 = CV
    assert ev.evaluate(fake("delta", "gt")[:4], Path(tempfile.mkdtemp()), export_viewer=False)[
        "continuation"]["best_of_k"] is None                                       # k = 1: no best-of-k section


if __name__ == "__main__":
    sys.exit(run([test_ground_truth_fake, test_cv_fake_equals_baseline, test_invalid_output_is_counted_and_filled,
                  test_best_of_k_min_ade]))
