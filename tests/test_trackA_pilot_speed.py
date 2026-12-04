"""Speed-only caption pilot: training file, eval prompts, sampling prompt loading, evaluation (no network).

Needs the pilot files: .venv/bin/python scripts/trackA/build_pilot_speed.py

    .venv/bin/python tests/test_trackA_pilot_speed.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys

import numpy as np

from common_fixtures import REPO_ROOT, run
from test_trackA_river_scripts import no_network

D = REPO_ROOT / "data/processed/river/pilot_speed_r0p5"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_training_file():
    bp = _load("build_pilot_speed")
    man = json.loads((D / "manifest_caption.json").read_text())
    assert man["mode"] == "caption" and man["format"] == "delta" and man["overrides"] == {"input_s": 8.0, "stride_s": 8.0}
    assert {s: man["splits"][s]["n_examples"] for s in ("train", "val", "test")} == {"train": 1260, "val": 289, "test": 359}
    recs = _jsonl(D / "caption_train.jsonl")
    games = {r["game_id"] for r in recs}
    assert all(r["dataset"] == "idsse" and r["split"] == "train" for r in recs)
    assert not games & {r["game_id"] for r in _jsonl(D / "caption_test.jsonl")}          # no match leakage
    for r in recs[::97]:
        assert r["n_frames"] == 20 and r["prompt"].endswith(f"Tags: speed {r['speed_tag']:.1f}\nClip, 8 s (20 frames):\n")
        assert "Description:" not in r["prompt"] and sum(r["weights"][: r["n_prompt"]]) == 0
        xy, ball = bp._reparse(r)
        assert abs(bp.measured_speed(xy, ball, 2.5) - r["speed_tag"]) <= 0.05 + 1e-9
    assert len({r["speed_tag"] for r in recs}) >= 20
    with no_network() as out:                                    # river_train.py validates the files
        assert _load("river_train").main(["--mode", "caption", "--data-dir", str(D.relative_to(REPO_ROOT)),
                                          "--epochs", "1"]) == 0
    assert "1260 examples" in out.getvalue() and "158 steps" in out.getvalue()


def test_eval_prompts_and_sampling_loader():
    ev = _jsonl(D / "eval_prompts.jsonl")
    asked = [r for r in ev if r["pair"] == "speed_asked"]
    dose = [r for r in ev if r["pair"] == "speed_dose"]
    assert len(asked) == 60 and len(dose) == 60 and all(r["split"] == "test" for r in ev)
    assert {r["requested_speed"] for r in dose} == {1.7, 2.4, 3.4}
    assert {r["clip_id"] for r in dose} <= {r["clip_id"] for r in asked}
    for r in asked:
        assert r["requested_speed"] == round(r["real_speed"], 1) and f"Tags: speed {r['requested_speed']:.1f}\n" in r["prompt"]
    rs = _load("river_sample")
    recs = rs.load_prompt_file(D / "eval_prompts.jsonl", "delta", 0.5)
    assert len(recs) == 120 and rs.estimate(recs, "Qwen/Qwen3.5-9B")[2] < 1.5


def _fake_samples(mode: str) -> list[dict]:
    """obey: the test clip whose tag is nearest the requested speed; ignore: the prompt's own clip."""
    ev = _jsonl(D / "eval_prompts.jsonl")
    test = _jsonl(D / "caption_test.jsonl")
    by_clip = {r["clip_id"]: r for r in test}
    out = []
    for r in ev:
        if mode == "obey":
            src = min(test, key=lambda t: (abs(t["speed_tag"] - r["requested_speed"]), t["clip_id"] != r["clip_id"]))
        else:
            src = by_clip[r["clip_id"]]
        for k in range(r["num_samples"]):
            out.append({**r, "sample_index": k, "text": src["completion"], "error": None})
    out[0] = {**out[0], "text": "garbage\n"}                     # one invalid sample is excluded
    return out


def test_evaluation_detects_steering():
    pe = _load("pilot_speed_eval")
    obey = pe.evaluate(pe.measure(_fake_samples("obey")))
    assert obey["n_valid"] == 239
    assert obey["asked"]["spearman"] > 0.95 and obey["dose"]["slope"] > 0.9 and obey["dose"]["ci95"][0] > 0.5
    assert obey["pass"]["spearman"] and obey["pass"]["slope"]
    ign = pe.evaluate(pe.measure(_fake_samples("ignore")))
    lo, hi = ign["dose"]["ci95"]
    assert abs(ign["dose"]["slope"]) < 1e-9 and not ign["pass"]["slope"]
    lv = ign["dose"]["by_level"]
    assert np.isclose(lv["1.7"]["mean_generated"], lv["3.4"]["mean_generated"])


def test_eval_script_writes_report():
    pe = _load("pilot_speed_eval")
    tmp = REPO_ROOT / "data/processed/river/samples/_test_pilot_eval"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in _fake_samples("obey")))
        with no_network():
            assert pe.main(["--samples", str(tmp / "samples.jsonl")]) == 0
        md = (tmp / "pilot_report.md").read_text()
        assert "Dose-response" in md and "**yes**" in md
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run([test_training_file, test_eval_prompts_and_sampling_loader, test_evaluation_detects_steering,
                  test_eval_script_writes_report]))
