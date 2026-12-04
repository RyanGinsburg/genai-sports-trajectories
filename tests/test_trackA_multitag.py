"""Multi-tag retrain: training file, eval prompts, prompt layer (no network).

Needs the files: .venv/bin/python scripts/trackA/build_multitag.py

    .venv/bin/python tests/test_trackA_multitag.py
"""

from __future__ import annotations

import importlib.util
import json
import sys

from common_fixtures import REPO_ROOT, run
from test_trackA_river_scripts import no_network

from src.trackA.prompt_layer import CROSSINGS, SPEED, interpret

D = REPO_ROOT / "data/processed/river/multitag_r0p5"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_training_file():
    bm = _load("build_multitag")
    man = json.loads((D / "manifest_caption.json").read_text())
    assert man["mode"] == "caption" and man["format"] == "delta" and man["multitag"] == ["speed", "crossings"]
    assert {s: man["splits"][s]["n_examples"] for s in ("train", "val", "test")} == {"train": 770, "val": 88, "test": 115}
    recs = _jsonl(D / "caption_train.jsonl")
    assert not {r["game_id"] for r in recs} & {r["game_id"] for r in _jsonl(D / "caption_test.jsonl")}
    for r in recs[::61]:
        assert r["dataset"] == "idsse" and r["n_frames"] == 50
        assert r["prompt"].endswith(f"Tags: speed {r['speed_tag']:.1f}, ball halfway crossings {r['cross_tag']}\n"
                                    "Clip, 20 s (50 frames):\n")
        assert sum(r["weights"][: r["n_prompt"]]) == 0
        p = bm.parse(r["completion"], 0.5, "delta")
        m = bm.measure(p.xy, p.ball, 2.5)
        assert abs(m["speed"] - r["speed_tag"]) <= 0.05 + 1e-9 and m["crossings"] == r["cross_tag"]
    assert len({r["cross_tag"] for r in recs}) >= 5 and len({r["speed_tag"] for r in recs}) >= 20
    with no_network() as out:
        assert _load("river_train").main(["--mode", "caption", "--data-dir", str(D.relative_to(REPO_ROOT)),
                                          "--epochs", "3"]) == 0
    assert "770 examples" in out.getvalue() and "291 steps" in out.getvalue()


def test_eval_prompts():
    ev = _jsonl(D / "eval_prompts.jsonl")
    by = {p: [r for r in ev if r["pair"] == p] for p in ("asked", "speed_dose", "cross_dose")}
    assert [len(v) for v in by.values()] == [60, 60, 60] and all(r["split"] == "test" for r in ev)
    assert {r["requested"]["speed"] for r in by["speed_dose"]} == {1.9, 2.4, 3.0}
    assert {r["requested"]["crossings"] for r in by["cross_dose"]} == {0, 1, 3}
    for r in by["speed_dose"]:                                  # the other tag stays at the clip's own value
        assert r["requested"]["crossings"] == r["real"]["crossings"]
    for r in by["cross_dose"]:
        assert r["requested"]["speed"] == round(r["real"]["speed"], 1)
    for r in by["asked"]:
        assert r["requested"] == {"speed": round(r["real"]["speed"], 1), "crossings": r["real"]["crossings"]}
    dose_clips = {r["clip_id"] for r in by["speed_dose"]}
    assert dose_clips == {r["clip_id"] for r in by["cross_dose"]} and dose_clips <= {r["clip_id"] for r in by["asked"]}
    rs = _load("river_sample")
    recs = rs.load_prompt_file(D / "eval_prompts.jsonl", "delta", 0.5)
    assert len(recs) == 180 and rs.estimate(recs, "Qwen/Qwen3.5-9B")[2] < 5.0


def test_prompt_layer():
    hi, lo = (SPEED["medium"], CROSSINGS["high"]), (SPEED["low"], CROSSINGS["low"])
    cases = {
        "A back-and-forth game": hi,
        "end-to-end football": hi,
        "end-to-end, fast and frantic": (SPEED["high"], CROSSINGS["high"]),
        "slow build-up from the back": lo,
        "patient possession play": lo,
        "back-and-forth but slow": (SPEED["low"], CROSSINGS["high"]),      # tempo word beats the style phrase
        "a one-sided game": (SPEED["medium"], CROSSINGS["low"]),
        "not a back-and-forth game": (SPEED["medium"], CROSSINGS["medium"]),
        "not fast, patient play": lo,                                     # negation stays in its clause
        "speed 2.7 with 2 crossings, back-and-forth": (2.7, 2),           # numbers beat everything
        "the ball crosses halfway 4 times": (SPEED["medium"], 4),
        "speed 9": (4.0, CROSSINGS["medium"]),                            # clamped to the trained range
        "anything": (SPEED["medium"], CROSSINGS["medium"]),
    }
    for text, (sp, cr) in cases.items():
        r = interpret(text)
        assert (r.speed, r.crossings) == (sp, cr), (text, r)
        assert r.matched
    assert interpret("A back-and-forth game").tag_line() == "Tags: speed 2.4, ball halfway crossings 3\n"
    assert "negated: back-and-forth" in interpret("not a back-and-forth game").skipped


if __name__ == "__main__":
    sys.exit(run([test_training_file, test_eval_prompts, test_prompt_layer]))
