"""Multi-tag retrain: training file, eval prompts, scorer, prompt layer (no network).

Needs the files: .venv/bin/python scripts/trackA/build_multitag.py

    .venv/bin/python tests/test_trackA_multitag.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys

import numpy as np

from common_fixtures import REPO_ROOT, need_files, run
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
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_multitag.py")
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
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_multitag.py")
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


# ---------------------------------------------------------------- scorer (multitag_eval.py)

_POOL = None


def _pool():
    """Train clips as fake model output (their measured tags are known exactly)."""
    global _POOL
    if _POOL is None:
        _POOL = [{"clip_id": r["clip_id"], "speed": r["speed_measured"], "crossings": r["cross_tag"],
                  "completion": r["completion"]} for r in _jsonl(D / "caption_train.jsonl")]
    return _POOL


def _fake_samples(mode: str) -> list[dict]:
    """obey: clips nearest both requested tags; speed_only: nearest speed among 1-crossing clips;
    ignore_own: the prompt's own test clip; ignore_random: a random train clip, whatever the prompt."""
    pool = _pool()
    test = {r["clip_id"]: r for r in _jsonl(D / "caption_test.jsonl")}
    rng = random.Random(0)
    out = []
    for r in _jsonl(D / "eval_prompts.jsonl"):
        q = r["requested"]
        if mode == "obey":
            ranked = sorted(pool, key=lambda c: (abs(c["crossings"] - q["crossings"]), abs(c["speed"] - q["speed"]),
                                                 c["clip_id"]))
        elif mode == "speed_only":
            ranked = sorted((c for c in pool if c["crossings"] == 1),
                            key=lambda c: (abs(c["speed"] - q["speed"]), c["clip_id"]))
        for k in range(r["num_samples"]):
            if mode in ("obey", "speed_only"):
                text = ranked[k]["completion"]
            elif mode == "ignore_own":
                text = test[r["clip_id"]]["completion"]
            else:
                text = rng.choice(pool)["completion"]
            out.append({**{x: v for x, v in r.items() if x != "prompt"}, "sample_index": k, "text": text, "error": None})
    out[0] = {**out[0], "text": "garbage\n"}                       # an invalid sample is excluded
    return out


def test_scorer_ranks_and_clip_bootstrap():
    me = _load("multitag_eval")
    assert list(me.ranks([3, 1, 1, 2])) == [3.0, 0.5, 0.5, 2.0]
    assert np.isclose(me.spearman([0, 0, 1, 1, 3], [1, 2, 3, 4, 5]), np.corrcoef([0.5, 0.5, 2.5, 2.5, 4], [0, 1, 2, 3, 4])[0, 1])
    rows = [{"clip_id": f"c{i}", "x": i, "y": 2 * i + (j - 0.5)} for i in range(10) for j in range(2)]
    seen = []

    def stat(rs):
        counts = {}
        for r in rs:
            counts[r["clip_id"]] = counts.get(r["clip_id"], 0) + 1
        seen.append(all(c % 2 == 0 for c in counts.values()))          # both samples of a clip, always together
        return me.slope([r["x"] for r in rs], [r["y"] for r in rs])
    lo, hi = me.clip_boot(rows, stat, n=200)
    assert all(seen) and lo <= 2 <= hi


def test_scorer_obeys_and_ignores():
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_multitag.py")
    me = _load("multitag_eval")
    obey = me.evaluate(me.measure(_fake_samples("obey")))
    assert obey["n_valid"] == 359 and obey["pass"]
    for t in ("speed", "crossings"):
        s = obey["tags"][t]
        assert s["pass"]["spearman"] and s["pass"]["slope"], (t, s)
        assert s["asked"]["spearman"] > 0.9 and s["dose"]["slope"] > 0.8 and s["dose"]["ci95"][0] > 0.5
    lv = obey["tags"]["crossings"]["dose"]["by_level"]
    assert lv["0"]["mean_generated"] == 0 and lv["3"]["mean_generated"] == 3
    rnd = me.evaluate(me.measure(_fake_samples("ignore_random")))
    assert not rnd["pass"]
    for t in ("speed", "crossings"):
        s = rnd["tags"][t]
        assert not s["pass"]["tag"] and not s["pass"]["slope"] and abs(s["asked"]["spearman"]) < 0.3, (t, s)
    own = me.evaluate(me.measure(_fake_samples("ignore_own")))      # right as stated, but no dose-response
    assert not own["pass"]
    for t in ("speed", "crossings"):
        s = own["tags"][t]
        assert s["pass"]["spearman"] and abs(s["dose"]["slope"]) < 1e-9 and not s["pass"]["slope"]
    sp = me.evaluate(me.measure(_fake_samples("speed_only")))       # tags are scored separately
    assert sp["tags"]["speed"]["pass"]["tag"] and not sp["tags"]["crossings"]["pass"]["tag"] and not sp["pass"]


def test_scorer_script_writes_report():
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_multitag.py")
    me = _load("multitag_eval")
    tmp = REPO_ROOT / "data/processed/river/samples/_test_multitag_eval"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in _fake_samples("obey")))
        with no_network():
            assert me.main(["--samples", str(tmp / "samples.jsonl")]) == 0
        md = (tmp / "multitag_report.md").read_text()
        assert "## speed" in md and "## crossings" in md and "**Retrain (both tags pass): pass**" in md
        rep = json.loads((tmp / "multitag_report.json").read_text())
        assert len(rep["rows"]) == 360
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run([test_training_file, test_eval_prompts, test_scorer_ranks_and_clip_bootstrap,
                  test_scorer_obeys_and_ignores, test_scorer_script_writes_report, test_prompt_layer]))
