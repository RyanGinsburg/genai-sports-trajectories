"""Speed-only caption pilot: training file, eval prompts, sampling prompt loading, evaluation (no network).

Needs the pilot files: .venv/bin/python scripts/trackA/build_pilot_speed.py

    .venv/bin/python tests/test_trackA_pilot_speed.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types

import numpy as np

from common_fixtures import REPO_ROOT, need_files, run
from test_trackA_river_scripts import SECRET, no_network

D = REPO_ROOT / "data/processed/river/pilot_speed_r0p5"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_training_file():
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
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
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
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
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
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
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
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


class _FakeTrainRiver:
    """Training-side fake: records saves with the step they happened after."""

    def __init__(self):
        self.saves, self.steps, self.created = [], 0, []
        river = self

        class LoraConfig:
            def __init__(self, rank):
                self.rank = rank
        self.LoraConfig = LoraConfig
        res = lambda: types.SimpleNamespace(metrics={"loss": 1.0})  # noqa: E731

        class Model:
            model_id = "fake"

            def forward_backward(self, batch, loss_fn):
                river.steps += 1
                return res()

            def optim_step(self, lr, grad_clip_norm):
                pass

            def forward(self, batch, loss_fn):
                return res()

            def save_weights(self, name, mode):
                river.saves.append((river.steps, name, mode))
                return types.SimpleNamespace(path=f"river://fake/{mode}/{name}", step=river.steps)

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def create_model(self, base_model, lora, checkpoint=None):
                river.created.append(checkpoint)
                return Model()

        class Client:
            def __init__(self, api_key):
                pass

            def get_capabilities(self):
                return ["Qwen/Qwen3.5-9B"]

            def session(self, project):
                return Session()

            def close(self):
                pass
        self.Client = Client


def test_epoch_checkpoints():
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
    rt = _load("river_train")
    fake = _FakeTrainRiver()
    rt.import_river = lambda: fake
    name = "_test_pilot_epochs"
    ckpt = "river://150c45b2-361b-4e42-9a42-796255630e26/weights/delta-full-final"
    try:
        with no_network(SECRET, allow_socketpair=True) as out:
            assert rt.main(["--mode", "caption", "--data-dir", str(D.relative_to(REPO_ROOT)), "--epochs", "2",
                            "--run-name", name, "--resume", ckpt, "--no-decode-check", "--save-every", "0",
                            "--run", "--max-usd", "10"]) == 0
        assert fake.created == [ckpt] and fake.steps == 316
        assert fake.saves == [(158, f"{name}-epoch1", "training"), (158, f"{name}-epoch1-inf", "inference"),
                              (316, f"{name}-final", "training"), (316, f"{name}-final-inf", "inference")]
        saved = json.loads((REPO_ROOT / "data/processed/river/runs" / name / "checkpoints.json").read_text())
        assert [c["tag"] for c in saved] == ["epoch1", "epoch1-inf", "final", "final-inf"]
        assert SECRET not in out.getvalue()
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/runs" / name, ignore_errors=True)


def test_third_epoch_resume_plan():
    need_files(D / "manifest_caption.json", how="run scripts/trackA/build_pilot_speed.py")
    rt = _load("river_train")
    full = rt.batches(1260, 8, 3, 0)
    third = rt.batches(1260, 8, 1, 0, start_epoch=2)
    assert third == [b for b in full if b[0] == 2] and len(third) == 158
    assert third != rt.batches(1260, 8, 1, 0)                      # not epoch 1's order again
    from test_trackA_river_scripts import _exit_msg
    with no_network():
        assert "--start-epoch needs --resume" in _exit_msg(rt.main, [
            "--mode", "caption", "--data-dir", str(D.relative_to(REPO_ROOT)), "--start-epoch", "2", "--no-decode-check"])
    fake = _FakeTrainRiver()
    rt.import_river = lambda: fake
    name = "_test_pilot_e3"
    try:
        with no_network(SECRET, allow_socketpair=True):
            assert rt.main(["--mode", "caption", "--data-dir", str(D.relative_to(REPO_ROOT)), "--epochs", "1",
                            "--start-epoch", "2", "--run-name", name, "--resume", "river://x/weights/pilot-speed-final",
                            "--no-decode-check", "--save-every", "0", "--run", "--max-usd", "5"]) == 0
        assert fake.created == ["river://x/weights/pilot-speed-final"] and fake.steps == 158
        assert [x[1:] for x in fake.saves] == [(f"{name}-final", "training"), (f"{name}-final-inf", "inference")]
        steps = _jsonl(REPO_ROOT / "data/processed/river/runs" / name / "steps.jsonl")
        assert {r["epoch"] for r in steps} == {2}
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/runs" / name, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run([test_training_file, test_eval_prompts_and_sampling_loader, test_evaluation_detects_steering,
                  test_eval_script_writes_report, test_epoch_checkpoints,
                  test_third_epoch_resume_plan]))
