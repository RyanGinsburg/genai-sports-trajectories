"""Swapped-caption likelihood test script: request building, guards, offline fake River (no network).

    .venv/bin/python tests/test_trackA_caption_swap.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys

from common_fixtures import REPO_ROOT, run
from test_trackA_river_scripts import SECRET, _exit_msg, no_network

DATA = "data/processed/river/delta_r0p5/caption_test.jsonl"


def _load():
    spec = importlib.util.spec_from_file_location("caption_swap_test",
                                                  REPO_ROOT / "scripts" / "trackA" / "caption_swap_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeRiver:
    """create_model + Model.forward; loss = number of weighted tokens + 0.01 x prompt tokens."""

    def __init__(self):
        self.created, self.data = [], []
        river = self

        class LoraConfig:
            def __init__(self, rank):
                self.rank = rank
        self.LoraConfig = LoraConfig

        class Result:
            def __init__(self, loss):
                self.metrics, self.logprobs = {"loss": loss}, None

        class Model:
            model_id = "fake-model"

            def forward(self, data, loss_fn):
                assert loss_fn == "cross_entropy" and len(data) == 1
                river.data.append(data[0])
                w = data[0]["weights"]
                return Result(sum(w) + 0.01 * sum(1 for x in w if x == 0))

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def create_model(self, base_model, lora=None, checkpoint=None):
                river.created.append((base_model, lora.rank, checkpoint))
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


def test_requests_and_derangement():
    cs = _load()
    recs = cs.pick(cs.load(REPO_ROOT / DATA), 12, 0)
    for swap in ("random", "far"):
        dn = cs.donors(recs, 0, swap)
        assert all(d != i and recs[d]["caption"] != recs[i]["caption"] for i, d in enumerate(dn))
    reqs = cs.build_requests(recs, ["correct", "swapped", "none"], 0, "random")
    assert len(reqs) == 36
    for i in range(0, 36, 3):
        a, b, c = reqs[i: i + 3]
        rec = recs[i // 3]
        assert (a["condition"], b["condition"], c["condition"]) == ("correct", "swapped", "none")
        assert a["input_ids"] == rec["input_ids"] and a["weights"] == rec["weights"]   # (a) = the training datum
        comp = rec["input_ids"][rec["n_prompt"]:]
        for r in (a, b, c):                                     # same clip tokens, prompt weights 0
            assert r["input_ids"][r["n_prompt"]:] == comp
            assert set(r["weights"][: r["n_prompt"]]) == {0.0} and sum(r["weights"]) == rec["n_completion"]
        assert f"Description: {rec['caption']}\n" in a["prompt"] and rec["caption"] not in b["prompt"]
        assert "Description:" not in c["prompt"]


def test_guards_and_dry_run():
    cs = _load()
    name = "_test_swap_dry"
    try:
        with no_network() as out:
            assert cs.main(["--n", "4", "--name", name]) == 0
        s = out.getvalue()
        assert "DRY RUN" in s and "12 x model.forward" in s and "cost" in s
        assert "river_client" not in sys.modules
        with no_network():
            assert "--max-usd" in _exit_msg(cs.main, ["--n", "4", "--name", name, "--run"])
            assert "training checkpoint" in _exit_msg(
                cs.main, ["--n", "4", "--name", name, "--checkpoint", "river://x/sampler_weights/y"])
            assert "exclusive" in _exit_msg(cs.main, ["--n", "4", "--name", name, "--run", "--dry-run", "--max-usd", "1"])
            assert "exceeds --max-usd" in _exit_msg(cs.main, ["--n", "4", "--name", name, "--run", "--max-usd", "0.001"])
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


def test_fake_run_and_summary():
    cs = _load()
    name = "_test_swap_run"
    fake = _FakeRiver()
    cs.import_river = lambda: fake
    try:
        with no_network(SECRET, allow_socketpair=True):
            assert cs.main(["--n", "5", "--name", name, "--run", "--max-usd", "1"]) == 0
        assert fake.created == [("Qwen/Qwen3.5-9B", 32, cs.DEFAULT_CKPT)] and len(fake.data) == 15
        out = REPO_ROOT / "data/processed/river/swap" / name
        rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
        assert len(rows) == 15 and all("loss" in r for r in rows)
        rep = json.loads((out / "report.json").read_text())
        assert rep["n_examples_complete"] == 5
        # fake loss rises with prompt length: 'none' (shorter prompt) is below 'correct'
        assert rep["paired"]["none_minus_correct"]["mean"] < 0
        lo, hi = rep["paired"]["swapped_minus_correct"]["ci95"]
        assert lo <= rep["paired"]["swapped_minus_correct"]["mean"] <= hi
        assert (out / "report.md").exists() and SECRET not in (out / "run.log").read_text()
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run([test_requests_and_derangement, test_guards_and_dry_run, test_fake_run_and_summary]))
