"""Swapped-caption likelihood test script: request building, guards, offline fake River (no network).

    .venv/bin/python tests/test_trackA_caption_swap.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types

from common_fixtures import REPO_ROOT, need_files, run
from test_trackA_river_scripts import SECRET, _exit_msg, no_network

DATA = "data/processed/river/delta_r0p5/caption_test.jsonl"


def _load():
    spec = importlib.util.spec_from_file_location("caption_swap_test",
                                                  REPO_ROOT / "scripts" / "trackA" / "caption_swap_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeRiver:
    """create_model + Model.forward; loss = number of weighted tokens + 0.01 x prompt tokens.
    hang_forward_at: the n-th forward (1-based) raises RiverTimeoutError. token_shift: River's
    prompt_token_ids differ from ours (0 = identical)."""

    def __init__(self, hang_forward_at=None, token_shift=0):
        self.created, self.data, self.samples, self.timeouts = [], [], [], []
        river = self

        class RiverError(Exception):
            pass

        class RiverTimeoutError(RiverError):
            pass
        self.RiverError, self.RiverTimeoutError = RiverError, RiverTimeoutError

        class LoraConfig:
            def __init__(self, rank):
                self.rank = rank
        self.LoraConfig = LoraConfig

        class Result:
            def __init__(self, loss):
                self.metrics, self.logprobs = {"loss": loss}, None

        class Model:
            model_id = "fake-model"

            def forward(self, data, loss_fn, timeout):
                assert loss_fn == "cross_entropy" and len(data) == 1 and 0 < timeout <= 600
                river.data.append(data[0])
                river.timeouts.append(timeout)
                if hang_forward_at == len(river.data):
                    raise RiverTimeoutError("timed out")
                w = data[0]["weights"]
                return Result(sum(w) + 0.01 * sum(1 for x in w if x == 0))

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def create_model(self, base_model, lora=None, checkpoint=None, timeout=None):
                assert timeout == 300
                river.created.append((base_model, lora.rank, checkpoint))
                return Model()

            def submit_sampling_batch(self, prompts, *, base_model, checkpoint, num_samples, max_tokens,
                                      return_prompt_token_ids, timeout, **kw):
                from src.trackA import tokenizer as tok
                assert len(prompts) == 1 and num_samples == 1 and max_tokens == 1 and return_prompt_token_ids
                assert "/sampler_weights/" in checkpoint and timeout == 300
                river.samples.append(prompts[0])
                ids = tok.encode(prompts[0])
                ids = ids[:5] + [i + token_shift for i in ids[5:]]
                sample = types.SimpleNamespace(prompt_token_ids=ids, tokens=[1], text="x")
                comp = types.SimpleNamespace(prompt_index=0, sample_index=0, sample=sample, error=None)

                class Pending:
                    request_ids = ["req-1"]

                    async def as_completed(self):
                        yield comp
                return Pending()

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
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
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
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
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
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
    cs = _load()
    name = "_test_swap_run"
    fake = _FakeRiver()
    cs.import_river = lambda: fake
    try:
        with no_network(SECRET, allow_socketpair=True):
            assert cs.main(["--n", "5", "--name", name, "--run", "--max-usd", "1"]) == 0
        assert fake.created == [("Qwen/Qwen3.5-9B", 32, cs.DEFAULT_CKPT)] and len(fake.data) == 15
        assert len(fake.samples) == 1 and "Description:" in fake.samples[0]
        out = REPO_ROOT / "data/processed/river/swap" / name
        rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
        assert len(rows) == 15 and all("loss" in r for r in rows)
        rep = json.loads((out / "report.json").read_text())
        assert rep["n_examples_complete"] == 5 and rep["meta"]["status"] == "complete"
        assert rep["meta"]["token_check"]["status"] == "match" and rep["meta"]["failures"] == []
        assert rep["paired"]["swapped_minus_correct"]["n"] == 5
        # fake loss rises with prompt length: 'none' (shorter prompt) is below 'correct'
        assert rep["paired"]["none_minus_correct"]["mean"] < 0
        lo, hi = rep["paired"]["swapped_minus_correct"]["ci95"]
        assert lo <= rep["paired"]["swapped_minus_correct"]["mean"] <= hi
        assert (out / "report.md").exists() and SECRET not in (out / "run.log").read_text()
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


def _fake_main(cs, fake, name, extra=()):
    cs.import_river = lambda: fake
    cs._HUNG.clear()
    with no_network(SECRET, allow_socketpair=True):
        code = cs.main(["--n", "4", "--name", name, "--run", "--max-usd", "1", *extra])
    out = REPO_ROOT / "data/processed/river/swap" / name
    return code, json.loads((out / "report.json").read_text())


def test_probe_timeout_stops_everything():
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
    cs = _load()
    name = "_test_swap_probe"
    fake = _FakeRiver(hang_forward_at=1)
    try:
        code, rep = _fake_main(cs, fake, name)
        assert code == 2 and len(fake.data) == 1 and fake.samples == []      # nothing after the probe
        assert rep["meta"]["status"] == "probe timeout" and rep["meta"]["failures"][0]["stage"] == "probe"
        assert fake.data[0]["input_ids"] and rep["meta"]["n_forwards_ok"] == 0
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


def test_batch_deadline_and_timeout():
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
    cs = _load()
    name = "_test_swap_deadline"
    try:
        fake = _FakeRiver()
        code, rep = _fake_main(cs, fake, name, ["--batch-timeout", "0"])     # deadline already passed
        assert code == 2 and len(fake.data) == 1 and fake.samples == []
        assert rep["meta"]["status"] == "batch deadline" and rep["meta"]["n_forwards_ok"] == 1
        fake = _FakeRiver(hang_forward_at=5)                                 # a forward times out mid-batch
        code, rep = _fake_main(cs, fake, name)
        assert code == 2 and len(fake.data) == 5 and fake.samples == []
        assert rep["meta"]["status"] == "batch deadline" and rep["meta"]["n_forwards_ok"] == 4
        assert [f["kind"] for f in rep["meta"]["failures"]] == ["timeout"]
        assert all(t <= 600 for t in fake.timeouts)
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


def test_token_check_mismatch():
    need_files(REPO_ROOT / DATA, how="run scripts/trackA/build_training_file.py --mode caption")
    cs = _load()
    name = "_test_swap_tokens"
    try:
        code, rep = _fake_main(cs, _FakeRiver(token_shift=1), name)
        tc = rep["meta"]["token_check"]
        assert code == 0 and tc["status"] == "mismatch" and tc["first_diff"] == 5
        fake = _FakeRiver()
        code, rep = _fake_main(cs, fake, name, ["--no-token-check"])
        assert fake.samples == [] and rep["meta"]["token_check"]["status"].startswith("skipped")
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/swap" / name, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run([test_requests_and_derangement, test_guards_and_dry_run, test_fake_run_and_summary,
                  test_probe_timeout_stops_everything, test_batch_deadline_and_timeout, test_token_check_mismatch]))
