"""River scripts: dry run by default, --run guards, secrets, datum format (no network anywhere).

    .venv/bin/python tests/test_trackA_river_scripts.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import logging
import os
import shutil
import socket
import sys

from common_fixtures import REPO_ROOT, need_files, run
from src.trackA.river_io import RedactFilter, SecretMissing, api_key, to_datum

SECRET = "rv_testSECRET0123456789"
MIXED = REPO_ROOT / "data/processed/river/delta_r0p5/manifest_mixed.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def no_network(env_key=None, allow_socketpair=False):
    """Block sockets, set/unset RIVER_API_KEY, capture stdout/stderr.

    allow_socketpair: asyncio's event loop needs a local socketpair; then only outgoing
    connections (connect / connect_ex / create_connection) are blocked."""
    real = socket.socket
    real_connect, real_connect_ex, real_cc = socket.socket.connect, socket.socket.connect_ex, socket.create_connection

    def boom(*a, **k):
        raise AssertionError("network access attempted")
    old = os.environ.pop("RIVER_API_KEY", None)
    if env_key:
        os.environ["RIVER_API_KEY"] = env_key
    buf = io.StringIO()
    if allow_socketpair:
        socket.socket.connect = socket.socket.connect_ex = boom
        socket.create_connection = boom
    else:
        socket.socket = boom
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        socket.socket = real
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection = real_connect, real_connect_ex, real_cc
        os.environ.pop("RIVER_API_KEY", None)
        if old is not None:
            os.environ["RIVER_API_KEY"] = old


def _exit_msg(fn, *a):
    try:
        fn(*a)
    except SystemExit as e:
        return str(e.code if e.code is not None else "")
    raise AssertionError("expected SystemExit")


def test_train_dry_run_no_network_no_sdk():
    need_files(MIXED, how="run scripts/trackA/build_training_file.py")
    rt = _load("river_train")
    sys.modules.pop("river_client", None)
    with no_network() as out:
        assert rt.main(["--no-decode-check"]) == 0
    s = out.getvalue()
    assert "DRY RUN" in s and "291 steps" in s and "create_model" in s and "$" in s
    assert "river_client" not in sys.modules


def test_train_run_guards_and_secret():
    need_files(MIXED, how="run scripts/trackA/build_training_file.py")
    rt = _load("river_train")
    with no_network() as out:
        assert "--max-usd" in _exit_msg(rt.main, ["--run", "--no-decode-check"])
    with no_network(SECRET) as out:
        msg = _exit_msg(rt.main, ["--run", "--max-usd", "0.5", "--no-decode-check"])
    assert "exceeds --max-usd" in msg and "river_client" not in sys.modules       # refused before any import
    assert SECRET not in out.getvalue() + msg
    with no_network() as out:                                                    # no key in the environment
        msg = _exit_msg(rt.main, ["--run", "--max-usd", "1000", "--no-decode-check"])
    assert "RIVER_API_KEY is not set" in msg
    if importlib.util.find_spec("river_client") is None:                         # never reach the SDK with a real one
        with no_network(SECRET) as out:
            msg = _exit_msg(rt.main, ["--run", "--max-usd", "1000", "--no-decode-check"])
        assert "river-client is not installed" in msg and SECRET not in out.getvalue() + msg


def test_sample_dry_run_and_guards():
    need_files(MIXED, how="run scripts/trackA/build_training_file.py")
    rs = _load("river_sample")
    name = "_test_dry"
    try:
        with no_network() as out:
            assert rs.main(["--name", name, "--steer-per-side", "3"]) == 0
        s = out.getvalue()
        assert "DRY RUN" in s and "continue 115" in s and "submit_sampling_batch" in s
        lines = (REPO_ROOT / "data/processed/river/samples" / name / "prompts.jsonl").read_text().splitlines()
        assert len(lines) == 115 + 3 * 2 * 3
        with no_network():
            assert "--checkpoint" in _exit_msg(rs.main, ["--name", name, "--run", "--max-usd", "1"])
            assert "exclusive" in _exit_msg(rs.main, ["--name", name, "--run", "--fake", "gt"])
            assert "--max-usd" in _exit_msg(rs.main, ["--name", name, "--run", "--checkpoint", "river://x"])
        assert "river_client" not in sys.modules
    finally:
        shutil.rmtree(REPO_ROOT / "data/processed/river/samples" / name, ignore_errors=True)


class _FakeRiver:
    """Offline stand-in for river_client 0.24.0 sampling: async as_completed, idempotency keys."""

    def __init__(self, interrupt_on_call=None):
        self.keys, self.calls, self.interrupt_on_call = [], 0, interrupt_on_call
        river = self

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def submit_sampling_batch(self, prompts, *, num_samples, idempotency_key, timeout, **kw):
                river.calls += 1
                river.keys.append(idempotency_key)
                if river.calls == river.interrupt_on_call:
                    raise KeyboardInterrupt
                return _FakePending(len(prompts), num_samples)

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


class _FakePending:
    def __init__(self, n, k):
        self.n, self.k = n, k
        self.request_ids = tuple(f"req{i}" for i in range(n * k))

    async def as_completed(self):
        from types import SimpleNamespace
        for i in range(self.n * self.k):
            s = SimpleNamespace(text="x", tokens=[1, 2], stop_reason="stop")
            yield SimpleNamespace(prompt_index=i // self.k, sample_index=i % self.k, sample=s, error=None)


def test_sample_resume_after_interrupt():
    """Small calls, saved after each; a re-run resumes and re-uses the interrupted call's key."""
    need_files(MIXED, how="run scripts/trackA/build_training_file.py")
    import json as _json
    rs = _load("river_sample")
    name = "_test_resume"
    base = ["--name", name, "--n-continue", "5", "--steer-per-side", "1", "--k-steer", "1", "--chunk-samples", "2"]
    args = base + ["--checkpoint", "river://ckpt", "--run", "--max-usd", "1"]
    root = REPO_ROOT / "data/processed/river/samples" / name
    try:
        first = _FakeRiver(interrupt_on_call=3)
        rs.import_river = lambda: first
        try:
            with no_network(SECRET, allow_socketpair=True):
                rs.main(args)
            raise AssertionError("expected the fake interrupt")
        except KeyboardInterrupt:
            pass
        saved = (root / "samples.jsonl").read_text().splitlines()
        assert len(saved) == 4, len(saved)                       # calls 1-2 (2 prompts each) were saved
        second = _FakeRiver()
        rs.import_river = lambda: second
        with no_network(SECRET, allow_socketpair=True) as out:
            assert rs.main(args) == 0
        assert "resume    4 prompts already done" in out.getvalue(), out.getvalue()
        assert second.keys[0] == first.keys[2]                   # same prompts -> same key -> no double charge
        final = [_json.loads(l) for l in (root / "samples.jsonl").read_text().splitlines()]
        assert len(final) == 5 + 6 and len({s["id"] for s in final}) == 11
        with no_network(SECRET, allow_socketpair=True):                                 # refuses to mix checkpoints
            msg = _exit_msg(rs.main, base + ["--checkpoint", "river://other", "--run", "--max-usd", "1"])
        assert "not river://other" in msg, msg
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_api_key_and_redaction():
    with no_network():
        try:
            api_key()
            raise AssertionError("no key should raise")
        except SecretMissing as e:
            assert "not set" in str(e)
    with no_network(SECRET):
        assert api_key() == SECRET
        rec = logging.LogRecord("x", logging.INFO, __file__, 1, "key=%s and rv_otherKEY99999", (SECRET,), None)
        RedactFilter().filter(rec)
        assert SECRET not in rec.getMessage() and "rv_otherKEY99999" not in rec.getMessage()


def test_datum_matches_sft_guide():
    EOS = 99
    prompt_ids, completion_ids = [1, 2, 3], [4, 5, EOS]                    # completion ends with EOS
    rec = {"id": "t", "input_ids": prompt_ids + completion_ids, "weights": [0.0] * 3 + [1.0] * 3}
    d = to_datum(rec)
    ids = prompt_ids + completion_ids                                     # make_datum in docs.river.ai/guides/sft/
    assert d["input_ids"] == ids
    assert d["target_tokens"] == ids[1:] + [EOS]
    assert d["weights"] == [0.0] * (len(prompt_ids) - 1) + [1.0] * (len(completion_ids) + 1)
    assert to_datum(rec, last_weight=0.0)["weights"][-1] == 0.0              # SFT-concepts table variant
    try:
        to_datum(rec, "labels")
        raise AssertionError("labels format must not be guessed")
    except NotImplementedError:
        pass


if __name__ == "__main__":
    sys.exit(run([test_train_dry_run_no_network_no_sdk, test_train_run_guards_and_secret, test_sample_dry_run_and_guards,
                  test_sample_resume_after_interrupt, test_api_key_and_redaction, test_datum_matches_sft_guide]))
