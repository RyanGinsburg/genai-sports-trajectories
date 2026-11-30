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

from common_fixtures import REPO_ROOT, run
from src.trackA.river_io import RedactFilter, SecretMissing, api_key, to_datum

SECRET = "rv_testSECRET0123456789"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "trackA" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def no_network(env_key=None):
    """Block sockets, set/unset RIVER_API_KEY, capture stdout/stderr."""
    real = socket.socket

    def boom(*a, **k):
        raise AssertionError("network access attempted")
    old = os.environ.pop("RIVER_API_KEY", None)
    if env_key:
        os.environ["RIVER_API_KEY"] = env_key
    buf = io.StringIO()
    socket.socket = boom
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        socket.socket = real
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
    rt = _load("river_train")
    sys.modules.pop("river_client", None)
    with no_network() as out:
        assert rt.main(["--no-decode-check"]) == 0
    s = out.getvalue()
    assert "DRY RUN" in s and "291 steps" in s and "create_model" in s and "$" in s
    assert "river_client" not in sys.modules


def test_train_run_guards_and_secret():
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
                  test_api_key_and_redaction, test_datum_matches_sft_guide]))
