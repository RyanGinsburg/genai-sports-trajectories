"""Training-file builder (scripts/trackA/build_training_file.py): masks, tokens, allowlist, modes.

    .venv/bin/python tests/test_trackA_training_file.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from common_fixtures import REPO_ROOT, run
from src.trackA import tokenizer as tok
from src.trackA.allowlist import NotAllowedError
from src.trackA.captions import load_thresholds
from src.trackA.serialize import KEYFRAME_EVERY, parse

spec = importlib.util.spec_from_file_location("btf", REPO_ROOT / "scripts" / "trackA" / "build_training_file.py")
btf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(btf)
_VAL = {}


def val_records(mode, fmt):
    key = (mode, fmt)
    if key not in _VAL:
        _VAL[key] = btf.build_records("val", mode, fmt, 0.5, 8.0, 0.5, 0, load_thresholds())
    return _VAL[key]


def test_mask_and_ids():
    ex = btf.tokenize_example("Task: x\nClip:\n", "1,2 3,4\nd 0,0 1,-1")
    ids, w = ex["input_ids"], ex["weights"]
    assert len(ids) == len(w) == ex["n_total"] == ex["n_prompt"] + ex["n_completion"]
    assert w[: ex["n_prompt"]] == [0.0] * ex["n_prompt"] and w[ex["n_prompt"]:] == [1.0] * ex["n_completion"]
    assert ids[-1] == tok.eos_id() and ex["boundary_ok"]
    assert tok.decode(ids) == "Task: x\nClip:\n1,2 3,4\nd 0,0 1,-1" + tok.eos_token()


def test_val_counts_modes_and_parse():
    for fmt in ("delta", "nolabel"):
        cap = val_records("caption", fmt)
        assert len(cap) == 88 and all(r["mode"] == "caption" and r["caption"] for r in cap)
        con = val_records("continue", fmt)
        assert len(con) == 88 and all(r["caption"] is None for r in con)
        for r in cap[:5] + con[:5]:
            p = parse(r["completion"], 0.5, fmt)
            assert p.report["validity_rate"] == 1.0 and r["boundary_ok"], r["id"]
            assert len(r["completion"].splitlines()) == (50 if r["mode"] == "caption" else 30)
            assert r["prompt"].endswith("\n") and "slots H1=#" in r["prompt"] and r["dataset"] == "idsse"
        if fmt == "delta":                                    # a continuation starts with a keyframe
            c0 = con[0]["completion"].splitlines()
            assert not c0[0].startswith("d ") and c0[1].startswith("d ") and not c0[KEYFRAME_EVERY].startswith("d ")
        p_lines = con[0]["prompt"].splitlines()
        i0 = next(i for i, x in enumerate(p_lines) if x.startswith("Observed"))
        i1 = next(i for i, x in enumerate(p_lines) if x.startswith("Continuation"))
        assert i1 - i0 - 1 == 20, (fmt, i0, i1)                                   # 8 s observed
    mixed = val_records("mixed", "delta")
    n_cap = sum(r["mode"] == "caption" for r in mixed)
    assert len(mixed) == 88 and 0 < n_cap < 88
    assert [r["id"] for r in mixed] == [r["id"] for r in val_records("mixed", "delta")]   # deterministic


def test_writer_rejects_non_idsse():
    good = dict(val_records("caption", "delta")[0])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.jsonl"
        sha = btf.write_jsonl([good], p)
        assert len(sha) == 64 and json.loads(p.read_text())["game_id"].startswith("idsse_")
        for forged in ({**good, "game_id": "metrica_sample_game_1", "dataset": "metrica"},
                       {**good, "dataset": "wcsf_groningen"}, {**good, "game_id": "datastadium_1"}):
            try:
                btf.write_jsonl([good, forged], Path(td) / "y.jsonl")
            except NotAllowedError:
                continue
            raise AssertionError(f"forged record written: {forged['game_id']} / {forged['dataset']}")
        assert not (Path(td) / "y.jsonl").exists()           # rejected before anything is written


if __name__ == "__main__":
    sys.exit(run([test_mask_and_ids, test_val_counts_modes_and_parse, test_writer_rejects_non_idsse]))
