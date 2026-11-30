"""Base-model tokenizer (Qwen/Qwen3.5-9B) via the `tokenizers` library only (no weights, no torch).

The River docs load the tokenizer as AutoTokenizer.from_pretrained(BASE) with BASE the River
model id, so the Hugging Face repo is the same id. Files are downloaded once, pinned to a
revision, into data/cache/tokenizers/<name>/ (git-ignored). Download only; nothing is sent.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"     # HF commit checked 2026-11-29
FILES = ("tokenizer.json", "tokenizer_config.json")
CACHE = REPO_ROOT / "data" / "cache" / "tokenizers"


def cache_dir(model: str = BASE_MODEL) -> Path:
    return CACHE / model.replace("/", "__") / REVISION[:12]


def ensure_files(model: str = BASE_MODEL, revision: str = REVISION) -> Path:
    d = cache_dir(model)
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = d / f
        if not p.exists():
            url = f"https://huggingface.co/{model}/resolve/{revision}/{f}"
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            p.write_bytes(data)
    return d


@lru_cache(maxsize=2)
def get_tokenizer(model: str = BASE_MODEL):
    from tokenizers import Tokenizer
    d = ensure_files(model)
    return Tokenizer.from_file(str(d / "tokenizer.json"))


@lru_cache(maxsize=2)
def tokenizer_config(model: str = BASE_MODEL) -> dict:
    return json.loads((ensure_files(model) / "tokenizer_config.json").read_text(encoding="utf-8"))


def eos_token(model: str = BASE_MODEL) -> str:
    """End-of-sequence string from tokenizer_config.json (a dict {'content': ...} or a str)."""
    e = tokenizer_config(model).get("eos_token")
    return e["content"] if isinstance(e, dict) else str(e)


def eos_id(model: str = BASE_MODEL) -> int:
    i = get_tokenizer(model).token_to_id(eos_token(model))
    if i is None:
        raise ValueError(f"eos token {eos_token(model)!r} not in vocab")
    return int(i)


def encode(text: str, model: str = BASE_MODEL) -> list[int]:
    """Token ids without special tokens added (raw text, as River's render(x) in the SFT guide)."""
    return get_tokenizer(model).encode(text, add_special_tokens=False).ids


def count(text: str, model: str = BASE_MODEL) -> int:
    return len(encode(text, model))


def decode(ids: list[int], model: str = BASE_MODEL) -> str:
    return get_tokenizer(model).decode(ids, skip_special_tokens=False)


def file_hashes(model: str = BASE_MODEL) -> dict[str, str]:
    d = ensure_files(model)
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in FILES}
