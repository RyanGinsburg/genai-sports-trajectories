"""Shared pieces of the River scripts (scripts/trackA/river_train.py, river_sample.py).

Nothing here talks to the network. The River SDK (`river_client`) is imported only by
`import_river()`, which the scripts call only under --run.

API facts used (docs.river.ai, read 2026-11-29; see docs/history/TRACK_A_LOG.md "River API"):
  client  = river.Client(api_key=os.environ["RIVER_API_KEY"])     (quickstart, SFT guide)
  session = client.session(project=...)  context manager          (SFT guide; **tags)
  model   = session.create_model(base_model=..., lora=river.LoraConfig(rank=...), checkpoint=None)
  fb      = model.forward_backward(batch, loss_fn="cross_entropy"); fb.metrics["loss"]
  model.optim_step(lr=..., grad_clip_norm=...);  model.forward(batch, loss_fn=...)  (no gradients)
  ckpt    = model.save_weights(name, mode="training" | "inference"); ckpt.path  (river://...)
  pending = session.submit_sampling_batch(prompts=[...], base_model=, checkpoint=, num_samples=,
            max_tokens=, temperature=, stop=, seed=)  (<= 128 samples per call);
            pending.as_completed() -> SamplingCompletion(prompt_index, sample_index, sample, error)
            (an ASYNC generator in river-client 0.24.0: drain it with `drain_completions`)
  Sample: .text, .tokens, .stop_reason
"""

from __future__ import annotations

import logging
import os
import re

ENV_KEY = "RIVER_API_KEY"
MAX_SAMPLES_PER_BATCH = 128              # Session.submit_sampling_batch: "up to 128 independent samples"
DATUM_FORMATS = ("sft_guide", "labels")


class SecretMissing(SystemExit):
    pass


def api_key() -> str:
    """The River key from the environment only. Never printed, logged or written."""
    k = os.environ.get(ENV_KEY, "")
    if not k.strip():
        raise SecretMissing(f"{ENV_KEY} is not set in the environment (export it in your shell; never in a file)")
    return k


class RedactFilter(logging.Filter):
    """Replaces the River key (if set) and anything shaped like an rv_ key in every log record."""

    _pat = re.compile(r"rv_[A-Za-z0-9_\-]{6,}")

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        k = os.environ.get(ENV_KEY, "")
        if k:
            msg = msg.replace(k, "[REDACTED]")
        msg = self._pat.sub("rv_[REDACTED]", msg)
        record.msg, record.args = msg, None
        return True


def make_logger(name: str, log_file=None) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for h in handlers:
        h.addFilter(RedactFilter())
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    return log


def import_river():
    """Import the SDK (only under --run)."""
    try:
        import river_client as river  # noqa: PLC0415
    except ImportError as e:
        raise SystemExit("river-client is not installed: .venv/bin/pip install river-client "
                         "(docs.river.ai/quickstart)") from e
    return river


def drain_completions(pending) -> list:
    """All completions of a PendingSamplingBatch, in completion order.

    river-client 0.24.0 makes `as_completed()` an async generator that must run inside an
    event loop (its collector calls asyncio.get_running_loop()); older docs show a plain
    iterator. Both are accepted. Must not be called from inside a running event loop.
    """
    import asyncio  # noqa: PLC0415

    it = pending.as_completed()
    if not hasattr(it, "__aiter__"):
        return list(it)

    async def _collect():
        return [c async for c in it]

    return asyncio.run(_collect())


def to_datum(rec: dict, fmt: str = "sft_guide", last_weight: float = 1.0) -> dict:
    """Turn a training-file record into a River training datum.

    Stored: input_ids = prompt + completion + [EOS]; weights[i] = 1.0 when token i belongs to
    the completion (incl. EOS). The SFT guide (docs.river.ai/guides/sft/, make_datum):
        ids = prompt_ids + completion_ids            (completion_ids end with EOS)
        target_tokens = ids[1:] + [EOS]
        weights = [0.0] * (len(prompt_ids) - 1) + [1.0] * (len(completion_ids) + 1)
    i.e. position i predicts ids[i+1], weight = weight of that target token. The guide gives
    the LAST position (target = an appended EOS) weight 1.0; the SFT-concepts table gives the
    last position weight 0 and no target. last_weight selects (default 1.0 = the guide's code).
    The Python reference's {"input_ids", "labels"} form is not documented further (no word
    on shifting or ignored positions), so it is not implemented.
    """
    if fmt == "labels":
        raise NotImplementedError("datum format 'labels' (Python reference) is undocumented beyond its key "
                                  "names; not implemented. Use sft_guide or confirm the labels format.")
    if fmt != "sft_guide":
        raise ValueError(f"datum format must be one of {DATUM_FORMATS}")
    ids = list(rec["input_ids"])
    w = list(rec["weights"])
    eos = ids[-1]
    if len(ids) != len(w):
        raise ValueError(f"{rec.get('id')}: {len(ids)} ids vs {len(w)} weights")
    return {"input_ids": ids, "target_tokens": ids[1:] + [eos], "weights": w[1:] + [float(last_weight)]}


class Budget:
    """Client-side spend cap (River has no documented spend-cap API)."""

    def __init__(self, max_usd: float):
        self.max_usd = float(max_usd)
        self.spent = 0.0

    def can_spend(self, usd: float) -> bool:
        return self.spent + usd <= self.max_usd + 1e-12

    def add(self, usd: float) -> None:
        self.spent += usd
