"""Window datasets for Track B (design §1), cached under runs/cache/windows/ (gitignored).

    load_windows(game_id, "train")   # 1 s stride, overlapping  (split="train" of the preset)
    load_windows(game_id, "test")    # 7 s stride, no overlap   (used for val and test)

Pipeline: load_match -> normalize_match -> extract_preset("pred_7s_5hz"). With the default
filters every window has 11 + 11 players and the ball on all 35 samples; this is asserted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.load import REPO_ROOT, load_match
from src.common.normalize import normalize_match
from src.common.windows import extract_preset

PRESET = "pred_7s_5hz"
KINDS = ("train", "test")
CACHE_DIR = REPO_ROOT / "runs" / "cache" / "windows"
CACHE_VERSION = 1


def _phase_tag(phase) -> str:
    return "auto" if phase == "auto" else f"p{int(phase)}"


def cache_path(game_id: str, kind: str, phase="auto") -> Path:
    return CACHE_DIR / f"{game_id}__{kind}__{_phase_tag(phase)}__v{CACHE_VERSION}.npz"


def build_windows(game_id: str, kind: str, phase="auto") -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    m = load_match(game_id)
    t = m.tracking
    if "quality_flag" in t and t["quality_flag"].isna().all():
        # Metrica has no quality flag (all null). src.common.resample.measured_share_by_phase
        # raises on an all-NA string column instead of returning {} (bug reported, not fixed
        # here: src/common changes go on a common/* branch). Dropping the column gives the
        # documented result: phase "auto" = 0 and quality = -1 everywhere.
        m = m.copy(tracking=t.drop(columns="quality_flag"))
    m, info = normalize_match(m)
    if not info.determined:
        raise ValueError(f"{game_id}: attack direction not determined ({info.reason})")
    w = extract_preset(m, PRESET, split=kind, phase=phase)
    W = len(w)
    if W:
        assert w.xy.shape[1:] == (35, 22, 2), w.xy.shape
        assert w.valid.all() and w.ball_valid.all(), f"{game_id}: missing samples in usable windows"
        assert w.n_home_slots == 11
    return {
        "xy": w.xy.astype(np.float32), "ball": w.ball.astype(np.float32), "quality": w.quality,
        "period": w.period.astype(np.int64), "t_start": w.t_start.astype(np.float64),
        "start_native": w.start_native, "order_guessed": w.order_guessed,
        "windows_total": np.int64(w.counts.windows), "usable": np.int64(w.counts.usable),
        "flagged": np.array([w.counts.flagged[k] for k in sorted(w.counts.flagged)], np.int64),
        "flag_names": np.array(sorted(w.counts.flagged)),
        "dead_ball_unknown": np.int64(w.counts.dead_ball_unknown),
        "dataset": np.array(m.dataset), "order_method": np.array(w.order_method),
        "y_sign_confirmed": np.array(bool(w.y_sign_confirmed)),
        "input_frames": np.int64(w.input_frames), "horizon_frames": np.int64(w.horizon_frames),
        "rate_hz": np.float64(w.rate_hz),
    }


def load_windows(game_id: str, kind: str, phase="auto", rebuild: bool = False) -> dict:
    p = cache_path(game_id, kind, phase)
    if p.exists() and not rebuild:
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    d = build_windows(game_id, kind, phase)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(p)
    return d
