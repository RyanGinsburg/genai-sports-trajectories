"""End-to-end smoke run of src/common on one IDSSE match (reads only; writes nothing).

    .venv/bin/python scripts/common_smoke.py [--game idsse_DFL-MAT-J03WMX] [--all-splits]

Steps: load -> resample to 2.5 Hz -> normalize -> windows (gen_20s_2p5hz, pred_7s_5hz)
-> split membership and clip counts -> constant-velocity and stand-still ADE/FDE at
1, 2, 5, 10 s.

Baselines run at 5 Hz, not 2.5 Hz: at 2.5 Hz, 1 s and 5 s (and the 1 s velocity window)
are not whole frames (decision 2026-11-29). Setup mirrors the audit (E6): anchors t0
every 2 s from t0 = 1 s, input = t0 - 1 s .. t0 (6 frames), horizon 10 s (50 frames),
only the boundary filter, agents present on every sampled frame of the window.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import baselines, metrics  # noqa: E402
from src.common.load import load_match  # noqa: E402
from src.common.normalize import normalize_match  # noqa: E402
from src.common.resample import resample_match  # noqa: E402
from src.common.splits import clip_count_table, split_of  # noqa: E402
from src.common.windows import PRESETS, extract_preset, extract_windows  # noqa: E402

HORIZONS_S = (1, 2, 5, 10)


def baseline_table(w, rate_hz: float) -> dict[str, dict[int, tuple[float, float]]]:
    full = w.valid.all(axis=1)                                  # (W, S): present on every frame
    hist, tgt = w.inputs, w.targets
    mask = np.broadcast_to(full[:, None, :], tgt.shape[:-1])
    hf = [int(h * rate_hz) for h in HORIZONS_S]
    out = {}
    for name, pred in (("const_velocity", baselines.constant_velocity(hist, w.horizon_frames, rate_hz)),
                       ("stand_still", baselines.stand_still(hist, w.horizon_frames))):
        p = np.where(mask[..., None], pred, 0.0)
        t = np.where(mask[..., None], tgt, 0.0)
        out[name] = {h: v for h, v in zip(HORIZONS_S, metrics.ade_fde_at(p, t, hf, mask).values())}
    out["_pairs"] = int(full.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="idsse_DFL-MAT-J03WMX")
    ap.add_argument("--all-splits", action="store_true", help="also count clips for all 11 matches per split")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.INFO, format="  [%(name)s] %(message)s", stream=sys.stdout)
    t0 = time.time()

    m = load_match(a.game, tracking_columns=["quality_flag"])
    print(f"1. load: {m.game_id} ({m.dataset}) {m.fps:g} Hz, tracking {len(m.tracking):,} rows, "
          f"ball {len(m.ball):,}, events {0 if m.events is None else len(m.events):,}, players {len(m.players)}")

    r = resample_match(m, 2.5)
    print(f"2. resample to 2.5 Hz (stride 10): tracking {len(r.tracking):,} rows, ball {len(r.ball):,}; "
          f"quality_flag kept: {r.tracking.quality_flag.value_counts().to_dict()}")

    n, info = normalize_match(m)
    p = {pp: (n.tracking[(n.tracking.period == pp) & (n.tracking.team_id == n.home_team_id)].x.mean(),
              n.tracking[(n.tracking.period == pp) & (n.tracking.team_id == n.away_team_id)].x.mean())
         for pp in (1, 2)}
    print(f"3. normalize: determined={info.determined} ({info.reason}); rotated periods "
          f"{[k for k, s in info.home_sign.items() if s < 0]}; y_sign_confirmed={info.y_sign_confirmed}; "
          f"mean x home/away after: " + ", ".join(f"P{k} {h:.1f}/{w:.1f}" for k, (h, w) in p.items()))

    print("4. windows (filters evaluated on native frames):")
    for name in PRESETS:
        w = extract_preset(n, name)
        print(f"   {name}: {len(w)} usable of {w.counts.windows} windows, xy {w.xy.shape}, "
              f"input/horizon {w.input_frames}/{w.horizon_frames} frames, order {w.order_method} "
              f"(guessed {int(w.order_guessed.sum())}), excluded per reason {w.counts.flagged}")

    print(f"5. split: idsse_only -> {split_of(a.game, 'idsse_only')}, all11 -> {split_of(a.game, 'all11')}")
    if a.all_splits:
        logging.getLogger("src.common.windows").setLevel(logging.WARNING)
        tab, _ = clip_count_table()
        print(tab.to_string(index=False))

    rate = 5.0
    wb = extract_windows(n, rate_hz=rate, input_s=1.2, horizon_s=10.0, stride_s=2.0, filters=["boundary"])
    bt = baseline_table(wb, rate)
    print(f"6. baselines at {rate:g} Hz: {len(wb)} windows (anchors every 2 s), {bt['_pairs']:,} player pairs")
    print("   rule             " + "  ".join(f"{h:>2} s ADE/FDE" for h in HORIZONS_S))
    for rule in ("const_velocity", "stand_still"):
        print(f"   {rule:<16} " + "  ".join(f"{ade:5.2f}/{fde:5.2f}" for ade, fde in bt[rule].values()))
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
