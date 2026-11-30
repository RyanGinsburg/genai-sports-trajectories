"""Track B, Gate B1: window datasets, counts, clip rates, oracle floors and baselines at 5 Hz.

    .venv/bin/python scripts/trackB_b1.py [--rebuild]

Builds (or loads) the window caches for all 11 matches in runs/cache/windows/ (gitignored),
writes small aggregate tables to results/track_b/b1_*.csv, per-window baseline errors to
runs/b1/, and a log to runs/logs/b1.log. Nothing is uploaded; nothing is written to data/.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import baselines as cb  # noqa: E402
from src.common import metrics  # noqa: E402
from src.common.load import REPO_ROOT, list_game_ids  # noqa: E402
from src.trackB import baselines as tb  # noqa: E402
from src.trackB import masking, tokenize  # noqa: E402
from src.trackB.data import MAX_SPEED_MS, track_b_windows  # noqa: E402
from src.trackB.folds import PROVIDER_LABEL, lomo_folds, provider  # noqa: E402

RATE = 5.0
T_IN, H = 10, 25
HORIZONS = {1: 5, 2: 10, 3: 15, 5: 25}            # seconds -> frames
RESULTS = REPO_ROOT / "results" / "track_b"
RUNS = REPO_ROOT / "runs"
WCSF = "wcsf_groningen_match1"
KNOWN = {("all11", "train"): 17550, ("all11", "val"): 339, ("all11", "test"): 815,
         ("idsse_only", "train"): 10249, ("idsse_only", "val"): 339, ("idsse_only", "test"): 413}

log = logging.getLogger("trackB_b1")


def ade_fde_rows(pred, true, **keys):
    out = []
    res = metrics.ade_fde_at(pred, true, list(HORIZONS.values()))
    for s, f in HORIZONS.items():
        a, d = res[f]
        out.append({**keys, "horizon_s": s, "ade": a, "fde": d})
    return out


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Unweighted means over folds: overall (11), IDSSE (7, headline), Metrica (3), WCSF (1)."""
    rows = []
    groups = [("all (11 folds)", df)] + [(f"{PROVIDER_LABEL[p]} ({df[df.provider == p].fold.nunique()} folds)",
                                          df[df.provider == p]) for p in PROVIDER_LABEL]
    for name, g in groups:
        agg = g.groupby(by + ["horizon_s"], sort=False)[["ade", "fde"]].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.reset_index()
        agg.insert(0, "set", name)
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    (RUNS / "b1").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(RUNS / "logs" / "b1.log", mode="w")])
    for noisy in ("src.common.windows",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t0 = time.time()
    ids = list_game_ids()

    # 1. windows -------------------------------------------------------------------------
    W = {}
    rows = []
    for g in ids:
        tr, te = track_b_windows(g, "train", rebuild=a.rebuild), track_b_windows(g, "test", rebuild=a.rebuild)
        W[g] = {"train": tr, "test": te}
        rows.append({"game_id": g, "provider": PROVIDER_LABEL[provider(g)],
                     "train_candidates": int(tr["windows_total"]), "train_usable_common": int(tr["usable"]),
                     "train_fast": int(tr["n_fast"]), "train_windows_1s": len(tr["xy"]),
                     "test_candidates": int(te["windows_total"]), "test_usable_common": int(te["usable"]),
                     "test_fast": int(te["n_fast"]), "test_windows_7s": len(te["xy"]),
                     "test_minutes": round(len(te["xy"]) * 7 / 60, 1),
                     "order_method": str(te["order_method"]),
                     "order_guessed_share": round(float(te["order_guessed"].mean()), 3),
                     "y_sign_confirmed": bool(te["y_sign_confirmed"])})
        log.info("windows %s: train %d / %d, test %d / %d", g, rows[-1]["train_windows_1s"],
                 rows[-1]["train_candidates"], rows[-1]["test_windows_7s"], rows[-1]["test_candidates"])
    counts = pd.DataFrame(rows)
    pcols = ["train_usable_common", "train_fast", "train_windows_1s", "test_usable_common", "test_fast", "test_windows_7s"]
    prov = counts.groupby("provider", sort=False)[pcols].sum().reset_index()
    prov.loc[len(prov)] = ["total"] + [int(counts[c].sum()) for c in pcols]
    counts.to_csv(RESULTS / "b1_window_counts.csv", index=False)
    prov.to_csv(RESULTS / "b1_window_counts_provider.csv", index=False)

    # consistency with the Step 0 split counts (common/base)
    from src.common.splits import view
    checks = []
    c = counts.set_index("game_id")
    for vn in ("all11", "idsse_only"):
        v = view(vn)
        for sp, col in (("train", "train"), ("val", "test"), ("test", "test")):
            n = int(c.loc[v[sp], f"{col}_usable_common"].sum())
            checks.append({"view": vn, "split": sp, "common_filters": n, "step0": KNOWN[(vn, sp)],
                           "ok": n == KNOWN[(vn, sp)], "after_speed_filter": int(c.loc[v[sp], f"{col}_windows_1s" if col == "train" else f"{col}_windows_7s"].sum())})
    checks = pd.DataFrame(checks)
    log.info("step-0 count check:\n%s", checks.to_string(index=False))

    folds = lomo_folds()
    frows = []
    for f in folds:
        frows.append({"fold": f["fold"], "test": f["test"], "val": f["val"], "provider": PROVIDER_LABEL[f["provider"]],
                      "train_windows": int(c.loc[f["train"], "train_windows_1s"].sum()),
                      "val_windows": int(c.loc[f["val"], "test_windows_7s"]),
                      "test_windows": int(c.loc[f["test"], "test_windows_7s"])})
    fold_tab = pd.DataFrame(frows)
    fold_tab.to_csv(RESULTS / "b1_folds.csv", index=False)

    # 2. clip rates -------------------------------------------------------------------------
    crow = []
    for kind in ("test", "train"):
        allxy = np.concatenate([W[g][kind]["xy"].reshape(-1, 2) for g in ids])
        for r in tokenize.GRID_RESOLUTIONS:
            _, _, clip = tokenize.Grid(r).encode(allxy)
            crow.append({"windows": kind, "tokenizer": f"G{r:g}", "what": "positions outside grid",
                         "n": len(allxy), "clipped": int(clip.sum()), "rate": clip.mean()})
        steps = np.concatenate([np.diff(W[g][kind]["xy"], axis=1).reshape(-1, 2) for g in ids])
        _, cl = tokenize.disp_quantize(steps)
        crow.append({"windows": kind, "tokenizer": "D", "what": "raw per-frame steps, either axis > 2.55 m",
                     "n": len(steps), "clipped": int(cl.any(-1).sum()), "rate": cl.any(-1).mean()})
        log.info("max |x| %.2f, max |y| %.2f, max |step| %.2f m (%s windows)", np.abs(allxy[:, 0]).max(),
                 np.abs(allxy[:, 1]).max(), np.abs(steps).max(), kind)

    # 3. oracle floors per match (test windows) + D feedback-chain clip rate ----------------
    floor_rows = []
    dclip_n = dclip = 0
    for f in folds:
        g = f["test"]
        xy = W[g]["test"]["xy"].astype(np.float64)
        fut = xy[:, T_IN:]
        keys = {"fold": f["fold"], "game_id": g, "provider": f["provider"]}
        for r in tokenize.GRID_RESOLUTIONS:
            floor_rows += ade_fde_rows(tokenize.Grid(r).roundtrip(fut), fut, tokenizer=f"G{r:g}", **keys)
        anchor = xy[:, T_IN - 1]                                    # (W, P, 2)
        _, rec, cl = tokenize.disp_encode_feedback(anchor, np.moveaxis(fut, 1, 2))   # (W, P, H, 2)
        rec = np.moveaxis(rec, 2, 1)
        dclip_n += cl[..., 0].size
        dclip += int(cl.any(-1).sum())
        floor_rows += ade_fde_rows(rec, fut, tokenizer="D", **keys)
    crow.append({"windows": "test", "tokenizer": "D", "what": "error-feedback target steps (frames 10..34), clipped",
                 "n": dclip_n, "clipped": dclip, "rate": dclip / dclip_n})
    clip_tab = pd.DataFrame(crow)
    clip_tab.to_csv(RESULTS / "b1_clip_rates.csv", index=False)
    floors = pd.DataFrame(floor_rows)
    floors.to_csv(RESULTS / "b1_floors_per_fold.csv", index=False)
    floor_sum = summarize(floors, ["tokenizer"])
    floor_sum.to_csv(RESULTS / "b1_floors_summary.csv", index=False)

    # 4. baselines per fold x condition ----------------------------------------------------
    brows, per_window = [], {}
    max_r0_diff = 0.0
    for f in folds:
        g = f["test"]
        xy = W[g]["test"]["xy"].astype(np.float64)
        hist, fut = xy[:, :T_IN], xy[:, T_IN:]
        keys = {"fold": f["fold"], "game_id": g, "provider": f["provider"]}
        for cond in masking.CONDITIONS:
            obs = masking.eval_masks(f["fold"], len(xy), cond)
            cv = tb.masked_constant_velocity(hist, obs, H, RATE)
            ss = tb.masked_stand_still(hist, obs, H)
            if cond == "r0":
                max_r0_diff = max(max_r0_diff, np.abs(cv - cb.constant_velocity(hist, H, RATE)).max(),
                                  np.abs(ss - cb.stand_still(hist, H)).max())
            for name, p in (("const_velocity", cv), ("stand_still", ss)):
                brows += ade_fde_rows(p, fut, baseline=name, condition=cond, **keys)
                per_window[f"{g}|{name}|{cond}"] = metrics.displacement(p, fut).mean(axis=(1, 2)).astype(np.float32)
    log.info("masked baselines vs src.common at r0: max abs difference %.3g m", max_r0_diff)
    base = pd.DataFrame(brows)
    base.to_csv(RESULTS / "b1_baselines_per_fold.csv", index=False)
    base_sum = summarize(base, ["baseline", "condition"])
    base_sum.to_csv(RESULTS / "b1_baselines_summary.csv", index=False)
    np.savez(RUNS / "b1" / "baseline_ade5_per_window.npz", **per_window)

    # 5. WCSF phase 0 vs auto (baselines, test windows) ------------------------------------
    wp = []
    for ph in ("auto", 0):
        d = track_b_windows(WCSF, "test", phase=ph, rebuild=a.rebuild)
        xy = d["xy"].astype(np.float64)
        q = d["quality"][:, :, :]
        for name, p in (("const_velocity", cb.constant_velocity(xy[:, :T_IN], H, RATE)),
                        ("stand_still", cb.stand_still(xy[:, :T_IN], H))):
            for row in ade_fde_rows(p, xy[:, T_IN:], baseline=name, phase=str(ph)):
                row.update(windows=len(d["xy"]), measured_share=round(float((q == 0).mean()), 4))
                wp.append(row)
    wcsf_phase = pd.DataFrame(wp)
    wcsf_phase.to_csv(RESULTS / "b1_wcsf_phase_baselines.csv", index=False)

    # 6. Step 0 consistency on J03WMX -----------------------------------------------------
    # (a) the Step 0 setup (scripts/common_smoke.py: anchors every 2 s, 6 input frames, 10 s
    #     horizon, boundary filter only, players present on every frame) with the Track B
    #     masked baselines at r0; (b) pred_7s_5hz windows, boundary filter only; (c) Track B
    #     windows (default filters) = fold 0.
    from src.common.load import load_match
    from src.common.normalize import normalize_match
    from src.common.windows import extract_preset, extract_windows
    n, _ = normalize_match(load_match("idsse_DFL-MAT-J03WMX", tracking_columns=["quality_flag"]))
    s0 = []

    def score(w, label, hz):
        full = w.valid.all(axis=1)
        hist, tgt = w.inputs.astype(np.float64), w.targets.astype(np.float64)
        mask = np.broadcast_to(full[:, None, :], tgt.shape[:-1])
        obs = np.ones(hist.shape[:-1], bool)
        for name, p in (("const_velocity", tb.masked_constant_velocity(hist, obs, w.horizon_frames, RATE)),
                        ("stand_still", tb.masked_stand_still(hist, obs, w.horizon_frames))):
            p = np.where(mask[..., None], p, 0.0)
            t = np.where(mask[..., None], tgt, 0.0)
            res = metrics.ade_fde_at(p, t, [int(h * RATE) for h in hz], mask)
            for h, (ad, fd) in zip(hz, res.values()):
                s0.append({"setup": label, "windows": len(w), "pairs": int(full.sum()), "baseline": name,
                           "horizon_s": h, "ade": ad, "fde": fd})

    score(extract_windows(n, rate_hz=RATE, input_s=1.2, horizon_s=10.0, stride_s=2.0, filters=["boundary"]),
          "a: Step 0 setup (common_smoke)", (1, 2, 5))
    score(extract_preset(n, "pred_7s_5hz", split="test", filters=["boundary"]), "b: pred_7s_5hz, boundary only",
          (1, 2, 3, 5))
    score(extract_preset(n, "pred_7s_5hz", split="test"), "c: pred_7s_5hz, default filters (fold 0)", (1, 2, 3, 5))
    step0 = pd.DataFrame(s0)
    step0.to_csv(RESULTS / "b1_step0_consistency_J03WMX.csv", index=False)

    # print ------------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"\n== window counts per match (speed filter: any player > {MAX_SPEED_MS:g} m/s between 5 Hz samples) ==\n"
          + counts.to_string(index=False))
    print("\n== per provider ==\n" + prov.to_string(index=False))
    print("\n== step-0 split counts ==\n" + checks.to_string(index=False))
    print("\n== folds ==\n" + fold_tab.to_string(index=False))
    print("\n== clip rates ==\n" + clip_tab.to_string(index=False))
    fs = floor_sum.pivot_table(index=["set", "tokenizer"], columns="horizon_s", values=["ade_mean", "fde_mean"], sort=False)
    print("\n== oracle floors (mean over folds), m ==\n" + fs.round(3).to_string())
    b0 = base_sum[base_sum.condition == "r0"].pivot_table(index=["set", "baseline"], columns="horizon_s",
                                                          values=["ade_mean", "fde_mean"], sort=False)
    print("\n== baselines r0 (mean over folds), m ==\n" + b0.round(3).to_string())
    bp = base[(base.horizon_s == 5)].pivot_table(index=["fold", "game_id"], columns=["baseline", "condition"],
                                                 values="ade", sort=False)
    print("\n== ADE@5s per fold and condition, m ==\n" + bp.round(3).to_string())
    bm = base_sum[base_sum.horizon_s == 5].pivot_table(index=["set", "baseline"], columns="condition",
                                                       values="ade_mean", sort=False)
    print("\n== ADE@5s mean over folds per condition, m ==\n" + bm.round(3).to_string())
    print("\n== WCSF phase (test windows, r0) ==\n" + wcsf_phase.round(3).to_string(index=False))
    st = step0.pivot_table(index=["setup", "windows", "pairs", "baseline"], columns="horizon_s",
                           values=["ade", "fde"], sort=False)
    print("\n== Step 0 consistency, J03WMX, 5 Hz ==\n" + st.round(2).to_string())
    log.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
