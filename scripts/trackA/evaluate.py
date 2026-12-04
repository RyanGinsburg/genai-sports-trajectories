"""Evaluate sampled clips (River or fake) on the held-out IDSSE test match.

    .venv/bin/python scripts/trackA/evaluate.py --samples data/processed/river/samples/<name>/samples.jsonl

Reports (data/processed/river/eval/<name>/report.{json,md}; viewer JSON in .../viewer/):
  validity      parse() report per sample: validity rate, fully valid share, error kinds;
                delta: clamped values and drift (jump at keyframe resyncs vs ordinary steps)
  continuation  ADE/FDE (players, common.metrics.ade_fde_at) at 2, 4, 8, 12 s vs constant
                velocity (vel_window_s 0.8 s) and stand-still, all at 2.5 Hz on the same windows:
                (a) all samples, invalid frames filled forward from the last valid / observed frame;
                (b) only fully valid samples. Ball ADE/FDE separately.
  plausibility  generated frames: share on the pitch (lines / lines + 5 m), player speed
                p50/p95/p99, teleports (player step > 12 m/s, ball step > 40 m/s), with the same
                numbers for the real test clips as reference
  steering      for each contrasting pair, descriptors of the generated clips measured with the
                positions-only possession PROXY, against reference ranges from REAL train clips of
                each label measured with the same proxy (Gate 2 decision), plus the difference
                between sides with a two-sided permutation p-value
No network. Real clips come from src/common via src/trackA/clips.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.common import baselines, metrics  # noqa: E402
from src.trackA import tokenizer as tok  # noqa: E402
from src.trackA.allowlist import assert_record_allowed  # noqa: E402
from src.trackA.captions import labels_for, load_thresholds  # noqa: E402
from src.trackA.clips import iter_clips  # noqa: E402
from src.trackA.descriptors import describe, split_descriptors  # noqa: E402
from src.trackA.fake_models import CV_WINDOW_S  # noqa: E402
from src.trackA.serialize import PITCH, parse  # noqa: E402
from src.trackA.viewer_json import to_viewer, write  # noqa: E402

RATE = 2.5
HORIZONS_S = (2, 4, 8, 12)
PLAYER_STEP_MAX = 12.0 / RATE           # m per 0.4 s step
BALL_STEP_MAX = 40.0 / RATE
PAIR_METRICS = {   # pair -> [(descriptor, expected sign of mean(A) - mean(B))]
    "turnovers": [("poss_changes_proxy", +1)],
    "end_to_end_vs_one_sided": [("half_cross", +1), ("pressure", -1)],
    "tempo": [("speed_mean", +1)],
}
EVAL_ROOT = REPO_ROOT / "data" / "processed" / "river" / "eval"


def load_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def parse_sample(s: dict):
    text = (s.get("text") or "").split(tok.eos_token())[0]
    return parse(text, s["rounding"], s["format"], n_frames=s["n_expected_frames"])


def fit_rows(a: np.ndarray, n: int) -> np.ndarray:
    """First n rows of a (T, ...) array, NaN-padded."""
    out = np.full((n,) + a.shape[1:], np.nan)
    m = min(n, len(a))
    out[:m] = a[:m]
    return out


def ffill(pred: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Fill NaN per agent forward in time, starting from `last` (the last observed position)."""
    out = pred.copy()
    prev = last.copy()
    for t in range(len(out)):
        miss = np.isnan(out[t]).any(-1)
        out[t][miss] = prev[miss]
        prev = out[t]
    return out


def plaus(xy: list[np.ndarray], ball: list[np.ndarray]) -> dict:
    hl, hw = PITCH[0] / 2, PITCH[1] / 2
    P = np.concatenate([x.reshape(-1, 2) for x in xy]) if xy else np.zeros((0, 2))
    P = P[~np.isnan(P).any(1)]
    steps = np.concatenate([np.linalg.norm(np.diff(x, axis=0), axis=-1).ravel() for x in xy]) if xy else np.zeros(0)
    steps = steps[~np.isnan(steps)]
    bst = np.concatenate([np.linalg.norm(np.diff(b, axis=0), axis=-1) for b in ball]) if ball else np.zeros(0)
    bst = bst[~np.isnan(bst)]
    sp = steps * RATE
    f = lambda q: float(np.percentile(sp, q)) if sp.size else float("nan")  # noqa: E731
    return {"n_player_values": int(len(P)),
            "on_pitch_lines": float(((np.abs(P[:, 0]) <= hl) & (np.abs(P[:, 1]) <= hw)).mean()) if len(P) else float("nan"),
            "on_pitch_5m": float(((np.abs(P[:, 0]) <= hl + 5) & (np.abs(P[:, 1]) <= hw + 5)).mean()) if len(P) else float("nan"),
            "speed_p50": f(50), "speed_p95": f(95), "speed_p99": f(99),
            "player_teleport_share": float((steps > PLAYER_STEP_MAX).mean()) if steps.size else float("nan"),
            "ball_teleport_share": float((bst > BALL_STEP_MAX).mean()) if bst.size else float("nan")}


def perm_p(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(a.mean() - b.mean())
    allv = np.r_[a, b]
    cnt = 0
    for _ in range(n):
        rng.shuffle(allv)
        cnt += abs(allv[: len(a)].mean() - allv[len(a):].mean()) >= obs - 1e-12
    return (cnt + 1) / (n + 1)


def q(x) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "mean": float(x.mean())}


def has(labels, rule) -> bool:
    return all((r[1:] not in labels) if r.startswith("-") else (r in labels) for r in rule)


def evaluate(samples: list[dict], out_dir: Path, export_viewer: bool = True) -> dict:
    clips = {c.clip_id: c for c in iter_clips("test")}
    for s in samples:
        assert_record_allowed(s)
    parsed = [parse_sample(s) for s in samples]
    rep: dict = {"n_samples": len(samples), "models": sorted({str(s.get("model")) for s in samples})}

    # ---- validity
    vr = np.array([p.report["validity_rate"] for p in parsed]) if parsed else np.zeros(0)
    kinds: dict = {}
    for p in parsed:
        for k, v in p.report["counts"].items():
            kinds[k] = kinds.get(k, 0) + v
    val = {"validity_rate_mean": float(vr.mean()) if vr.size else float("nan"),
           "fully_valid_share": float((vr == 1.0).mean()) if vr.size else float("nan"),
           "error_counts": kinds}
    dr = [p.report["drift"] for p in parsed if "drift" in p.report and p.report["drift"].get("n_resyncs")]
    if dr:
        ex = np.array([d["resync_excess_m"] for d in dr], float)
        val["delta"] = {"clips": len(dr), "resync_excess_mean_m": float(np.nanmean(ex)),
                        "resync_excess_max_m": float(np.nanmax(ex)),
                        "clips_with_resync_jump_gt_4p8m": int(sum(d["n_player_resync_jumps_gt_4p8m"] > 0 for d in dr)),
                        "clamped_values": int(sum(p.report.get("n_clamped_players", 0) + p.report.get("n_clamped_ball", 0)
                                                  for p in parsed))}
    rep["validity"] = val

    # ---- continuation
    cont = [(s, p) for s, p in zip(samples, parsed) if s["kind"] == "continue"]
    if cont:
        H = cont[0][0]["n_expected_frames"]
        hs = [int(h * RATE) for h in HORIZONS_S if h * RATE <= H]
        T, PF, PS, CV, SS, BT, BP, BC = [], [], [], [], [], [], [], []
        strict = []
        for s, p in cont:
            c = clips[s["clip_id"]]
            k = s["in_frames"]
            T.append(c.xy[k:k + H])
            BT.append(c.ball[k:k + H])
            raw = fit_rows(p.xy, H)
            braw = fit_rows(p.ball, H)
            strict.append(bool(len(p.xy) >= H and p.frame_ok[:H].all() and not np.isnan(raw).any() and not np.isnan(braw).any()))
            PF.append(ffill(raw, c.xy[k - 1]))
            BP.append(ffill(braw[:, None], c.ball[k - 1][None])[:, 0])
            hist = np.concatenate([c.xy[:k], c.ball[:k, None]], axis=1)
            cv = baselines.constant_velocity(hist, H, RATE, vel_window_s=CV_WINDOW_S)
            CV.append(cv[:, :22])
            BC.append(cv[:, 22])
            SS.append(baselines.stand_still(c.xy[:k], H))
        T, PF, CV, SS = map(np.array, (T, PF, CV, SS))
        BT, BP, BC = map(np.array, (BT, BP, BC))
        strict = np.array(strict)

        def table(pred, true, idx):
            if not idx.any():
                return None
            r = metrics.ade_fde_at(pred[idx], true[idx], hs)
            return {f"{h / RATE:g}s": {"ade": r[h][0], "fde": r[h][1]} for h in hs}
        allidx = np.ones(len(T), bool)
        # best-of-k: prompts with >= 2 samples (river_sample.py --best-of-k K)
        groups: dict = {}
        for j, (s, _) in enumerate(cont):
            groups.setdefault(s["id"], []).append(j)
        multi = {g: js for g, js in groups.items() if len(js) >= 2}
        best = None
        if multi:
            ks = sorted({len(js) for js in multi.values()})
            single, mins, cvr = {}, {}, {}
            for h in hs:
                err = metrics.displacement(PF[:, :h], T[:, :h])           # (N, h, 22)
                ade_s = err.mean(axis=(1, 2))
                fde_s = err[:, -1].mean(axis=1)
                cerr = metrics.displacement(CV[:, :h], T[:, :h])
                first = [sorted(js, key=lambda j: cont[j][0]["sample_index"])[0] for js in multi.values()]
                key = f"{h / RATE:g}s"
                single[key] = {"ade": float(ade_s[first].mean()), "fde": float(fde_s[first].mean())}
                mins[key] = {"ade": float(np.mean([ade_s[js].min() for js in multi.values()])),
                             "fde": float(np.mean([fde_s[js].min() for js in multi.values()]))}
                cvr[key] = {"ade": float(cerr[first].mean(axis=(1, 2)).mean()), "fde": float(cerr[first][:, -1].mean())}
            best = {"n_prompts": len(multi), "k": ks, "single_sample": single, "min_over_k": mins,
                    "constant_velocity": cvr,
                    "note": "single = sample_index 0 of each prompt; minADE/minFDE = per prompt minimum over its k "
                            "samples (taken separately); filled predictions; same prompts for every row"}
        rep["continuation"] = {
            "n_samples": int(len(T)), "n_fully_valid": int(strict.sum()), "horizon_frames": H,
            "observed_frames": cont[0][0]["in_frames"], "rate_hz": RATE, "cv_vel_window_s": CV_WINDOW_S,
            "all_filled": {"model": table(PF, T, allidx), "constant_velocity": table(CV, T, allidx),
                           "stand_still": table(SS, T, allidx)},
            "fully_valid_only": {"model": table(PF, T, strict), "constant_velocity": table(CV, T, strict),
                                 "stand_still": table(SS, T, strict)},
            "best_of_k": best,
            "ball_all_filled": {"model": {"ade": metrics.ade(BP[:, :, None], BT[:, :, None]),
                                          "fde": metrics.fde(BP[:, :, None], BT[:, :, None])},
                                "constant_velocity": {"ade": metrics.ade(BC[:, :, None], BT[:, :, None]),
                                                      "fde": metrics.fde(BC[:, :, None], BT[:, :, None])}},
        }

    # ---- plausibility (generated frames) vs real test clips
    gen_xy = [fit_rows(p.xy, s["n_expected_frames"]) for s, p in zip(samples, parsed)]
    gen_b = [fit_rows(p.ball, s["n_expected_frames"]) for s, p in zip(samples, parsed)]
    rep["plausibility"] = {"generated": plaus(gen_xy, gen_b),
                           "real_test_clips": plaus([c.xy for c in clips.values()], [c.ball for c in clips.values()])}

    # ---- steering
    steer = [(s, p) for s, p in zip(samples, parsed) if s["kind"] == "steer"]
    if steer:
        th = load_thresholds()
        ref = split_descriptors("train")
        ref_labels = [labels_for(r, th) for r in ref.to_dict("records")]
        st = {}
        for pair, mets in PAIR_METRICS.items():
            rows = [(s, p) for s, p in steer if s["pair"] == pair]
            if not rows:
                continue
            rules = {sd: next(s["rule"] for s, _ in rows if s["side"] == sd) for sd in "AB" if any(s["side"] == sd for s, _ in rows)}
            gen = {sd: [] for sd in "AB"}
            excluded = 0
            for s, p in rows:
                if p.report["validity_rate"] < 1.0 or len(p.xy) < s["n_expected_frames"]:
                    excluded += 1
                    continue
                gen[s["side"]].append(describe(p.xy[: s["n_expected_frames"]], p.ball[: s["n_expected_frames"]], RATE))
            pr = {"rules": rules, "n_generated": {sd: len(gen[sd]) for sd in "AB"}, "excluded_invalid": excluded,
                  "metrics": {}}
            for col, sign in mets:
                refv = {sd: ref[[has(l, rules[sd]) for l in ref_labels]][col].to_numpy() for sd in rules}
                gv = {sd: np.array([g[col] for g in gen[sd]], float) for sd in "AB"}
                diff = float(gv["A"].mean() - gv["B"].mean()) if len(gv["A"]) and len(gv["B"]) else float("nan")
                inside = {}
                for sd in "AB":
                    rq = q(refv.get(sd, []))
                    inside[sd] = (float(((gv[sd] >= rq["p25"]) & (gv[sd] <= rq["p75"])).mean())
                                  if rq["n"] and len(gv[sd]) else float("nan"))
                pr["metrics"][col] = {
                    "reference_train_real": {sd: q(refv[sd]) for sd in refv},
                    "generated": {sd: q(gv[sd]) for sd in "AB"},
                    "generated_inside_own_reference_iqr": inside,
                    "diff_A_minus_B": diff, "expected_sign": sign,
                    "direction_as_expected": bool(np.sign(diff) == sign) if not np.isnan(diff) else None,
                    "perm_p_two_sided": perm_p(gv["A"], gv["B"])}
            st[pair] = pr
        rep["steering"] = st

    # ---- viewer export
    if export_viewer:
        vdir = out_dir / "viewer"
        for s, p in zip(samples, parsed):
            c = clips[s["clip_id"]]
            k, H = s["in_frames"], s["n_expected_frames"]
            gxy, gb = fit_rows(p.xy, H), fit_rows(p.ball, H)
            xy = np.concatenate([c.xy[:k], gxy]) if k else gxy
            ball = np.concatenate([c.ball[:k], gb]) if k else gb
            cap = s.get("caption") or f"Continuation: frames 1-{k} observed, {k + 1}-{k + H} generated."
            doc = to_viewer(clip_id=f"{s['id']}#{s['sample_index']}", game_id=c.game_id, period=c.period,
                            t_start=c.t_start, rate_hz=c.rate_hz, xy=xy, ball=ball, jerseys=c.jerseys,
                            home_name=c.home_name, away_name=c.away_name, pitch=c.pitch, caption=cap, source="generated",
                            validity={k2: p.report[k2] for k2 in ("validity_rate", "n_ok", "n_expected", "counts")},
                            extra={"generated_from_frame": k, "kind": s["kind"], "pair": s.get("pair"),
                                   "side": s.get("side"), "model": s.get("model")})
            doc["clip_id"] = doc["clip_id"].replace("|", "_").replace("#", "_s")
            write(doc, vdir)
        rep["viewer_dir"] = str(vdir.relative_to(REPO_ROOT)) if vdir.is_relative_to(REPO_ROOT) else str(vdir)
    return rep


def fmt_md(rep: dict, name: str) -> str:
    L = [f"# Evaluation: {name}", "", f"samples {rep['n_samples']} from {', '.join(rep['models'])}", ""]
    v = rep["validity"]
    L.append(f"**Validity:** mean rate {v['validity_rate_mean']:.3f}, fully valid {v['fully_valid_share']:.3f}, "
             f"errors {v['error_counts'] or 'none'}")
    if "delta" in v:
        d = v["delta"]
        L.append(f"**Delta drift:** resync excess mean {d['resync_excess_mean_m']:.3f} m (max {d['resync_excess_max_m']:.3f}), "
                 f"clips with a resync jump > 4.8 m: {d['clips_with_resync_jump_gt_4p8m']}, clamped values {d['clamped_values']}")
    if "continuation" in rep:
        c = rep["continuation"]
        L += ["", f"## Continuation ({c['n_samples']} samples, {c['n_fully_valid']} fully valid; "
                  f"{c['observed_frames']} observed + {c['horizon_frames']} generated frames at {c['rate_hz']} Hz)"]
        for sub in ("all_filled", "fully_valid_only"):
            t = c[sub]
            if not t["model"]:
                continue
            hs = list(t["model"])
            L += ["", f"{sub} (players, ADE / FDE in m)", "", "| method | " + " | ".join(hs) + " |",
                  "|---|" + "---|" * len(hs)]
            for mname, row in t.items():
                L.append(f"| {mname} | " + " | ".join(f"{row[h]['ade']:.2f} / {row[h]['fde']:.2f}" for h in hs) + " |")
        if c.get("best_of_k"):
            bk = c["best_of_k"]
            hs = list(bk["single_sample"])
            L += ["", f"best-of-k (k = {bk['k']}, {bk['n_prompts']} prompts; players, ADE / FDE in m)", "",
                  "| method | " + " | ".join(hs) + " |", "|---|" + "---|" * len(hs)]
            for lab, key in (("single sample", "single_sample"), ("min over k", "min_over_k"),
                             ("constant_velocity", "constant_velocity")):
                L.append(f"| {lab} | " + " | ".join(f"{bk[key][h]['ade']:.2f} / {bk[key][h]['fde']:.2f}" for h in hs) + " |")
        b = c["ball_all_filled"]
        L.append(f"\nBall (all, filled): model ADE {b['model']['ade']:.2f} / FDE {b['model']['fde']:.2f}; "
                 f"CV {b['constant_velocity']['ade']:.2f} / {b['constant_velocity']['fde']:.2f}")
    pl = rep["plausibility"]
    L += ["", "## Plausibility", "", "| | on pitch (lines) | on pitch (+5 m) | speed p50 / p95 / p99 (m/s) | player teleports | ball teleports |",
          "|---|---|---|---|---|---|"]
    for k, x in pl.items():
        L.append(f"| {k} | {x['on_pitch_lines']:.4f} | {x['on_pitch_5m']:.4f} | {x['speed_p50']:.2f} / {x['speed_p95']:.2f} / "
                 f"{x['speed_p99']:.2f} | {x['player_teleport_share']:.5f} | {x['ball_teleport_share']:.5f} |")
    if rep.get("steering"):
        L += ["", "## Steering (possession = positions-only proxy for both reference and generated)", "",
              "| pair | metric | ref A median [IQR] | ref B median [IQR] | gen A median (n) | gen B median (n) | "
              "A−B (expected) | p | gen in own ref IQR A / B |", "|---|---|---|---|---|---|---|---|---|"]
        for pair, pr in rep["steering"].items():
            for col, m in pr["metrics"].items():
                ra, rb = m["reference_train_real"].get("A", {}), m["reference_train_real"].get("B", {})
                ga, gb = m["generated"]["A"], m["generated"]["B"]
                f = lambda r: f"{r['median']:.2f} [{r['p25']:.2f}, {r['p75']:.2f}]" if r.get("n") else "—"  # noqa: E731
                g = lambda r: f"{r['median']:.2f} ({r['n']})" if r.get("n") else "— (0)"  # noqa: E731
                ins = m["generated_inside_own_reference_iqr"]
                L.append(f"| {pair} | {col} | {f(ra)} | {f(rb)} | {g(ga)} | {g(gb)} | {m['diff_A_minus_B']:+.2f} "
                         f"({'+' if m['expected_sign'] > 0 else '−'}) | {m['perm_p_two_sided']:.4f} | "
                         f"{ins['A']:.2f} / {ins['B']:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-viewer", action="store_true")
    a = ap.parse_args(argv)
    samples = load_jsonl(a.samples)
    name = a.name or a.samples.parent.name
    out = EVAL_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    rep = evaluate(samples, out, not a.no_viewer)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    md = fmt_md(rep, name)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {(out / 'report.md').relative_to(REPO_ROOT)}" + (f"; viewer JSON in {rep['viewer_dir']}" if "viewer_dir" in rep else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
