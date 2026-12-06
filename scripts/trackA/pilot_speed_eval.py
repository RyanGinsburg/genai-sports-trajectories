"""Evaluate the speed-only caption pilot from river_sample.py output (offline, no network).

    .venv/bin/python scripts/trackA/pilot_speed_eval.py --samples data/processed/river/samples/pilot-speed/samples.jsonl

Samples come from river_sample.py --prompts data/processed/river/pilot_speed_r0p5/eval_prompts.jsonl
(test match J03WMX only). Every sample is parsed and its mean player speed measured with the
same code that made the training tags (build_pilot_speed.measured_speed); only fully valid
samples (validity 1.0, all 20 frames) are measured.

  as stated      speed_asked prompts (each test clip with its own tag): Spearman(requested,
                 generated) with a 95% bootstrap CI over prompts; also vs the real clip's speed
  dose-response  speed_dose prompts (the same clips, tag set to each level): OLS slope of
                 generated on requested speed, 95% CI from a bootstrap over clips; the mean
                 generated speed per level

Pass criteria fixed in docs/history/CAPTION_PLAN.md before any run: Spearman >= 0.3 with the
CI above 0 on >= 100 valid samples, and slope >= 0.5 with the CI above 0.
Writes report.json + report.md next to the samples file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "trackA"))
from build_pilot_speed import measured_speed  # noqa: E402
from src.trackA.serialize import parse  # noqa: E402

RATE = 2.5
MIN_VALID, MIN_RHO, MIN_SLOPE = 100, 0.3, 0.5


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def cluster_boot(rows: list[dict], key: str, stat, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% CI of stat(rows) resampling whole groups (rows sharing rows[i][key])."""
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    g = list(groups.values())
    if len(g) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = [r for i in rng.integers(0, len(g), len(g)) for r in g[i]]
        v = stat(pick)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < n // 2:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def measure(samples: list[dict]) -> list[dict]:
    out = []
    for s in samples:
        n = s["n_expected_frames"]
        p = parse(s.get("text") or "", s["rounding"], s["format"], n_frames=n)
        ok = s.get("error") is None and p.report["validity_rate"] >= 1.0 and len(p.xy) >= n
        out.append({"id": s["id"], "pair": s["pair"], "clip_id": s["clip_id"],
                    "requested": float(s["requested_speed"]), "real": float(s["real_speed"]),
                    "validity": float(p.report["validity_rate"]), "ok": bool(ok),
                    "generated": measured_speed(p.xy[:n], p.ball[:n], RATE) if ok else float("nan")})
    return out


def evaluate(rows: list[dict]) -> dict:
    rep = {"n_samples": len(rows), "n_valid": sum(r["ok"] for r in rows),
           "validity_mean": float(np.mean([r["validity"] for r in rows])) if rows else float("nan")}
    asked = [r for r in rows if r["pair"] == "speed_asked" and r["ok"]]
    rho = lambda rs: spearman([r["requested"] for r in rs], [r["generated"] for r in rs])  # noqa: E731
    rep["asked"] = {"n_valid": len(asked), "spearman": rho(asked), "ci95": cluster_boot(asked, "id", rho),
                    "spearman_vs_real_clip": spearman([r["real"] for r in asked], [r["generated"] for r in asked]),
                    "mean_abs_error": float(np.mean([abs(r["generated"] - r["requested"]) for r in asked]))
                    if asked else float("nan")}
    dose = [r for r in rows if r["pair"] == "speed_dose" and r["ok"]]
    sl = lambda rs: slope([r["requested"] for r in rs], [r["generated"] for r in rs])  # noqa: E731
    levels = sorted({r["requested"] for r in rows if r["pair"] == "speed_dose"})
    rep["dose"] = {"n_valid": len(dose), "slope": sl(dose), "ci95": cluster_boot(dose, "clip_id", sl),
                   "by_level": {f"{v:.1f}": {"n": sum(r["requested"] == v for r in dose),
                                             "mean_generated": float(np.mean([r["generated"] for r in dose
                                                                              if r["requested"] == v]))
                                             if any(r["requested"] == v for r in dose) else float("nan")}
                                for v in levels}}
    a, d = rep["asked"], rep["dose"]
    n_valid_steer = a["n_valid"] + d["n_valid"]
    rep["pass"] = {
        "spearman": bool(a["spearman"] >= MIN_RHO and a["ci95"][0] > 0 and n_valid_steer >= MIN_VALID),
        "slope": bool(d["slope"] >= MIN_SLOPE and d["ci95"][0] > 0),
        "n_valid_speed_samples": n_valid_steer}
    return rep


def report_md(rep: dict, name: str) -> str:
    a, d = rep["asked"], rep["dose"]
    L = [f"# Speed pilot evaluation: {name}", "",
         f"samples {rep['n_samples']}, fully valid {rep['n_valid']}, mean validity {rep['validity_mean']:.3f}", "",
         f"**As stated** ({a['n_valid']} valid): Spearman(requested, generated) {a['spearman']:+.2f} "
         f"[{a['ci95'][0]:+.2f}, {a['ci95'][1]:+.2f}]; vs the real clip's speed {a['spearman_vs_real_clip']:+.2f}; "
         f"mean |generated - requested| {a['mean_abs_error']:.2f} m/s", "",
         f"**Dose-response** ({d['n_valid']} valid): slope {d['slope']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]",
         "", "| requested m/s | n | mean generated m/s |", "|---|---|---|"]
    for v, x in d["by_level"].items():
        L.append(f"| {v} | {x['n']} | {x['mean_generated']:.2f} |")
    p = rep["pass"]
    L += ["", f"Pass (fixed before the run): Spearman >= {MIN_RHO} with CI > 0 on >= {MIN_VALID} valid samples: "
              f"**{'yes' if p['spearman'] else 'no'}** ({p['n_valid_speed_samples']} valid); "
              f"slope >= {MIN_SLOPE} with CI > 0: **{'yes' if p['slope'] else 'no'}**"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    a = ap.parse_args(argv)
    path = Path(a.samples)
    path = path if path.is_absolute() else REPO_ROOT / path
    with path.open(encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    samples = [s for s in samples if s.get("pair") in ("speed_asked", "speed_dose")]
    if not samples:
        raise SystemExit(f"{path}: no speed pilot samples")
    rows = measure(samples)
    rep = evaluate(rows)
    (path.parent / "pilot_report.json").write_text(json.dumps({**rep, "rows": rows}, indent=1), encoding="utf-8")
    md = report_md(rep, path.parent.name)
    (path.parent / "pilot_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
