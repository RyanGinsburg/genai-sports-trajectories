"""Score the multi-tag retrain from river_sample.py output (offline, no network).

    .venv/bin/python scripts/trackA/multitag_eval.py --samples data/processed/river/samples/multitag-final/samples.jsonl

Samples come from river_sample.py --prompts data/processed/river/multitag_r0p5/eval_prompts.jsonl
(test match J03WMX only; built by scripts/trackA/build_multitag.py). Every sample is parsed and
measured with the code that made the training tags (build_multitag.measure: speed = mean player
speed, crossings = ball halfway-line crossings); only fully valid samples (validity 1.0, all 50
frames) are measured.

Per tag (speed, crossings), scored separately:
  as stated      'asked' prompts (each clip with its own two tags): Spearman(requested, generated),
                 tie-aware (average ranks), 95% CI from a bootstrap that resamples whole clips
  dose-response  that tag's dose set (speed_dose / cross_dose: the tag set to each level, the other
                 tag at the clip's own value): OLS slope of generated on requested, 95% CI from a
                 bootstrap that resamples whole clips; mean generated value per level

Pass criteria, fixed in docs/history/CAPTION_PLAN.md ("Multi-tag retrain") before any run, per tag:
Spearman >= 0.3 with CI above 0 on >= 100 valid samples (asked + that tag's dose set), and
slope >= 0.5 with CI above 0. The retrain passes if both tags pass.
Reported, not criteria: validity, mean |generated - requested| per tag, cross-talk (slope of
the other tag's generated value on the dosed tag), possession changes (positions-only proxy) per
crossings level.
Writes multitag_report.json + multitag_report.md next to the samples file.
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
from src.trackA.descriptors import describe  # noqa: E402
from src.trackA.serialize import parse  # noqa: E402

RATE = 2.5
TAGS = ("speed", "crossings")
DOSE = {"speed": "speed_dose", "crossings": "cross_dose"}
OTHER = {"speed": "crossings", "crossings": "speed"}
PAIRS = ("asked", "speed_dose", "cross_dose")
MIN_VALID, MIN_RHO, MIN_SLOPE = 100, 0.3, 0.5
N_BOOT = 5000


def ranks(a) -> np.ndarray:
    """Average ranks (ties share the mean rank), as in scipy.stats.rankdata."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def clip_boot(rows: list[dict], stat, n: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95% CI of stat(rows), resampling whole clips (all samples of a clip together)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["clip_id"], []).append(r)
    g = list(groups.values())
    if len(g) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        v = stat([r for i in rng.integers(0, len(g), len(g)) for r in g[i]])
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
        row = {"id": s["id"], "pair": s["pair"], "clip_id": s["clip_id"], "sample_index": s.get("sample_index"),
               "requested": {t: float(s["requested"][t]) for t in TAGS},
               "real": {t: float(s["real"][t]) for t in TAGS},
               "validity": float(p.report["validity_rate"]), "ok": bool(ok),
               "generated": {t: float("nan") for t in TAGS}, "poss_proxy": float("nan")}
        if ok:
            d = describe(p.xy[:n], p.ball[:n], RATE)
            row["generated"] = {"speed": float(d["speed_mean"]), "crossings": float(d["half_cross"])}
            row["poss_proxy"] = float(d["poss_changes_proxy"])
        out.append(row)
    return out


def score_tag(rows: list[dict], tag: str) -> dict:
    asked = [r for r in rows if r["pair"] == "asked" and r["ok"]]
    dose = [r for r in rows if r["pair"] == DOSE[tag] and r["ok"]]
    rho = lambda rs: spearman([r["requested"][tag] for r in rs], [r["generated"][tag] for r in rs])  # noqa: E731
    sl = lambda rs: slope([r["requested"][tag] for r in rs], [r["generated"][tag] for r in rs])  # noqa: E731
    other = OTHER[tag]
    xtalk = lambda rs: slope([r["requested"][tag] for r in rs], [r["generated"][other] for r in rs])  # noqa: E731
    levels = sorted({r["requested"][tag] for r in rows if r["pair"] == DOSE[tag]})
    by_level = {}
    for v in levels:
        at = [r for r in dose if r["requested"][tag] == v]
        by_level[f"{v:g}"] = {"n": len(at),
                              "mean_generated": float(np.mean([r["generated"][tag] for r in at])) if at else float("nan"),
                              f"mean_generated_{other}": float(np.mean([r["generated"][other] for r in at]))
                              if at else float("nan"),
                              "mean_poss_proxy": float(np.mean([r["poss_proxy"] for r in at])) if at else float("nan")}
    a = {"n_valid": len(asked), "spearman": rho(asked), "ci95": clip_boot(asked, rho),
         "mean_abs_error": float(np.mean([abs(r["generated"][tag] - r["requested"][tag]) for r in asked]))
         if asked else float("nan")}
    d = {"pair": DOSE[tag], "n_valid": len(dose), "slope": sl(dose), "ci95": clip_boot(dose, sl),
         "crosstalk_slope": xtalk(dose), "crosstalk_ci95": clip_boot(dose, xtalk), "by_level": by_level}
    n_valid = a["n_valid"] + d["n_valid"]
    passed = {"spearman": bool(np.isfinite(a["spearman"]) and a["spearman"] >= MIN_RHO and a["ci95"][0] > 0
                               and n_valid >= MIN_VALID),
              "slope": bool(np.isfinite(d["slope"]) and d["slope"] >= MIN_SLOPE and d["ci95"][0] > 0),
              "n_valid_samples": n_valid}
    passed["tag"] = passed["spearman"] and passed["slope"]
    return {"asked": a, "dose": d, "pass": passed}


def evaluate(rows: list[dict]) -> dict:
    rep = {"n_samples": len(rows), "n_valid": sum(r["ok"] for r in rows),
           "validity_mean": float(np.mean([r["validity"] for r in rows])) if rows else float("nan"),
           "by_pair": {p: {"n": sum(r["pair"] == p for r in rows), "valid": sum(r["pair"] == p and r["ok"] for r in rows)}
                       for p in PAIRS},
           "tags": {t: score_tag(rows, t) for t in TAGS}}
    rep["pass"] = all(rep["tags"][t]["pass"]["tag"] for t in TAGS)
    return rep


def _f(x, fmt="+.2f"):
    return "nan" if x is None or not np.isfinite(x) else format(x, fmt)


def report_md(rep: dict, name: str) -> str:
    L = [f"# Multi-tag evaluation: {name}", "",
         f"samples {rep['n_samples']}, fully valid {rep['n_valid']}, mean validity {rep['validity_mean']:.3f}; "
         + ", ".join(f"{p} {v['valid']}/{v['n']}" for p, v in rep["by_pair"].items()), ""]
    for t in TAGS:
        s = rep["tags"][t]
        a, d, p = s["asked"], s["dose"], s["pass"]
        unit = " m/s" if t == "speed" else ""
        L += [f"## {t}", "",
              f"**As stated** ({a['n_valid']} valid): Spearman(requested, generated) {_f(a['spearman'])} "
              f"[{_f(a['ci95'][0])}, {_f(a['ci95'][1])}]; mean |generated - requested| {_f(a['mean_abs_error'], '.2f')}{unit}",
              "",
              f"**Dose-response** ({d['pair']}, {d['n_valid']} valid): slope {_f(d['slope'])} "
              f"[{_f(d['ci95'][0])}, {_f(d['ci95'][1])}]; cross-talk (generated {OTHER[t]} per unit requested {t}) "
              f"{_f(d['crosstalk_slope'])} [{_f(d['crosstalk_ci95'][0])}, {_f(d['crosstalk_ci95'][1])}]", "",
              f"| requested {t} | n | mean generated {t} | mean generated {OTHER[t]} | possession changes (proxy) |",
              "|---|---|---|---|---|"]
        for v, x in d["by_level"].items():
            L.append(f"| {v} | {x['n']} | {_f(x['mean_generated'], '.2f')} | {_f(x['mean_generated_' + OTHER[t]], '.2f')} "
                     f"| {_f(x['mean_poss_proxy'], '.2f')} |")
        L += ["", f"Pass (fixed before the run): Spearman >= {MIN_RHO} with CI > 0 on >= {MIN_VALID} valid samples: "
                  f"**{'yes' if p['spearman'] else 'no'}** ({p['n_valid_samples']} valid); slope >= {MIN_SLOPE} with "
                  f"CI > 0: **{'yes' if p['slope'] else 'no'}**. {t}: **{'pass' if p['tag'] else 'fail'}**", ""]
    L.append(f"**Retrain (both tags pass): {'pass' if rep['pass'] else 'fail'}**")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    a = ap.parse_args(argv)
    path = Path(a.samples)
    path = path if path.is_absolute() else REPO_ROOT / path
    with path.open(encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    samples = [s for s in samples if s.get("pair") in PAIRS]
    if not samples:
        raise SystemExit(f"{path}: no multi-tag samples")
    rows = measure(samples)
    rep = evaluate(rows)
    (path.parent / "multitag_report.json").write_text(json.dumps({**rep, "rows": rows}, indent=1), encoding="utf-8")
    md = report_md(rep, path.parent.name)
    (path.parent / "multitag_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
