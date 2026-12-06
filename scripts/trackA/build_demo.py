"""Build the local demo page (GenAI Sports Trajectory Prediction) from existing samples only (no network, no River calls).

    .venv/bin/python scripts/trackA/build_demo.py
    open data/processed/demo/index.html

    .venv/bin/python scripts/trackA/build_demo.py --publish   # -> docs/demo/index.html (GitHub Pages)

--publish writes the same page to docs/demo/index.html, the one tracking-derived file that is
committed (user decision 2026-12-06: IDSSE is CC BY 4.0 and credited in the page). It refuses
unless every clip in the page is IDSSE. Every other output stays under data/ (git-ignored).

Writes one self-contained HTML file, data/processed/demo/index.html (git-ignored: it embeds IDSSE
tracking data and generated clips), from viewer/demo_template.html plus:

1. Continue mode: delta model samples (data/processed/river/samples/delta-full), 8 s observed +
   12 s generated, next to the real 20 s clip. Clip rule: the first clip in test order
   (iter_clips("test"), i.e. clip_id order) whose sample 0 is fully valid. Aggregate ADE/FDE from
   data/processed/river/eval/delta-full/report.json.
2. Speed steering: multi-tag model samples (samples/multitag-final), the speed_dose prompts
   (requested speed 1.9 / 2.4 / 3.0, crossings at the clip's own value), plus the real clip.
   Clip rule: the first speed_dose clip in test order whose sample 0 is fully valid at all three
   levels. These prompts have no observed frames: the three panels share the prompt header and
   differ only in the tag; every frame is generated.
3. What doesn't work yet: the crossings tag (multitag_report.json, written by multitag_eval.py).

Optional input box: tempo words only, with the TEMPO rules of src/trackA/prompt_layer.py (the
patterns are copied into the page; tempo_request() below is the Python reference the tests compare
the page's JS against). Style phrases (back-and-forth, slow build-up, one-sided) are reported as not
supported, never mapped.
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
from src.trackA import prompt_layer as pl  # noqa: E402
from src.trackA.allowlist import assert_allowed, assert_record_allowed  # noqa: E402
from src.trackA.clips import iter_clips  # noqa: E402
from src.trackA.descriptors import describe  # noqa: E402
from src.trackA.viewer_json import clip_to_viewer, to_viewer  # noqa: E402
from evaluate import fit_rows, parse_sample  # noqa: E402
from multitag_eval import clip_boot  # noqa: E402

RIVER = REPO_ROOT / "data" / "processed" / "river"
CONT_SAMPLES = RIVER / "samples" / "delta-full" / "samples.jsonl"
CONT_REPORT = RIVER / "eval" / "delta-full" / "report.json"
MT_SAMPLES = RIVER / "samples" / "multitag-final" / "samples.jsonl"
MT_REPORT = RIVER / "samples" / "multitag-final" / "multitag_report.json"
TEMPLATE = REPO_ROOT / "viewer" / "demo_template.html"
OUT = REPO_ROOT / "data" / "processed" / "demo" / "index.html"
PUBLISH = REPO_ROOT / "docs" / "demo" / "index.html"
PLACEHOLDER = "/*__DEMO_DATA__*/null"
RATE = 2.5
LEVEL_NAMES = {v: k for k, v in pl.SPEED.items()}       # 1.9 -> low, 2.4 -> medium, 3.0 -> high


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _short(ckpt: str) -> str:
    return ckpt.rsplit("/", 1)[-1]


def fully_valid(s: dict, p) -> bool:
    return s.get("error") is None and p.report["validity_rate"] >= 1.0 and len(p.xy) >= s["n_expected_frames"]


def generated_doc(s: dict, p, clip, title: str) -> dict:
    """Viewer JSON: the clip's observed frames (if any) followed by the parsed generated frames."""
    k, H = s["in_frames"], s["n_expected_frames"]
    gxy, gb = fit_rows(p.xy, H), fit_rows(p.ball, H)
    xy = np.concatenate([clip.xy[:k], gxy]) if k else gxy
    ball = np.concatenate([clip.ball[:k], gb]) if k else gb
    return to_viewer(clip_id=f"{s['clip_id']}#{s['sample_index']}", game_id=clip.game_id, period=clip.period,
                     t_start=clip.t_start, rate_hz=clip.rate_hz, xy=xy, ball=ball, jerseys=clip.jerseys,
                     home_name=clip.home_name, away_name=clip.away_name, pitch=clip.pitch, caption=title,
                     source="generated", validity={"validity_rate": p.report["validity_rate"]},
                     extra={"generated_from_frame": k, "model": _short(s["model"])})


def real_doc(clip, title: str) -> dict:
    return clip_to_viewer(clip, caption=title, source="real")


def check_idsse(samples: list[dict]) -> None:
    for s in samples:
        assert_record_allowed(s)
        if s["dataset"] != "idsse":
            raise SystemExit(f"{s.get('id')}: not IDSSE")


# ---------------------------------------------------------------- 1. continue mode

def continue_section(clips: dict, order: dict) -> dict:
    samples = [s for s in _jsonl(CONT_SAMPLES) if s["kind"] == "continue" and s.get("sample_index", 0) == 0]
    check_idsse(samples)
    skipped = []
    for s in sorted(samples, key=lambda s: order[s["clip_id"]]):
        p = parse_sample(s)
        if fully_valid(s, p):
            break
        skipped.append(s["clip_id"])
    else:
        raise SystemExit("no fully valid continuation sample")
    c = clips[s["clip_id"]]
    rep = json.loads(CONT_REPORT.read_text(encoding="utf-8"))["continuation"]
    return {
        "rule": "first clip in test order (clip_id order of the held-out match) whose continuation sample is fully valid",
        "skipped": skipped, "clip_id": c.clip_id, "test_position": order[c.clip_id] + 1, "n_test_clips": len(order),
        "model": _short(s["model"]), "in_frames": s["in_frames"], "gen_frames": s["n_expected_frames"],
        "validity": p.report["validity_rate"],
        "panels": [real_doc(c, "Real clip (20 s)"),
                   generated_doc(s, p, c, f"Model: {s['in_frames'] / RATE:g} s real, then "
                                          f"{s['n_expected_frames'] / RATE:g} s generated")],
        "table": rep["all_filled"], "ball": rep["ball_all_filled"],
        "n_samples": rep["n_samples"], "n_fully_valid": rep["n_fully_valid"],
    }


# ---------------------------------------------------------------- 2. speed steering

def _level_summary(requested: float, rows: list[dict]) -> dict:
    """Mean generated speed at one requested level over all dose clips, 95% CI resampling whole clips
    (both samples of a clip together), as in multitag_eval.py."""
    mean = lambda rs: float(np.mean([r["v"] for r in rs])) if rs else float("nan")  # noqa: E731
    return {"requested": requested, "n": len(rows), "n_clips": len({r["clip_id"] for r in rows}),
            "mean_generated": mean(rows), "ci95": list(clip_boot(rows, mean))}

def speed_section(clips: dict, order: dict) -> dict:
    samples = [s for s in _jsonl(MT_SAMPLES) if s["pair"] == "speed_dose"]
    check_idsse(samples)
    levels = sorted({s["requested"]["speed"] for s in samples})
    by_clip: dict = {}
    per_level: dict = {v: [] for v in levels}
    for s in samples:
        p = parse_sample(s)
        ok = fully_valid(s, p)
        sp = float(describe(p.xy[: s["n_expected_frames"]], p.ball[: s["n_expected_frames"]], RATE)["speed_mean"]) \
            if ok else float("nan")
        if ok:
            per_level[s["requested"]["speed"]].append({"clip_id": s["clip_id"], "v": sp})
        by_clip.setdefault(s["clip_id"], {})[(s["requested"]["speed"], s["sample_index"])] = (s, p, ok, sp)
    skipped = []
    for cid in sorted(by_clip, key=order.get):
        got = [by_clip[cid].get((v, 0)) for v in levels]
        if all(g is not None and g[2] for g in got):
            break
        skipped.append(cid)
    else:
        raise SystemExit("no clip with valid sample 0 at every level")
    c = clips[cid]
    panels = []
    for v, (s, p, _, sp) in zip(levels, got):
        panels.append({"requested": v, "level": LEVEL_NAMES.get(v, ""), "measured": sp,
                       "doc": generated_doc(s, p, c, f"Requested speed {v:.1f} m/s")})
    s0 = got[0][0]
    real = {"measured": float(s0["real"]["speed"]), "doc": real_doc(c, "Real clip (20 s)")}
    rep = json.loads(MT_REPORT.read_text(encoding="utf-8"))["tags"]["speed"]
    return {
        "rule": "first speed-dose clip in test order (clip_id order) whose sample 0 is fully valid at all three "
                "requested speeds; sample 0 is shown at each level",
        "skipped": skipped, "clip_id": cid, "model": _short(s0["model"]),
        "clip_seconds": s0["n_expected_frames"] / RATE, "crossings_tag": s0["requested"]["crossings"],
        "panels": panels, "real": real,
        "aggregate": [_level_summary(v, per_level[v]) for v in levels],
        "n_dose_clips": len(by_clip),
        "stats": {"spearman": rep["asked"]["spearman"], "spearman_ci": rep["asked"]["ci95"],
                  "slope": rep["dose"]["slope"], "slope_ci": rep["dose"]["ci95"], "pass": rep["pass"]["tag"]},
    }


# ---------------------------------------------------------------- 3. what doesn't work yet

def crossings_section() -> dict:
    rep = json.loads(MT_REPORT.read_text(encoding="utf-8"))
    t = rep["tags"]["crossings"]
    counts: dict = {}
    for r in rep["rows"]:
        if r["ok"]:
            k = int(r["generated"]["crossings"])
            counts[k] = counts.get(k, 0) + 1
    return {"spearman": t["asked"]["spearman"], "spearman_ci": t["asked"]["ci95"],
            "slope": t["dose"]["slope"], "slope_ci": t["dose"]["ci95"], "pass": t["pass"]["tag"],
            "retrain_pass": rep["pass"],
            "by_level": [{"requested": float(k), **v} for k, v in t["dose"]["by_level"].items()],
            "generated_counts": {str(k): counts[k] for k in sorted(counts)}}


# ---------------------------------------------------------------- input box (tempo words only)

def tempo_rules() -> dict:
    return {"tempo": [{"pattern": pat, "level": lvl, "label": label} for pat, lvl, label in pl.TEMPO],
            "style": [{"pattern": pat, "label": label} for pat, _, _, label in pl.STYLE],
            "neg": pl._NEG.pattern, "speed_num": pl._SPEED_NUM.pattern, "cross_num": pl._CROSS_NUM.pattern,
            "levels": pl.SPEED}


def tempo_request(text: str) -> dict:
    """Python reference for the page's input box: prompt_layer's TEMPO rules, nothing else is mapped.

    Deliberate difference from prompt_layer.interpret(): there, the STYLE phrase "slow build-up"
    (which includes "patient", "probing", "controlled possession", ...) sets speed 1.9 as well as
    crossings 0. The demo maps tempo words only, so "patient possession play" stays at the default
    speed 2.4 and "slow build-up" is reported as not supported, because its crossings part has no
    measured effect (multi-tag retrain, docs/WRITEUP.md). "slow build-up" itself still gets speed 1.9
    here, through the tempo word "slow". The page says this when a style phrase is found.
    """
    t = " ".join(text.lower().split())
    out = {"speed": pl.SPEED["medium"], "level": "medium", "matched": None, "negated": [],
           "unsupported": [], "numbers_ignored": False}
    for pat, _, _, label in pl.STYLE:
        pos, neg = pl._hits(pat, t)
        if pos:
            out["unsupported"].append(label)
    for pat, lvl, label in pl.TEMPO:
        pos, neg = pl._hits(pat, t)
        if neg:
            out["negated"].append(label)
        if pos and out["matched"] is None:
            out.update(speed=pl.SPEED[lvl], level=lvl, matched=label)
    out["numbers_ignored"] = bool(pl._SPEED_NUM.search(t) or pl._CROSS_NUM.search(t))
    return out


# ---------------------------------------------------------------- page

def build() -> dict:
    clips_list = list(iter_clips("test"))
    for c in clips_list:
        assert_allowed(c.game_id, c.dataset)
    clips = {c.clip_id: c for c in clips_list}
    order = {c.clip_id: i for i, c in enumerate(clips_list)}
    return {"match": clips_list[0].game_id, "continue": continue_section(clips, order),
            "speed": speed_section(clips, order), "crossings": crossings_section(), "rules": tempo_rules()}


def render(data: dict) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count(PLACEHOLDER) != 1:
        raise SystemExit(f"{TEMPLATE}: placeholder missing")
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return html.replace(PLACEHOLDER, blob)


def _nan_to_none(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    return x


def non_idsse(x) -> list[str]:
    """Every clip/match id in the page data that is not IDSSE (must be empty to publish)."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("match", "clip_id", "game_id") and isinstance(v, str) and not v.startswith("idsse_"):
                out.append(v)
            out += non_idsse(v)
    elif isinstance(x, list):
        for v in x:
            out += non_idsse(v)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--out", type=Path, default=OUT)
    g.add_argument("--publish", action="store_true", help="write docs/demo/index.html (IDSSE only)")
    a = ap.parse_args(argv)
    out = PUBLISH if a.publish else (a.out if a.out.is_absolute() else REPO_ROOT / a.out)
    if not a.publish and not out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        raise SystemExit("the demo page embeds tracking data: write it under data/ (git-ignored), "
                         "or use --publish for docs/demo/index.html")
    data = _nan_to_none(build())
    if a.publish:
        bad = non_idsse(data)
        if bad or not data["match"].startswith("idsse_"):
            raise SystemExit(f"refusing to publish: non-IDSSE data in the page {sorted(set(bad))[:5]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data), encoding="utf-8")
    c, s = data["continue"], data["speed"]
    print(f"continue: {c['clip_id']} (test clip {c['test_position']} of {c['n_test_clips']}; skipped {len(c['skipped'])})")
    print(f"speed:    {s['clip_id']} (skipped {len(s['skipped'])}); measured "
          + ", ".join(f"{p['requested']:.1f} -> {p['measured']:.2f}" for p in s["panels"])
          + f"; real {s['real']['measured']:.2f}")
    print(f"-> {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out} ({out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
