"""Spot-check pack: N random captioned clips as viewer JSON + an HTML list of captions.

    .venv/bin/python scripts/trackA/caption_spotcheck.py [--n 30] [--seed 0]

Clips are drawn uniformly from all three idsse_only splits (train with overlap, val, test).
Viewer JSON -> data/processed/viewer/spotcheck/; list -> reports/caption_spotcheck.html (both
git-ignored). The list makes NO claim that the captions are correct: it is for a human to watch
each clip in viewer/index.html and judge.
"""

from __future__ import annotations

import argparse
import html
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.trackA.captions import caption, labels_for, load_thresholds  # noqa: E402
from src.trackA.clips import clips_from_match, load_normalized, split_games  # noqa: E402
from src.trackA.descriptors import MatchContext, describe_clip  # noqa: E402
from src.trackA.viewer_json import clip_to_viewer, safe_name, write  # noqa: E402

SPLITS = ("train", "val", "test")


def clock(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    th = load_thresholds()
    pool = []                                   # (split, game_id, index)
    per_game = {}
    for sp in SPLITS:
        for g in split_games(sp):
            m = load_normalized(g)
            cl = clips_from_match(m, sp)
            per_game[(sp, g)] = (m, cl)
            pool += [(sp, g, i) for i in range(len(cl))]
    pick = sorted(random.Random(a.seed).sample(pool, a.n))
    out_dir = REPO_ROOT / "data" / "processed" / "viewer" / "spotcheck"
    rows = []
    ctxs = {}
    for k, (sp, g, i) in enumerate(pick, 1):
        m, cl = per_game[(sp, g)]
        c = cl[i]
        ctx = ctxs.setdefault((sp, g), MatchContext(m))
        d = describe_clip(c, ctx)
        labs = labels_for(d, th)
        cap = caption(d, labs, a.seed, c.clip_id)
        write(clip_to_viewer(c, caption=cap, extra={"labels": labs, "split": sp}), out_dir)
        rows.append((k, safe_name(c.clip_id), sp, c, labs, cap, d))
        print(f"{k:2d} {safe_name(c.clip_id)}  [{', '.join(labs) or '-'}]")
    report = REPO_ROOT / "reports" / "caption_spotcheck.html"
    report.parent.mkdir(exist_ok=True)
    trs = []
    for k, fn, sp, c, labs, cap, d in rows:
        facts = (f"poss changes {d['poss_changes']}, midfield crossings {d['half_cross']}, "
                 f"pressure {d['pressure']:.2f} ({d['pressure_team']}), speed {d['speed_mean']:.2f} m/s, "
                 f"team area {d['team_area']:.0f} m², carrier→opp {d['carrier_opp_dist']:.1f} m, "
                 f"shot {d['shot']}, goal {d['goal']}")
        trs.append(f"<tr><td>{k}</td><td><code>{html.escape(fn)}</code></td><td>{sp}</td>"
                   f"<td>P{c.period} {clock(c.t_start)}</td><td>{html.escape(', '.join(labs) or '—')}</td>"
                   f"<td>{html.escape(cap)}</td><td class=m>{html.escape(facts)}</td><td></td></tr>")
    report.write_text(f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>Caption Spot-check</title>
<style>body{{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;margin:16px;color:#1f1f1e;background:#f6f6f4}}
table{{border-collapse:collapse;background:#fff;width:100%}}td,th{{border:1px solid #d9d9d4;padding:6px 8px;vertical-align:top;text-align:left}}
th{{background:#eeeeea}}.m{{color:#6b6b68;font-size:12px}}code{{font-size:12px}}</style></head><body>
<h1 style="font-size:18px">Caption spot-check ({len(rows)} clips, seed {a.seed})</h1>
<p>Captions were generated automatically from measured descriptors with thresholds fitted on the train split
(<code>configs/caption_thresholds.json</code>). <strong>They have not been checked by a person.</strong>
Load each file from <code>data/processed/viewer/spotcheck/</code> in <code>viewer/index.html</code>
(the caption is shown under the pitch) and judge it. Coordinates are normalized: the home team attacks to the right.
Clock = period clock from the first tracking frame.</p>
<table><tr><th>#</th><th>File</th><th>Split</th><th>Clock</th><th>Labels</th><th>Caption</th><th>Measured descriptors</th><th>Your note</th></tr>
{chr(10).join(trs)}
</table></body></html>
""", encoding="utf-8")
    print(f"\n{len(rows)} viewer JSONs -> {out_dir}\nlist -> {report}")


if __name__ == "__main__":
    main()
