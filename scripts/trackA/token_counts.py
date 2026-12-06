"""Token counts of serialized gen_20s_2p5hz clips with the base-model tokenizer (Qwen/Qwen3.5-9B).

    .venv/bin/python scripts/trackA/token_counts.py [--split test] [--json OUT]

For each variant x rounding over every usable clip of the split: tokens per frame line
(frame lines incl. newline, divided by frames), header tokens, tokens per clip
(header + frames), round-trip max error, compared with the audit's 142 pre-tokenizer
pieces per frame (cl100k regex lower bound, docs/history/feasibility_report.md E2.3).
Reads data/standardized only; writes nothing unless --json is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.trackA import tokenizer as tok  # noqa: E402
from src.trackA.clips import iter_clips  # noqa: E402
from src.trackA.serialize import ROUNDINGS, VARIANTS, header, parse, serialize_frames  # noqa: E402

AUDIT_PIECES_PER_FRAME = 142


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    clips = list(iter_clips(a.split))
    print(f"tokenizer {tok.BASE_MODEL} @ {tok.REVISION[:12]}; split {a.split}: {len(clips)} clips x "
          f"{clips[0].n_frames} frames ({clips[0].rate_hz} Hz)")
    rows = []
    for v in VARIANTS:
        for r in ROUNDINGS:
            per_frame, per_clip, hdr_n, chars, err = [], [], [], [], 0.0
            for c in clips:
                body = serialize_frames(c.xy, c.ball, r, v) + "\n"
                h = header(r, v, c.jerseys, c.rate_hz, c.n_frames) + "\n"
                nb, nh = tok.count(body), tok.count(h)
                per_frame.append(nb / c.n_frames)
                per_clip.append(nb + nh)
                hdr_n.append(nh)
                chars.append(len(body) / c.n_frames)
                p = parse(h + body)
                err = max(err, float(np.nanmax(np.abs(p.xy - c.xy))), float(np.nanmax(np.abs(p.ball - c.ball))))
                assert p.report["n_ok"] == c.n_frames, (v, r, p.report)
            pf = np.array(per_frame)
            rows.append(dict(variant=v, rounding=r, tok_frame_mean=float(pf.mean()),
                             tok_frame_p95=float(np.percentile(pf, 95)), tok_frame_max=float(pf.max()),
                             header=float(np.mean(hdr_n)), tok_clip_mean=float(np.mean(per_clip)),
                             tok_clip_max=int(np.max(per_clip)), chars_frame=float(np.mean(chars)),
                             max_err_m=err, vs_audit=float(pf.mean() / AUDIT_PIECES_PER_FRAME)))
    print(f"\n| variant | round | tok/frame mean | p95 | max | header | tok/clip mean | max | chars/frame | "
          f"max err (m) | vs audit 142 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['variant']} | {x['rounding']:g} m | {x['tok_frame_mean']:.1f} | {x['tok_frame_p95']:.1f} | "
              f"{x['tok_frame_max']:.1f} | {x['header']:.0f} | {x['tok_clip_mean']:,.0f} | {x['tok_clip_max']:,} | "
              f"{x['chars_frame']:.1f} | {x['max_err_m']:.3f} | {x['vs_audit']:.2f}x |")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"split": a.split, "n_clips": len(clips), "rows": rows}, indent=1))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
