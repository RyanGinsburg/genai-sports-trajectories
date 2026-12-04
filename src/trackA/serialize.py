"""Clip <-> text (docs/CLIP_TEXT_FORMAT.md). One line per frame, fixed slot order.

Slots: H1..H11 = home slots 0..10, A1..A11 = away slots 11..21 (common.ordering: GK first,
then jersey ascending), then the ball B. Coordinates are normalized metres (home attacks +x).

Variants (all round-trip within rounding / 2):
  labeled   f0 H1:40,-5 H2:-2,0 ... A11:35,-1 B:37,13          (audit-style, metres)
  nolabel   40,-5 -2,0 ... 35,-1 37,13                           (23 pairs, ball last)
  offset    nolabel on a non-negative grid: gx = round((x + 60) / r), gy = round((y + 40) / r)
  delta     offset keyframe every KEYFRAME_EVERY lines; other lines "d dx,dy ..." = grid change
            since the previous line ("=gx,gy" inside a d-line = absolute, used after a gap).
            Positions are clamped to the pitch + MARGIN_M (5 m), on integer grid bounds
            (grid_box), on both encode and decode;
            real usable IDSSE clips never exceed 3.5 m beyond the lines, so they are unchanged
Rounding r: 1.0 (default) or 0.5. Metres are printed with a decimal only when needed
("40", "40.5"); grid variants are integers in units of r. Missing value: "_".

parse() never raises on model output: it returns NaN-filled arrays plus a report.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

VARIANTS = ("labeled", "nolabel", "offset", "delta")
ROUNDINGS = (1.0, 0.5)
N_SLOTS = 22
N_HOME = 11
OFFSET = (60.0, 40.0)
KEYFRAME_EVERY = 10
PITCH = (105.0, 68.0)
MARGIN_M = 5.0                     # out-of-pitch = beyond the lines by more than this
LABELS = [f"H{i + 1}" for i in range(N_HOME)] + [f"A{i + 1}" for i in range(N_SLOTS - N_HOME)] + ["B"]
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_HDR = re.compile(r"^rate=(?P<rate>[\d.]+) round=(?P<round>[\d.]+) variant=(?P<variant>\w+)(?: frames=(?P<frames>\d+))?$")


# ---------------------------------------------------------------- serialize

def _check(rounding: float, variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if float(rounding) not in ROUNDINGS:
        raise ValueError(f"rounding must be one of {ROUNDINGS}, got {rounding!r}")


def _grid(v: float, r: float, off: float = 0.0) -> int:
    return int(np.rint((v + off) / r))


def grid_box(r: float, margin_m: float = MARGIN_M) -> tuple[int, int, int, int]:
    """Integer grid bounds (gx_min, gx_max, gy_min, gy_max) of the pitch + margin for the delta variant."""
    cx, cy = PITCH[0] / 2 + margin_m, PITCH[1] / 2 + margin_m
    return (math.ceil((-cx + OFFSET[0]) / r - 1e-9), math.floor((cx + OFFSET[0]) / r + 1e-9),
            math.ceil((-cy + OFFSET[1]) / r - 1e-9), math.floor((cy + OFFSET[1]) / r + 1e-9))


def _fmt_m(g: int, r: float) -> str:
    """Grid value g (units of r) as metres, minimal decimals; never '-0'."""
    v = g * r
    if v == 0:
        return "0"
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def _pair_abs(x: float, y: float, r: float, variant: str) -> str:
    if math.isnan(x) or math.isnan(y):
        return "_"
    if variant in ("offset", "delta"):
        return f"{_grid(x, r, OFFSET[0])},{_grid(y, r, OFFSET[1])}"
    return f"{_fmt_m(_grid(x, r), r)},{_fmt_m(_grid(y, r), r)}"


def header(rounding: float = 1.0, variant: str = "labeled", jerseys=None, rate_hz: float = 2.5,
           n_frames: int | None = None) -> str:
    """Two lines: format line and slot -> jersey map (jersey '?' when unknown)."""
    _check(rounding, variant)
    fr = f" frames={n_frames}" if n_frames is not None else ""
    line1 = f"rate={rate_hz:g} round={float(rounding):g} variant={variant}{fr}"
    js = list(jerseys) if jerseys is not None else [None] * N_SLOTS
    slots = " ".join(f"{LABELS[i]}=#{'?' if js[i] is None else int(js[i])}" for i in range(N_SLOTS))
    return f"{line1}\nslots {slots}"


def serialize_frames(xy: np.ndarray, ball: np.ndarray, rounding: float = 1.0, variant: str = "labeled",
                     start_index: int = 0) -> str:
    """Frame lines only (no header). xy (T, 22, 2), ball (T, 2). The first line of a delta
    segment is always a keyframe; labeled lines are numbered from start_index."""
    _check(rounding, variant)
    r = float(rounding)
    xy = np.asarray(xy, float)
    ball = np.asarray(ball, float)
    if xy.ndim != 3 or xy.shape[1:] != (N_SLOTS, 2) or ball.shape != (xy.shape[0], 2):
        raise ValueError(f"expected xy (T, {N_SLOTS}, 2) and ball (T, 2), got {xy.shape}, {ball.shape}")
    pts = np.concatenate([xy, ball[:, None, :]], axis=1)          # (T, 23, 2)
    gb = grid_box(r)                                              # delta: same integer box as parse()

    def dg(x, y):
        return (min(max(_grid(x, r, OFFSET[0]), gb[0]), gb[1]), min(max(_grid(y, r, OFFSET[1]), gb[2]), gb[3]))
    lines = []
    prev = None                                                   # grid values of the previous line
    for t in range(pts.shape[0]):
        p = pts[t]
        if variant == "labeled":
            lines.append(f"f{start_index + t} " + " ".join(f"{LABELS[s]}:{_pair_abs(*p[s], r, variant)}"
                                                           for s in range(len(LABELS))))
            continue
        if variant in ("nolabel", "offset"):
            lines.append(" ".join(_pair_abs(*p[s], r, variant) for s in range(len(LABELS))))
        elif t % KEYFRAME_EVERY == 0:                             # delta keyframe
            lines.append(" ".join("_" if np.isnan(p[s]).any() else "%d,%d" % dg(*p[s]) for s in range(len(LABELS))))
        else:
            parts = []
            for s in range(len(LABELS)):
                x, y = p[s]
                if math.isnan(x) or math.isnan(y):
                    parts.append("_")
                elif prev[s] is None:
                    parts.append("=%d,%d" % dg(x, y))
                else:
                    gx, gy = dg(x, y)
                    parts.append(f"{gx - prev[s][0]},{gy - prev[s][1]}")
            lines.append("d " + " ".join(parts))
        if variant == "delta":
            prev = [None if (math.isnan(x) or math.isnan(y)) else dg(x, y) for x, y in p]
    return "\n".join(lines)


def serialize(xy: np.ndarray, ball: np.ndarray, rounding: float = 1.0, variant: str = "labeled",
              jerseys=None, rate_hz: float = 2.5, with_header: bool = True) -> str:
    """Header (optional) + one line per frame."""
    body = serialize_frames(xy, ball, rounding, variant)
    if not with_header:
        return body
    return header(rounding, variant, jerseys, rate_hz, n_frames=np.asarray(xy).shape[0]) + "\n" + body


def serialize_clip(clip, rounding: float = 1.0, variant: str = "labeled", with_header: bool = True) -> str:
    return serialize(clip.xy, clip.ball, rounding, variant, clip.jerseys, clip.rate_hz, with_header)


# ---------------------------------------------------------------- parse

PLAYER_JUMP_M = 12.0 * 0.4                 # 12 m/s over one 2.5 Hz step


def _drift(xy: np.ndarray, ball: np.ndarray, key: np.ndarray, r: float) -> dict:
    """Jumps at keyframe resyncs vs ordinary steps (players and ball), in metres."""
    T = len(xy)
    if T < 2:
        return {"n_resyncs": 0}
    dp = np.linalg.norm(np.diff(xy, axis=0), axis=-1)            # (T-1, 22)
    db = np.linalg.norm(np.diff(ball, axis=0), axis=-1)          # (T-1,)
    at = key[1:]                                                 # step t-1 -> t ends on a keyframe
    rp, sp, rb = dp[at], dp[~at], db[at]

    def st(a, f):
        a = a[~np.isnan(a)]
        return float(f(a)) if a.size else float("nan")
    out = {"n_resyncs": int(at.sum()),
           "resync_jump_player_mean_m": st(rp, np.mean),
           "resync_jump_player_p95_m": st(rp, lambda a: np.percentile(a, 95)),
           "resync_jump_player_max_m": st(rp, np.max),
           "resync_jump_ball_max_m": st(rb, np.max),
           "step_player_mean_m": st(sp, np.mean),
           "n_player_resync_jumps_gt_4p8m": int(np.nansum(rp > PLAYER_JUMP_M))}
    out["resync_excess_m"] = out["resync_jump_player_mean_m"] - out["step_player_mean_m"]
    return out


@dataclass
class ParseResult:
    xy: np.ndarray                 # (T, 22, 2), NaN where unknown
    ball: np.ndarray               # (T, 2)
    frame_ok: np.ndarray           # (T,) bool: line parsed with exactly 22 players + ball
    report: dict = field(default_factory=dict)
    header: dict | None = None


def parse_header(text: str) -> dict | None:
    """{'rate_hz', 'rounding', 'variant', 'n_frames', 'jerseys'} from the first lines, or None."""
    out = None
    for line in text.splitlines()[:5]:
        line = line.strip()
        m = _HDR.match(line)
        if m:
            out = out or {}
            try:
                out.update(rate_hz=float(m["rate"]), rounding=float(m["round"]), variant=m["variant"],
                           n_frames=int(m["frames"]) if m["frames"] else None)
            except ValueError:
                pass
        elif line.startswith("slots "):
            out = out or {}
            js = []
            for tok in line[6:].split():
                _, _, j = tok.partition("=#")
                js.append(int(j) if j.isdigit() else None)
            out["jerseys"] = js
    return out


def _num(s: str) -> float | None:
    return float(s) if _NUM.match(s) else None


def _pair(tok: str) -> tuple[float, float] | None | str:
    """'x,y' -> (x, y); '_' -> 'missing'; anything else -> None (bad token)."""
    if tok == "_":
        return "missing"
    a, sep, b = tok.partition(",")
    if not sep:
        return None
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return None
    return x, y


def _is_header_line(line: str) -> bool:
    return bool(_HDR.match(line)) or line.startswith("slots ")


def parse(text: str, rounding: float | None = None, variant: str | None = None,
          n_frames: int | None = None, max_errors: int = 50, clamp: bool | None = None,
          clamp_margin_m: float = MARGIN_M) -> ParseResult:
    """Parse frame lines (header optional). Tolerates malformed model output.

    Rows follow the order of the frame lines. Missing or unparsable values are NaN.
    A frame is ok when its line has exactly 22 players + ball, all numeric (or '_').
    Report keys: n_lines, n_expected, n_ok, validity_rate, counts {kind: n}, errors
    [(line_no, kind, detail)], n_player_values, out_of_pitch_players, out_of_pitch_ball,
    on_pitch_share, and for delta: n_clamped_players, n_clamped_ball, drift {...}.

    Delta only (clamp defaults to True for delta, False otherwise): every decoded position
    is clamped to the pitch extended by clamp_margin_m (default 5 m; real usable IDSSE clips
    never go beyond 3.5 m, so ground truth is unchanged) and later deltas accumulate from the
    clamped value, so a runaway delta stream stays on the pitch. Keyframe lines (no "d")
    are absolute and resync every slot. drift = the jump at each resync (distance from the
    previous decoded line to the keyframe), compared with ordinary delta steps.
    """
    text = text if isinstance(text, str) else ""
    hdr = parse_header(text)
    if hdr:
        rounding = rounding if rounding is not None else hdr.get("rounding")
        variant = variant if variant is not None else hdr.get("variant")
        n_frames = n_frames if n_frames is not None else hdr.get("n_frames")
    variant = variant if variant in VARIANTS else "labeled"
    r = float(rounding) if rounding in ROUNDINGS else 1.0
    clamp = (variant == "delta") if clamp is None else bool(clamp)
    gbox = grid_box(r, clamp_margin_m)
    n_clamped = [0, 0]                     # players, ball
    key_row = []
    raw = [ln.strip() for ln in text.splitlines()]
    lines = [(i + 1, ln) for i, ln in enumerate(raw) if ln and not _is_header_line(ln)]
    T = len(lines)
    pts = np.full((T, len(LABELS), 2), np.nan)
    ok = np.zeros(T, bool)
    counts: dict[str, int] = {}
    errors: list = []

    def err(line_no, kind, detail=""):
        counts[kind] = counts.get(kind, 0) + 1
        if len(errors) < max_errors:
            errors.append((line_no, kind, str(detail)[:80]))

    prev_idx = None
    prev_grid = None                       # delta: grid values of the previous line
    for row, (no, line) in enumerate(lines):
        toks = line.split()
        good = True
        vals: list = [None] * len(LABELS)
        if variant == "labeled":
            if toks and re.fullmatch(r"f\d+", toks[0]):
                idx = int(toks[0][1:])
                if prev_idx is not None and idx != prev_idx + 1:
                    err(no, "frame_index", f"f{idx} after f{prev_idx}")
                prev_idx = idx
                toks = toks[1:]
            else:
                err(no, "frame_index", "no fN marker")
                good = False
            seen = set()
            for tok in toks:
                lab, sep, val = tok.partition(":")
                if not sep or lab not in LABELS:
                    err(no, "bad_token", tok)
                    good = False
                    continue
                if lab in seen:
                    err(no, "duplicate_slot", lab)
                    good = False
                    continue
                seen.add(lab)
                pv = _pair(val)
                if pv is None:
                    err(no, "bad_token", tok)
                    good = False
                    continue
                vals[LABELS.index(lab)] = pv
            if len(seen) != len(LABELS):
                err(no, "wrong_count", f"{len(seen)} of {len(LABELS)} slots")
                good = False
        else:
            is_delta = variant == "delta" and toks[:1] == ["d"]
            if is_delta:
                toks = toks[1:]
            key_row.append(not is_delta)
            if len(toks) != len(LABELS):
                err(no, "wrong_count", f"{len(toks)} of {len(LABELS)} values")
                good = False
            if is_delta and prev_grid is None:
                err(no, "delta_no_base")
                good = False
            for s, tok in enumerate(toks[: len(LABELS)]):
                absolute = not is_delta or tok.startswith("=")
                pv = _pair(tok.lstrip("=") if is_delta else tok)
                if pv is None:
                    err(no, "bad_token", tok)
                    good = False
                    continue
                if pv == "missing":
                    vals[s] = pv
                    continue
                if variant in ("offset", "delta"):
                    gx, gy = pv
                    if not absolute:
                        base = prev_grid[s] if prev_grid is not None else None
                        if base is None:
                            err(no, "delta_no_base", f"slot {s}")
                            good = False
                            continue
                        gx, gy = base[0] + gx, base[1] + gy
                    if clamp:
                        cgx, cgy = min(max(gx, gbox[0]), gbox[1]), min(max(gy, gbox[2]), gbox[3])
                        if (cgx, cgy) != (gx, gy):
                            n_clamped[s == N_SLOTS] += 1
                            gx, gy = cgx, cgy
                    vals[s] = ("grid", gx, gy)
                else:
                    vals[s] = pv
            if good is False and len(toks) != len(LABELS):
                vals = [None] * len(LABELS)            # unlabeled: a short line cannot be aligned
        grid_now = [None] * len(LABELS)
        for s, v in enumerate(vals):
            if v is None or v == "missing":
                if v == "missing":
                    counts["missing_values"] = counts.get("missing_values", 0) + 1
                continue
            if isinstance(v, tuple) and len(v) == 3:
                _, gx, gy = v
                grid_now[s] = (gx, gy)
                pts[row, s] = (gx * r - OFFSET[0], gy * r - OFFSET[1])
            else:
                pts[row, s] = v
        if variant == "delta":
            prev_grid = grid_now if any(g is not None for g in grid_now) else None
        ok[row] = good

    if n_frames is not None and T != n_frames:
        err(0, "frame_count", f"{T} lines, expected {n_frames}")
    if T and lines[-1][1] and not text.endswith("\n") and not ok[-1]:
        counts["truncated_last_line"] = 1
    xy, ball = pts[:, :N_SLOTS], pts[:, N_SLOTS]
    hl, hw = PITCH[0] / 2 + MARGIN_M, PITCH[1] / 2 + MARGIN_M
    pv = ~np.isnan(xy[..., 0])
    off_p = pv & ((np.abs(xy[..., 0]) > hl) | (np.abs(xy[..., 1]) > hw))
    bv = ~np.isnan(ball[:, 0])
    off_b = bv & ((np.abs(ball[:, 0]) > hl) | (np.abs(ball[:, 1]) > hw))
    n_exp = n_frames if n_frames is not None else T
    report = {
        "variant": variant, "rounding": r, "n_lines": T, "n_expected": n_exp, "n_ok": int(ok.sum()),
        "validity_rate": float(ok[: n_exp].sum() / n_exp) if n_exp else 0.0,
        "counts": counts, "errors": errors,
        "n_player_values": int(pv.sum()), "out_of_pitch_players": int(off_p.sum()),
        "out_of_pitch_ball": int(off_b.sum()),
        "on_pitch_share": float(1 - off_p.sum() / pv.sum()) if pv.sum() else float("nan"),
    }
    if variant == "delta":
        report.update(n_clamped_players=n_clamped[0], n_clamped_ball=n_clamped[1],
                      drift=_drift(xy, ball, np.array(key_row[:T], bool) if key_row else np.zeros(T, bool), r))
    return ParseResult(xy=xy, ball=ball, frame_ok=ok, report=report, header=hdr)
