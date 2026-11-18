"""Step 2 of the feasibility audit: how many clips the corpus yields, and their text size.

    .venv/bin/python scripts/analysis/clip_budget.py

Read-only COUNTING of candidate windows. No clips, files or resampled data are
written (beyond optional summary CSVs in $FEAS_OUT).

Windows: on each match's continuous frame timeline (period 1 then period 2, each
on its regular grid at the native rate), windows of `clip_s` seconds start at
frame 0 and step by the full length (no overlap) or half of it (50% overlap).

A window is USABLE if none of these exclusion flags is set (flags are evaluated
on every NATIVE frame inside the window, so the counts do not depend on the
sampling rate; the rate only changes text length):
  boundary   the window spans two periods
  dead_ball  more than 20% of its frames have ball.in_play == false
             (not evaluable where in_play is null: Metrica; the flag is then not set
             and the clip is counted under `dead_ball_unknown`)
  lt22       any frame has fewer than 22 tracked players (missing frames count as 0)
  sub        the on-pitch roster changes inside the window (a player's first or last
             tracked frame that is not a period start or end: substitutions, and also
             sendings-off)
  anomaly    any frame lies inside an anomalies.csv interval (any player, same period)
  ball_miss  any frame has no ball row

Token estimate: no tokenizer library is installed in .venv, so tokens are counted as
the number of pieces produced by the cl100k_base PRE-TOKENIZER regex (ASCII form,
written out below). BPE never merges across these pieces, so this is an exact LOWER
BOUND for cl100k/o200k-style tokenizers; every piece is a short ASCII string
(1-3 digits, a letter label, or a short punctuation run). Other providers'
tokenizers (e.g. Claude's) are not public and are not covered. Characters are
reported too.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import frame_index, game_dirs, load_game, per_frame_arrays, save  # noqa: E402

CLIP_S = (10, 20, 30)
RATES_HZ = (1.0, 2.5, 5.0)
DEAD_MAX = 0.20
FLAGS = ("boundary", "dead_ball", "lt22", "sub", "anomaly", "ball_miss")

# cl100k_base pattern with \p{L} -> [A-Za-z] and \p{N} -> [0-9] (our text is pure ASCII).
PRETOK = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}"
                    r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# Proposed 8/1/2 leave-matches-out split (see report): test keeps IDSSE and Metrica.
SPLIT = {
    "test": ["idsse_DFL-MAT-J03WMX", "metrica_sample_game_3"],
    "val": ["idsse_DFL-MAT-J03WOH"],
}


def split_of(game_id: str) -> str:
    return next((k for k, v in SPLIT.items() if game_id in v), "train")


def frame_line(t_rel: float, home_xy: np.ndarray, away_xy: np.ndarray, ball_xy) -> str:
    """One frame as text: time marker, H1..H11, A1..A11, ball B; metres rounded to 1 m."""
    parts = [f"t{t_rel:.1f}"]
    for tag, xy in (("H", home_xy), ("A", away_xy)):
        parts += [f"{tag}{i + 1}:{int(round(x))},{int(round(y))}" for i, (x, y) in enumerate(xy)]
    parts.append(f"B:{int(round(ball_xy[0]))},{int(round(ball_xy[1]))}")
    return " ".join(parts) + "\n"


def count(s: str) -> int:
    pieces = PRETOK.findall(s)
    assert "".join(pieces) == s
    return len(pieces)


def frame_flags(g: dict) -> dict[str, np.ndarray]:
    """Per-frame indicator arrays on the concatenated (P1, P2, ...) native grid."""
    fps = g["meta"]["tracking_fps_original"]
    arr = per_frame_arrays(g)
    t = g["tracking"]
    cols = {k: [] for k in ("period", "lt22", "dead", "known", "noball", "anom", "change")}
    for p, a in arr.items():
        n = len(a["ball"])
        cols["period"].append(np.full(n, p))
        cols["lt22"].append((a["n_home"] + a["n_away"]) < 22)
        cols["dead"].append(a["in_play"] == 0)
        cols["known"].append(a["in_play"] >= 0)
        cols["noball"].append(~a["ball"])
        anom = np.zeros(n, bool)
        an = g["anomalies"]
        if an is not None:
            for s, e in an.loc[an.period == p, ["start_time", "end_time"]].itertuples(index=False):
                anom[max(int(frame_index(s, fps)), 0):int(frame_index(e, fps)) + 1] = True
        cols["anom"].append(anom)
        change = np.zeros(n, bool)   # roster at f differs from f-1
        tp = t[t.period == p]
        fi = pd.Series(frame_index(tp.timestamp, fps), index=tp.index)
        span = fi.groupby(tp.player_id).agg(["min", "max"])
        change[span["min"][span["min"] > 0].to_numpy()] = True
        ends = span["max"][span["max"] < n - 1].to_numpy() + 1
        change[ends] = True
        cols["change"].append(change)
    return {k: np.concatenate(v) for k, v in cols.items()}


def window_flags(ff: dict, L: int, stride: int) -> pd.DataFrame:
    N = len(ff["period"])
    starts = np.arange(0, N - L + 1, stride)
    ends = starts + L            # exclusive

    def wsum(x, s=starts, e=ends):
        c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
        return c[e] - c[s]

    known_all = wsum(ff["known"]) == L
    dead_share = wsum(ff["dead"]) / L
    return pd.DataFrame({
        "start": starts,
        "boundary": ff["period"][starts] != ff["period"][ends - 1],
        "dead_ball": known_all & (dead_share > DEAD_MAX),
        "dead_ball_unknown": ~known_all,
        "lt22": wsum(ff["lt22"]) > 0,
        "sub": wsum(ff["change"], starts + 1, ends) > 0,
        "anomaly": wsum(ff["anom"]) > 0,
        "ball_miss": wsum(ff["noball"]) > 0,
    })


def token_sample(g: dict, n_frames: int = 400, seed: int = 0) -> tuple[float, float, str]:
    """Mean pre-token pieces and characters per frame line, from real frames with 22 players and a ball."""
    meta = g["meta"]
    fps = meta["tracking_fps_original"]
    t, b = g["tracking"], g["ball"]
    t = t.assign(fi=frame_index(t.timestamp, fps))
    b = b.assign(fi=frame_index(b.timestamp, fps)).set_index(["period", "fi"])
    sizes = t.groupby(["period", "fi"]).size()
    good = [k for k in sizes[sizes == 22].index if k in b.index]
    rng = np.random.default_rng(seed)
    pick = [good[i] for i in rng.choice(len(good), size=min(n_frames, len(good)), replace=False)]
    tok, ch, example = [], [], ""
    tt = t.set_index(["period", "fi"]).sort_index()
    for j, k in enumerate(pick):
        fr = tt.loc[k].sort_values("player_id")
        home = fr[fr.team_id == meta["home_team_id"]][["x", "y"]].to_numpy()
        away = fr[fr.team_id == meta["away_team_id"]][["x", "y"]].to_numpy()
        bxy = b.loc[k, ["x", "y"]].to_numpy(dtype=float).ravel()[:2]
        line = frame_line((j % 50) * 0.4, home, away, bxy)   # time marker cycles 0.0..19.6 as in a 20 s clip
        tok.append(count(line))
        ch.append(len(line))
        if j == 0:
            example = line
    return float(np.mean(tok)), float(np.mean(ch)), example


def main() -> None:
    print("== rate check: stride = native fps / rate (exact only if an integer)")
    for fps in (25.0, 10.0):
        for r in RATES_HZ:
            s = fps / r
            print(f"  {fps:>4} Hz -> {r} Hz: stride {s:g} frames ({'exact' if s == int(s) else 'NOT exact'})")

    games = [load_game(d, tracking_cols=["period", "timestamp", "player_id", "team_id", "x", "y"])
             for d in game_dirs()]
    rows, tokrows = [], []
    for g in games:
        fps = g["meta"]["tracking_fps_original"]
        ff = frame_flags(g)
        for clip_s in CLIP_S:
            L = int(round(clip_s * fps))
            for overlap, stride in (("none", L), ("50%", L // 2)):
                w = window_flags(ff, L, stride)
                usable = ~w[list(FLAGS)].any(axis=1)
                r = {"game_id": g["game_id"], "dataset": g["dataset"], "split": split_of(g["game_id"]),
                     "clip_s": clip_s, "overlap": overlap, "windows": len(w), "usable": int(usable.sum()),
                     "dead_ball_unknown": int(w.dead_ball_unknown.sum())}
                r.update({f"x_{f}": int(w[f].sum()) for f in FLAGS})
                # binding criteria: usable if this one flag were ignored
                for f in FLAGS:
                    r[f"usable_wo_{f}"] = int((~w[[x for x in FLAGS if x != f]].any(axis=1)).sum())
                rows.append(r)
        mtok, mch, ex = token_sample(g)
        tokrows.append({"game_id": g["game_id"], "dataset": g["dataset"], "tok_per_frame": mtok,
                        "chars_per_frame": mch, "example": ex})
    df = pd.DataFrame(rows)
    tk = pd.DataFrame(tokrows)
    save(df, "clip_budget.csv")
    save(tk, "tokens_per_frame.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    print("\n== per match, 20 s clips (exclusion flags are not exclusive)")
    print(df[df.clip_s == 20].drop(columns=[c for c in df if c.startswith("usable_wo")]).to_string(index=False))
    print("\n== per match, usable count if ONE flag were ignored (20 s, no overlap)")
    print(df[(df.clip_s == 20) & (df.overlap == "none")][["game_id", "usable"] + [f"usable_wo_{f}" for f in FLAGS]]
          .to_string(index=False))
    print("\n== usable clips by dataset, clip length and overlap")
    piv = df.pivot_table(index=["clip_s", "overlap"], columns="dataset", values="usable", aggfunc="sum")
    piv["ALL"] = piv.sum(axis=1)
    print(piv.to_string())
    print("\n== exclusion totals (all 11) by clip length and overlap")
    print(df.groupby(["clip_s", "overlap"])[["windows", "usable"] + [f"x_{f}" for f in FLAGS] + ["dead_ball_unknown"]]
          .sum().to_string())

    print("\n== tokens per frame line (cl100k pre-token pieces = lower bound) and characters, 400 sampled frames/match")
    print(tk.drop(columns="example").to_string(index=False))
    per_ds = tk.groupby("dataset")[["tok_per_frame", "chars_per_frame"]].mean()
    print(per_ds.to_string())
    tok_frame = tk.tok_per_frame.mean()
    ch_frame = tk.chars_per_frame.mean()
    print(f"corpus mean: {tok_frame:.1f} pieces/frame, {ch_frame:.1f} chars/frame")
    ex = tk.example.iloc[0]
    print("\nexample line (first sampled frame of", tk.game_id.iloc[0], "):")
    print(repr(ex))
    print("pieces:", PRETOK.findall(ex)[:20], "...", "total", count(ex), "chars", len(ex))

    print("\n== tokens per clip and totals (usable clips, all 11; tokens = frames x corpus-mean pieces/frame)")
    out = []
    for (clip_s, overlap), u in df.groupby(["clip_s", "overlap"]).usable.sum().items():
        u_idsse = int(df[(df.clip_s == clip_s) & (df.overlap == overlap) & (df.dataset == "idsse")].usable.sum())
        for r in RATES_HZ:
            nfr = int(round(clip_s * r))
            tpc = nfr * tok_frame
            out.append({"clip_s": clip_s, "rate_hz": r, "overlap": overlap, "frames_per_clip": nfr,
                        "tok_per_clip": round(tpc), "chars_per_clip": round(nfr * ch_frame),
                        "usable_all": int(u), "total_tok_all_M": round(u * tpc / 1e6, 2),
                        "usable_idsse": u_idsse, "total_tok_idsse_M": round(u_idsse * tpc / 1e6, 2)})
    out = pd.DataFrame(out).sort_values(["clip_s", "rate_hz", "overlap"])
    save(out, "token_budget.csv")
    print(out.to_string(index=False))

    print("\n== leave-matches-out split", SPLIT, "(train = the rest)")
    sp = df.pivot_table(index=["clip_s", "overlap"], columns=["split", "dataset"], values="usable", aggfunc="sum",
                        fill_value=0)
    print(sp.to_string())
    print("\nusable clips per split (all datasets):")
    print(df.pivot_table(index=["clip_s", "overlap"], columns="split", values="usable", aggfunc="sum").to_string())
    u20 = int(df[(df.clip_s == 20) & (df.overlap == "none")].usable.sum())
    print(f"usable 20 s clips without overlap: {u20} = {u20 * 20 / 3600:.2f} h")
    print("\nmatches per split:", df.drop_duplicates("game_id").groupby(["split", "dataset"]).size().to_dict())
    # Leakage across splits: IDSSE ids are global (id_scope), so shared players/teams can be counted.
    ids = {sp: (set(), set()) for sp in ("train", "val", "test")}
    for g in games:
        if g["meta"]["id_scope"] == "global":
            sp = split_of(g["game_id"])
            ids[sp][0].update(g["players"].player_id)
            ids[sp][1].update(g["players"].team_id)
    for sp in ("val", "test"):
        print(f"IDSSE {sp}: {len(ids[sp][0] & ids['train'][0])} of {len(ids[sp][0])} players and "
              f"{len(ids[sp][1] & ids['train'][1])} of {len(ids[sp][1])} teams also appear in train")

    # Recommended configuration: 20 s, 2.5 Hz, 1 m; 50% overlap in train only, none in val/test.
    tpc = int(round(20 * 2.5)) * tok_frame
    print(f"\n== recommended: 20 s @ 2.5 Hz, 1 m rounding, 50% overlap in train only ({tpc:.0f} pieces/clip)")
    for label, sel in (("all 11", df), ("IDSSE only", df[df.dataset == "idsse"])):
        tr = int(sel[(sel.clip_s == 20) & (sel.overlap == "50%") & (sel.split == "train")].usable.sum())
        va = int(sel[(sel.clip_s == 20) & (sel.overlap == "none") & (sel.split == "val")].usable.sum())
        te = int(sel[(sel.clip_s == 20) & (sel.overlap == "none") & (sel.split == "test")].usable.sum())
        print(f"  {label}: train {tr} clips ({tr * tpc / 1e6:.2f} M pieces), val {va} ({va * tpc / 1e6:.2f} M), "
              f"test {te} ({te * tpc / 1e6:.2f} M)")


if __name__ == "__main__":
    main()
