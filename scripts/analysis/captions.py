"""Step 3 of the feasibility audit: can clip captions be computed from what is standardized?

    .venv/bin/python scripts/analysis/captions.py

Read-only. Computes descriptors for the USABLE 20 s, non-overlapping windows defined in
clip_budget.py, prints their distributions per dataset and counts how many clips
the draft labels would select. Nothing is written except optional CSVs in $FEAS_OUT.

Descriptor definitions (all from standardized files; native frames unless stated):
  poss_changes     changes of ball.possession_team_id between consecutive frames
                   (IDSSE, WCSF). Metrica: not in the data -> NaN
  poss_changes_ev  PROXY from events: changes of team between consecutive on-ball events
                   (IDSSE: play, shot_at_goal, throw_in, free_kick, goal_kick, corner_kick,
                   kick_off, ball_claiming; Metrica: pass, carry, recovery, shot, set_piece),
                   placed by the event `frame` when given, else `timestamp`
  half_cross       ball crossings of x = 0 with a +-1 m hysteresis band
  att3_home/away   share of ball frames in the home / away team's attacking third
                   (|x| > length/6 on the side that team attacks, from metadata periods)
  half_max         max share of ball frames in one half (x > 0 or x < 0)
  speed_home/away  team mean speed: per player, distance between positions 1 s apart,
                   divided by 1 s, averaged over players and steps (positions only; no source speed)
  length/width     per team, mean over frames (every 0.2 s) of the x / y extent of the
                   outfield players; goalkeeper = HEURISTIC: the player deepest towards
                   his own goal on average in the clip (checked against IDSSE position 'TW')
  press_dist       median, over frames (every 0.2 s) where the player nearest the ball is
                   within 3 m of it, of that player's distance to the nearest opponent
  shot, shot_on_target, goal   events in the clip (IDSSE shot_at_goal; on target =
                   SuccessfulShot or SavedShot; goal = SuccessfulShot. Metrica shot; on target
                   = subtype ON TARGET; goal = subtype GOAL). WCSF: no events -> NaN

Draft labels:
  back_and_forth   poss_changes >= 3 and half_cross >= 3
  dominating       half_max >= 0.70
  slow_buildup     DRAFT (my definition, needs a decision): poss_changes == 0, the possessing
                   team's mean speed below the corpus median of team speeds, and the ball's
                   net advance toward that team's attacking goal < 10 m
  shot_on_goal     shot_on_target (and `shot` reported for any shot)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dense, describe, game_dirs, load_game, save  # noqa: E402
from clip_budget import FLAGS, frame_flags, window_flags  # noqa: E402

CLIP_S = 20
EV_TYPES = {"idsse": {"play", "shot_at_goal", "throw_in", "free_kick", "goal_kick", "corner_kick", "kick_off",
                      "ball_claiming"},
            "metrica": {"pass", "carry", "recovery", "shot", "set_piece"}}


def usable_starts(g: dict) -> tuple[np.ndarray, int]:
    fps = g["meta"]["tracking_fps_original"]
    L = int(round(CLIP_S * fps))
    w = window_flags(frame_flags(g), L, L)
    return w.start[~w[list(FLAGS)].any(axis=1)].to_numpy(), L


def events_on_grid(g: dict, D: dict) -> pd.DataFrame | None:
    """Events with a concatenated-grid index `gi` (from `frame` when present, else timestamp)."""
    ev = g["events"]
    if ev is None:
        return None
    fps = D["fps"]
    t = g["tracking"]
    first = t.groupby("period").frame.min()   # source frame number of each period's frame 0
    ev = ev.copy()
    fi_ts = np.rint(ev.timestamp * fps)
    fi_fr = ev.frame - ev.period.map(first)
    ev["fi"] = np.where(ev.frame.notna(), fi_fr, fi_ts)
    ev["gi"] = ev.period.map(D["offsets"]) + ev.fi
    return ev


def shot_kind(ds: str, ev: pd.DataFrame) -> pd.DataFrame:
    if ds == "idsse":
        s = ev[ev.event_type == "shot_at_goal"].copy()
        q = s.source_event_qualifiers.fillna("")
        s["on_target"] = q.str.contains('"SuccessfulShot"') | q.str.contains('"SavedShot"')
        s["goal"] = q.str.contains('"SuccessfulShot"')
    else:
        s = ev[ev.event_type == "shot"].copy()
        sub = s.source_event_qualifiers.fillna("").map(lambda x: json.loads(x).get("subtypes") or [] if x else [])
        s["on_target"] = sub.map(lambda x: "ON TARGET" in x)
        s["goal"] = sub.map(lambda x: "GOAL" in x)
    return s


def crossings(x: np.ndarray, band: float = 1.0) -> int:
    state, n = 0, 0
    for v in x[~np.isnan(x)]:
        s = 1 if v > band else (-1 if v < -band else 0)
        if s and state and s != state:
            n += 1
        if s:
            state = s
    return n


def clip_descriptors(g: dict, D: dict, s: int, L: int, ev, shots, gk_tw: dict) -> dict:
    fps = D["fps"]
    seg = slice(s, s + L)
    pos, ball, team = D["pos"][seg], D["ball"][seg], D["team"]
    hdir = int(D["home_dir"][s])
    length_m = g["meta"].get("pitch_length_m") or 105.0
    r = {"game_id": g["game_id"], "dataset": g["dataset"], "start": s}
    # possession (per frame)
    poss = D["poss"][seg]
    if (poss >= 0).all():
        r["poss_changes"] = int((poss[1:] != poss[:-1]).sum())
        vals, cnt = np.unique(poss, return_counts=True)
        r["poss_team"] = int(vals[cnt.argmax()])     # 1 home / 0 away (majority)
    else:
        r["poss_changes"], r["poss_team"] = np.nan, np.nan
    # event-based proxy
    if ev is not None and g["dataset"] in EV_TYPES:
        e = ev[(ev.gi >= s) & (ev.gi < s + L) & ev.event_type.isin(EV_TYPES[g["dataset"]]) & ev.team_id.notna()]
        tm = e.sort_values("gi").team_id.to_numpy()
        r["poss_changes_ev"] = int((tm[1:] != tm[:-1]).sum()) if len(tm) else 0
    else:
        r["poss_changes_ev"] = np.nan
    bx = ball[:, 0]
    r["half_cross"] = crossings(bx)
    ok = ~np.isnan(bx)
    third = length_m / 6
    r["att3_home"] = float(np.mean(bx[ok] * hdir > third))
    r["att3_away"] = float(np.mean(-bx[ok] * hdir > third))
    r["half_max"] = float(max(np.mean(bx[ok] > 0), np.mean(bx[ok] < 0)))
    # speeds from 1 s displacements
    step = int(round(fps))
    p1 = pos[::step]
    disp = np.linalg.norm(np.diff(p1, axis=0), axis=2)   # (steps, players), NaN if either missing
    for tv, name in ((1, "home"), (0, "away")):
        r[f"speed_{name}"] = float(np.nanmean(disp[:, team == tv])) if np.isfinite(disp[:, team == tv]).any() else np.nan
    # compactness (every 0.2 s), outfield by GK heuristic
    sub = pos[:: max(int(round(fps / 5)), 1)]
    for tv, name in ((1, "home"), (0, "away")):
        cols = np.flatnonzero(team == tv)
        tdir = hdir if tv == 1 else -hdir
        mx = np.nanmean(sub[:, cols, 0] * tdir, axis=0)
        cols_on = cols[~np.isnan(mx)]
        gk = cols_on[np.nanargmin(mx[~np.isnan(mx)])]
        gk_tw.setdefault(g["game_id"], []).append(gk)
        out = cols_on[cols_on != gk]
        xs, ys = sub[:, out, 0], sub[:, out, 1]
        r[f"length_{name}"] = float(np.nanmean(np.nanmax(xs, 1) - np.nanmin(xs, 1)))
        r[f"width_{name}"] = float(np.nanmean(np.nanmax(ys, 1) - np.nanmin(ys, 1)))
    # pressing proxy
    bsub = ball[:: max(int(round(fps / 5)), 1)]
    d = np.linalg.norm(sub - bsub[:, None, :], axis=2)
    vals = []
    for k in range(len(sub)):
        if np.isnan(d[k]).all():
            continue
        c = np.nanargmin(d[k])
        if d[k, c] > 3.0:
            continue
        opp = np.flatnonzero(team != team[c])
        dd = np.linalg.norm(sub[k, opp] - sub[k, c], axis=1)
        if np.isfinite(dd).any():
            vals.append(np.nanmin(dd))
    r["press_dist"] = float(np.median(vals)) if vals else np.nan
    r["press_frames"] = len(vals)
    # shots
    if shots is not None:
        sh = shots[(shots.gi >= s) & (shots.gi < s + L)]
        r["shot"], r["shot_on_target"], r["goal"] = int(len(sh) > 0), int(sh.on_target.any()), int(sh.goal.any())
    else:
        r["shot"] = r["shot_on_target"] = r["goal"] = np.nan
    # slow build-up inputs: net ball advance toward the majority-possession team's goal
    if not np.isnan(r["poss_team"]):
        pdir = hdir if r["poss_team"] == 1 else -hdir
        xv = bx[ok]
        r["ball_advance"] = float((xv[-1] - xv[0]) * pdir) if len(xv) else np.nan
        r["speed_poss_team"] = r["speed_home"] if r["poss_team"] == 1 else r["speed_away"]
    else:
        r["ball_advance"] = r["speed_poss_team"] = np.nan
    return r


def possession_change_context(g: dict, D: dict) -> dict | None:
    """Where possession changes happen relative to dead ball (for the WCSF carry-forward question)."""
    poss, ip = D["poss"], D["in_play"]
    if not (poss >= 0).any() or not (ip >= 0).any():
        return None
    same_period = D["period"][1:] == D["period"][:-1]
    ch = np.flatnonzero((poss[1:] != poss[:-1]) & same_period) + 1
    return {"game_id": g["game_id"], "changes": len(ch),
            "during_dead": int((ip[ch] == 0).sum()),
            "at_dead_to_live": int(((ip[ch] == 1) & (ip[ch - 1] == 0)).sum()),
            "during_live": int(((ip[ch] == 1) & (ip[ch - 1] == 1)).sum())}


def main() -> None:
    rows, ctx, gk_check = [], [], []
    shot_totals: dict[str, int] = {}
    for gdir in game_dirs():
        g = load_game(gdir, tracking_cols=["period", "timestamp", "player_id", "team_id", "x", "y", "frame"])
        D = dense(g)
        starts, L = usable_starts(g)
        ev = events_on_grid(g, D)
        shots = None
        if ev is not None:
            shots = shot_kind(g["dataset"], ev)
            shot_totals[g["dataset"]] = shot_totals.get(g["dataset"], 0) + len(shots)
        gk_tw: dict = {}
        for s in starts:
            rows.append(clip_descriptors(g, D, s, L, ev, shots, gk_tw))
        c = possession_change_context(g, D)
        if c:
            ctx.append(c)
        pos_col = g["players"].position
        if pos_col.notna().any() and g["game_id"] in gk_tw:
            picks = np.array(gk_tw[g["game_id"]])
            lab = pos_col.to_numpy()[picks].astype(str)
            is_gk = np.isin(lab, ["TW", "Goalkeeper"])
            gk_check.append({"game_id": g["game_id"], "team_clips": len(picks), "heuristic_is_labelled_gk": is_gk.mean()})
    df = pd.DataFrame(rows)
    save(df, "caption_descriptors.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    print("usable 20 s clips per dataset:", df.groupby("dataset").size().to_dict())
    desc_cols = ["poss_changes", "poss_changes_ev", "half_cross", "att3_home", "att3_away", "half_max",
                 "speed_home", "speed_away", "length_home", "length_away", "width_home", "width_away",
                 "press_dist", "shot", "shot_on_target", "goal"]
    print("\n== descriptor distributions per dataset (n = clips with a value)")
    out = []
    for ds, sel in df.groupby("dataset"):
        for c in desc_cols:
            d = describe(sel[c])
            out.append({"dataset": ds, "descriptor": c, **d})
    dist = pd.DataFrame(out)
    save(dist, "caption_distributions.csv")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(dist.to_string(index=False))

    print("\n== matches with the inputs (non-NaN on every usable clip of the match)")
    have = df.groupby("game_id")[desc_cols].apply(lambda x: x.notna().all())
    print(have.astype(int).to_string())

    # labels
    speed_med = np.nanmedian(np.concatenate([df.speed_home, df.speed_away]))
    df["back_and_forth"] = np.where(df.poss_changes.isna(), np.nan, (df.poss_changes >= 3) & (df.half_cross >= 3))
    df["back_and_forth_evproxy"] = np.where(df.poss_changes_ev.isna(), np.nan,
                                            (df.poss_changes_ev >= 3) & (df.half_cross >= 3))
    df["dominating"] = df.half_max >= 0.70
    df["slow_buildup"] = np.where(df.poss_changes.isna(), np.nan,
                                  (df.poss_changes == 0) & (df.speed_poss_team < speed_med) & (df.ball_advance < 10))
    labels = ["back_and_forth", "back_and_forth_evproxy", "dominating", "slow_buildup", "shot", "shot_on_target", "goal"]
    print(f"\n== draft labels: clips qualifying / clips evaluable, per dataset (team-speed median {speed_med:.3f} m/s)")
    lab = []
    for ds, sel in df.groupby("dataset"):
        for c in labels:
            v = pd.to_numeric(sel[c], errors="coerce")
            lab.append({"dataset": ds, "label": c, "qualify": int(np.nansum(v)), "evaluable": int(v.notna().sum()),
                        "clips": len(sel)})
    lab = pd.DataFrame(lab)
    save(lab, "caption_labels.csv")
    print(lab.pivot(index="label", columns="dataset", values=["qualify", "evaluable"]).to_string())

    idsse = df[df.dataset == "idsse"]
    print("\n== event proxy vs per-frame possession changes on IDSSE usable clips")
    print(f"  Pearson r = {idsse.poss_changes.corr(idsse.poss_changes_ev):.3f}, "
          f"Spearman = {idsse.poss_changes.corr(idsse.poss_changes_ev, method='spearman'):.3f}, "
          f"mean frame {idsse.poss_changes.mean():.2f} vs event {idsse.poss_changes_ev.mean():.2f}")
    a, b = idsse.poss_changes >= 3, idsse.poss_changes_ev >= 3
    print(f"  '>=3 changes' agreement {np.mean(a == b):.3f}; frame-based yes {int(a.sum())}, event-based yes {int(b.sum())},"
          f" both {int((a & b).sum())}")
    print("\n== shot events in the whole matches vs usable clips containing one")
    print("  shot events per dataset:", shot_totals)
    print("  usable clips with a shot:", df.groupby("dataset").shot.sum(min_count=1).to_dict(), "(NaN = no events)")
    print("\n== possession changes vs dead ball (whole matches, all frames)")
    print(pd.DataFrame(ctx).to_string(index=False))
    print("\n== goalkeeper heuristic vs labelled GK (players.csv position)")
    print(pd.DataFrame(gk_check).to_string(index=False))


if __name__ == "__main__":
    main()
