"""Step 4 of the feasibility audit: representation blockers.

    .venv/bin/python scripts/analysis/representation.py

Read-only checks: (a) player identity and ordering inputs, (b) attack direction per
period and whether the data agree with it, (c) pitch size and coordinate frame,
(d) frames with fewer than 11 in a team, (e) coordinate ranges and out-of-pitch values.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import frame_index, game_dirs, load_game, per_frame_arrays, save  # noqa: E402

GK_LABELS = {"TW", "Goalkeeper"}


def main() -> None:
    rows = []
    for gdir in game_dirs():
        g = load_game(gdir, tracking_cols=["period", "timestamp", "player_id", "team_id", "x", "y"])
        m, t, pl, b, ev = g["meta"], g["tracking"], g["players"], g["ball"], g["events"]
        fps = m["tracking_fps_original"]
        L, W = m.get("pitch_length_m"), m.get("pitch_width_m")
        t = t.assign(fi=frame_index(t.timestamp, fps))
        # (a) identity
        teams_per_player = t.groupby("player_id").team_id.nunique()
        gaps = 0
        for (p, pid), s in t.groupby(["period", "player_id"]).fi:
            gaps += int((np.diff(np.sort(s.to_numpy())) > 1).any())
        gk_lab = pl.position.astype(str).isin(GK_LABELS)
        # (b) direction: home outfield mean x (all frames) vs metadata
        dir_ok = []
        for pp in m["periods"]:
            tp = t[t.period == pp["period"]]
            hx = tp[tp.team_id == m["home_team_id"]].x.mean()
            ax_ = tp[tp.team_id == m["away_team_id"]].x.mean()
            # home attacking +x should sit on average at lower x than away (own goal at -x)
            dir_ok.append(bool((hx < ax_) == pp["home_attacks_positive_x"]))
        # (d) fewer than 11 per team
        arr = per_frame_arrays(g)
        nh = np.concatenate([a["n_home"] for a in arr.values()])
        na = np.concatenate([a["n_away"] for a in arr.values()])
        lt11 = (nh < 11) | (na < 11)
        reds = 0
        if ev is not None:
            q = ev.source_event_qualifiers.fillna("")
            reds = int(q.str.contains('"CardColor":"red"').sum()
                       + q.str.contains('"RED"').sum())
        # (e) ranges
        hx, hy = L / 2, W / 2
        out_p = (t.x.abs() > hx) | (t.y.abs() > hy)
        out_p5 = (t.x.abs() > hx + 5) | (t.y.abs() > hy + 5)
        r = {
            "game_id": g["game_id"], "id_scope": m["id_scope"], "players": len(pl),
            "player_multi_team": int((teams_per_player > 1).sum()), "players_reentering": gaps,
            "jersey_share": pl.jersey_number.notna().mean(), "position_share": pl.position.notna().mean(),
            "gk_labelled": int(gk_lab.sum()), "starting_known_share": pl.starting.notna().mean(),
            "dir_meta": "/".join("+" if pp["home_attacks_positive_x"] else "-" for pp in m["periods"]),
            "dir_consistent": all(dir_ok),
            "pitch": f"{L}x{W}", "origin": m["coordinate_system"]["origin"], "units": m["coordinate_system"]["units"],
            "frames_team_lt11": int(lt11.sum()), "frames_team_lt11_share": lt11.mean(), "red_card_events": reds,
            "x_min": t.x.min(), "x_max": t.x.max(), "y_min": t.y.min(), "y_max": t.y.max(),
            "player_rows_off_pitch": int(out_p.sum()), "player_rows_off_pitch_share": out_p.mean(),
            "player_rows_off_pitch_gt5m": int(out_p5.sum()),
        }
        if b is not None:
            bo = (b.x.abs() > hx) | (b.y.abs() > hy)
            r.update({"ball_x_min": b.x.min(), "ball_x_max": b.x.max(), "ball_y_min": b.y.min(),
                      "ball_y_max": b.y.max(), "ball_rows_off_pitch_share": bo.mean(),
                      "ball_off_pitch_while_in_play": int((bo & (b.in_play == True)).sum())})  # noqa: E712
        rows.append(r)
    df = pd.DataFrame(rows)
    save(df, "representation.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print(df.set_index("game_id").T.to_string())


if __name__ == "__main__":
    main()
