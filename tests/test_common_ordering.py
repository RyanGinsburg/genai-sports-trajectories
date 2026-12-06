"""src/common/ordering.py: GK first, then jersey (IDSSE); documented, flagged fallback elsewhere.

    .venv/bin/python tests/test_common_ordering.py
"""

from __future__ import annotations

import sys

import numpy as np

from common_fixtures import need_games, run, synthetic_match
from src.common import ordering
from src.common.load import list_game_ids, load_match
from src.common.normalize import normalize_match
from src.common.windows import extract_preset


def test_method_per_match():
    expect = {"idsse": (ordering.METHOD_JERSEY, False)}
    for gid in list_game_ids():
        m = load_match(gid, tracking_columns=[])
        got = ordering.order_method(m.players)
        if m.dataset == "idsse":
            assert got == expect["idsse"], (gid, got)
        elif gid == "metrica_sample_game_3":
            assert got == (ordering.METHOD_GK_MEANPOS, True), (gid, got)
        else:
            assert got == (ordering.METHOD_MEANPOS, True), (gid, got)


def test_synthetic_jersey_order():
    m = synthetic_match(labels=True)
    pl = m.players
    ids = [f"h{i}" for i in (5, 0, 3, 10, 1)]
    mxy = {p: (0.0, 0.0) for p in ids}
    order, guessed = ordering.order_team(ids, pl, ordering.METHOD_JERSEY, mxy, 1)
    # h0 is TW; jersey = 20 - i, so ascending jersey = descending i
    assert order == ["h0", "h10", "h5", "h3", "h1"] and not guessed, order


def test_synthetic_fallback_deepest_first():
    m = synthetic_match(labels=False)
    ids = ["h3", "h0", "h7"]
    mxy = {"h0": (-50.0, 0.0), "h3": (-38.0, 1.0), "h7": (-22.0, 2.0)}
    order, guessed = ordering.order_team(ids, m.players, ordering.METHOD_MEANPOS, mxy, 1)
    assert order == ["h0", "h3", "h7"] and guessed
    mirrored = {k: (-x, -y) for k, (x, y) in mxy.items()}          # same team attacking -x
    order2, _ = ordering.order_team(ids, m.players, ordering.METHOD_MEANPOS, mirrored, -1)
    assert order2 == order


def test_idsse_windows_gk_then_jersey():
    m, _ = normalize_match(load_match("idsse_DFL-MAT-J03WMX", tracking_columns=[]))
    w = extract_preset(m, "gen_20s_2p5hz")
    assert len(w) == 115 and w.n_home_slots == 11 and w.xy.shape[2] == 22
    assert not w.order_guessed.any()
    pl = m.players.set_index("player_id")
    for k in range(len(w)):
        for lo in (0, 11):
            ids = list(w.player_ids[k, lo:lo + 11])
            assert pl.loc[ids[0], "position"] == "TW", (k, ids[0])
            j = pl.loc[ids[1:], "jersey_number"].to_numpy()
            assert (np.diff(j) > 0).all(), (k, j)


def test_wcsf_windows_guessed():
    need_games("wcsf_groningen_match1")
    m, _ = normalize_match(load_match("wcsf_groningen_match1", tracking_columns=[]))
    w = extract_preset(m, "gen_20s_2p5hz")
    assert w.order_method == ordering.METHOD_MEANPOS and w.order_guessed.all()
    # The converter notes name the goalkeepers by position: home 888778, away 95573. The
    # heuristic is a guess: in 1 of 98 windows (P2, t = 2878.6 s, last minute) the away GK
    # averages x = -38.8 m, far upfield, and an outfield player is deepest.
    home_ok = (w.player_ids[:, 0] == "wcsf_groningen_match1_home_888778").sum()
    away_ok = (w.player_ids[:, 11] == "wcsf_groningen_match1_away_95573").sum()
    print(f"    WCSF heuristic GK = noted GK: home {home_ok}/{len(w)}, away {away_ok}/{len(w)}")
    assert home_ok == 98 and away_ok == 97, (home_ok, away_ok)


if __name__ == "__main__":
    sys.exit(run([test_method_per_match, test_synthetic_jersey_order, test_synthetic_fallback_deepest_first,
                  test_idsse_windows_gk_then_jersey, test_wcsf_windows_guessed]))
