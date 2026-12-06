"""src/common/windows.py: filters (each switchable), presets, sampling, audit counts.

    .venv/bin/python tests/test_common_windows.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common_fixtures import need_games, run, synthetic_match
from src.common.load import load_match
from src.common.windows import FILTERS, PRESETS, count_preset, count_windows, extract_preset, extract_windows, preset_params


def _count(m, **kw):
    return count_windows(m, rate_hz=2.5, input_s=4.0, stride_s=4.0, **kw)


def test_clean_synthetic_all_usable():
    m = synthetic_match(fps=10, n_frames=200)            # 20 s per period, 40 s total
    c = _count(m)
    assert c.windows == 10 and c.usable == 10 and sum(c.flagged.values()) == 0, c


def test_each_filter_triggers_and_switches_off():
    base = synthetic_match(fps=10, n_frames=200)
    # boundary: a stride that makes a window cross the period edge (frames 180..219)
    c = count_windows(base, rate_hz=2.5, input_s=4.0, stride_s=2.0)
    assert c.flagged["boundary"] == 1 and c.usable == c.windows - 1
    assert count_windows(base, rate_hz=2.5, input_s=4.0, stride_s=2.0,
                         filters=set(FILTERS) - {"boundary"}).usable == c.windows
    # dead_ball: 9 of 40 frames dead (22.5% > 20%) in window 0; 8 of 40 (20%) is not > 20%
    for n_dead, flagged in ((9, 1), (8, 0)):
        m = synthetic_match(fps=10, n_frames=200)
        m.ball.loc[(m.ball.period == 1) & (m.ball.timestamp < n_dead / 10 - 1e-9), "in_play"] = False
        assert _count(m).flagged["dead_ball"] == flagged, n_dead
    m = synthetic_match(fps=10, n_frames=200)
    m.ball["in_play"] = pd.array([pd.NA] * len(m.ball), dtype="boolean")
    c = _count(m)
    assert c.flagged["dead_ball"] == 0 and c.dead_ball_unknown == c.windows and c.usable == c.windows
    # lt22: drop one player's row on one frame
    m = synthetic_match(fps=10, n_frames=200)
    drop = (m.tracking.period == 1) & (m.tracking.player_id == "h3") & np.isclose(m.tracking.timestamp, 1.0)
    m.tracking = m.tracking[~drop]
    c = _count(m)
    assert c.flagged["lt22"] == 1 and c.usable == 9
    assert _count(m, filters=set(FILTERS) - {"lt22"}).usable == 10
    # sub: h3 leaves at 5 s of P1 and h11 enters (22 players throughout)
    m = synthetic_match(fps=10, n_frames=200)
    t = m.tracking
    later = (t.period == 1) & (t.player_id == "h3") & (t.timestamp >= 5.0 - 1e-9)
    t.loc[later, "player_id"] = "h11"
    m.players = pd.concat([m.players, m.players[m.players.player_id == "h3"].assign(player_id="h11", starting=False)])
    c = _count(m)
    assert c.flagged["sub"] == 1 and c.flagged["lt22"] == 0 and c.usable == 9, c
    assert _count(m, filters=set(FILTERS) - {"sub"}).usable == 10
    # anomaly
    m = synthetic_match(fps=10, n_frames=200)
    m.anomalies = pd.DataFrame([{"anomaly_type": "frozen_position", "period": 2, "player_id": "a1",
                                 "start_time": 3.5, "end_time": 4.5}])
    c = _count(m)
    assert c.flagged["anomaly"] == 2 and c.usable == 8, c                # P2 windows 0-4 s and 4-8 s
    # ball_miss
    m = synthetic_match(fps=10, n_frames=200)
    m.ball = m.ball[~((m.ball.period == 2) & np.isclose(m.ball.timestamp, 19.9))]
    c = _count(m)
    assert c.flagged["ball_miss"] == 1 and c.usable == 9
    assert _count(m, filters=[]).usable == 10


def test_sampling_and_shapes():
    m = synthetic_match(fps=10, n_frames=200)
    w = extract_windows(m, rate_hz=2.5, input_s=2.0, horizon_s=2.0, stride_s=4.0)
    assert w.xy.shape == (10, 10, 22, 2) and w.input_frames == 5 and w.horizon_frames == 5
    # sample k of window 0 is native frame 4k -> t = 0.4 k s; h0's x = -50 + 0.1 t in P1
    slot = list(w.player_ids[0]).index("h0")
    assert np.allclose(w.xy[0, :, slot, 0], -50 + 0.1 * 0.4 * np.arange(10), atol=1e-5)
    assert np.allclose(w.t_start[:5], [0, 4, 8, 12, 16]) and (w.period[:5] == 1).all()
    assert (w.quality == 0).all() and w.valid.all() and w.ball_valid.all()
    assert w.inputs.shape[1] == 5 and w.targets.shape[1] == 5


def test_parameter_errors():
    m = synthetic_match(fps=10, n_frames=200)
    for kw in ({"rate_hz": 3.0, "input_s": 4.0},                       # not an exact stride
               {"rate_hz": 2.5, "input_s": 1.0},                       # 2.5 frames
               {"rate_hz": 2.5, "input_s": 4.0, "stride_s": 0.3},      # 3 native frames, not a multiple of 4
               {"rate_hz": 2.5, "input_s": 4.0, "filters": ["nope"]}):
        try:
            count_windows(m, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} did not raise")
    from src.common.resample import resample_match
    try:
        count_windows(resample_match(m, 5.0), rate_hz=2.5, input_s=4.0)
    except ValueError:
        return
    raise AssertionError("resampled match accepted")


def test_presets():
    need_games("wcsf_groningen_match1")
    assert PRESETS["gen_20s_2p5hz"] == {"rate_hz": 2.5, "input_s": 20.0, "horizon_s": 0.0, "stride_s": 20.0,
                                        "train_stride_s": 10.0}
    assert PRESETS["pred_7s_5hz"] == {"rate_hz": 5.0, "input_s": 2.0, "horizon_s": 5.0, "stride_s": 7.0,
                                      "train_stride_s": 1.0}
    for name, train_stride, eval_stride in (("gen_20s_2p5hz", 10.0, 20.0), ("pred_7s_5hz", 1.0, 7.0)):
        assert preset_params(name, "train")["stride_s"] == train_stride
        for sp in (None, "val", "test"):
            assert preset_params(name, sp)["stride_s"] == eval_stride and "train_stride_s" not in preset_params(name, sp)
    try:
        preset_params("gen_20s_2p5hz", "dev")
        raise RuntimeError("bad split accepted")
    except ValueError:
        pass
    m = load_match("wcsf_groningen_match1", tracking_columns=["quality_flag"])
    g = extract_preset(m, "gen_20s_2p5hz")
    p = extract_preset(m, "pred_7s_5hz")
    assert len(extract_preset(m, "gen_20s_2p5hz", split="train")) == 201      # audit E2.4: WCSF 50% overlap
    assert count_preset(m, "pred_7s_5hz", split="train").usable == 2643
    # decision 2026-11-29: phase "auto" (best_phase) is the default -> WCSF samples on measured rows
    p2 = g.period == 2
    assert (g.quality[~p2] == 0).all() and (g.quality[p2] == 0).mean() > 0.95
    w0 = extract_preset(m, "gen_20s_2p5hz", phase=0)
    assert (w0.quality[w0.period == 2] == 0).mean() < 0.05
    assert g.xy.shape[1:] == (50, 22, 2) and len(g) == 98       # audit E2.2: WCSF 98
    assert p.xy.shape[1:] == (35, 22, 2) and p.input_frames == 10 and p.horizon_frames == 25
    assert g.valid.all() and p.valid.all()


def test_audit_counts_idsse_metrica():
    need_games("metrica_sample_game_1")
    # audit E2.2 (20 s, no overlap): J03WMX 115, J03WN1 5 (68 without lt22), Metrica G1 54 (206 w/o ball_miss)
    for gid, usable, drop, without in (("idsse_DFL-MAT-J03WMX", 115, "anomaly", 122),
                                       ("idsse_DFL-MAT-J03WN1", 5, "lt22", 68),
                                       ("metrica_sample_game_1", 54, "ball_miss", 206)):
        m = load_match(gid, tracking_columns=[])
        assert count_preset(m, "gen_20s_2p5hz").usable == usable, gid
        assert count_preset(m, "gen_20s_2p5hz", filters=set(FILTERS) - {drop}).usable == without, gid


if __name__ == "__main__":
    sys.exit(run([test_clean_synthetic_all_usable, test_each_filter_triggers_and_switches_off,
                  test_sampling_and_shapes, test_parameter_errors, test_presets, test_audit_counts_idsse_metrica]))
