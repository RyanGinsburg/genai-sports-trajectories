"""src/common/resample.py: exact strides, errors for non-exact rates, quality_flag kept.

    .venv/bin/python tests/test_common_resample.py
"""

from __future__ import annotations

import sys

from common_fixtures import need_games, run, synthetic_match
from src.common.load import frame_index, load_match
from src.common.resample import frames_for, measured_share_by_phase, resample_match, resample_table, stride_for


def test_exact_strides():
    assert stride_for(25, 2.5) == 10 and stride_for(25, 5) == 5
    assert stride_for(10, 2.5) == 4 and stride_for(10, 5) == 2
    assert stride_for(25, 25) == 1 and stride_for(10, 10) == 1


def test_non_exact_raises():
    for native, target in ((25, 2), (25, 3), (10, 4), (10, 3), (25, 50), (10, 0.3)):
        try:
            stride_for(native, target)
        except ValueError:
            continue
        raise AssertionError(f"{native} -> {target} did not raise")
    try:
        frames_for(1.0, 2.5)
    except ValueError:
        return
    raise AssertionError("1 s at 2.5 Hz did not raise")


def test_synthetic_rows_and_phase():
    m = synthetic_match(fps=10, n_frames=40)
    r = resample_match(m, 2.5)
    fi = frame_index(r.tracking.timestamp, 10)
    assert (fi % 4 == 0).all() and r.rate_hz == 2.5
    assert len(r.tracking) == len(m.tracking) // 4
    assert list(r.tracking.columns) == list(m.tracking.columns)
    r1 = resample_table(m.tracking, 10, 2.5, phase={1: 0, 2: 1})
    f1 = frame_index(r1.timestamp, 10)
    assert (f1[r1.period == 1] % 4 == 0).all() and (f1[r1.period == 2] % 4 == 1).all()
    try:
        resample_match(r, 2.5)
    except ValueError:
        return
    raise AssertionError("resampling an already resampled match did not raise")


def test_quality_flag_preserved_wcsf():
    need_games("wcsf_groningen_match1")
    m = load_match("wcsf_groningen_match1", tracking_columns=["quality_flag"])
    for rate in (2.5, 5.0):
        r = resample_match(m, rate)
        k = stride_for(10, rate)
        fi = frame_index(m.tracking.timestamp, 10)
        expect = m.tracking[fi % k == 0].quality_flag.value_counts().to_dict()
        assert r.tracking.quality_flag.value_counts().to_dict() == expect, (rate, expect)
        assert set(r.tracking.quality_flag.unique()) <= {"measured", "interpolated"}
    share = measured_share_by_phase(m, 2.5)
    assert share[1][0] == 1.0, share            # audit E2.1: P1 even frames are all measured
    # odd phases in P2 come closest (audit: 95.1% of P2 measured rows are on odd frames)
    assert max(share[2], key=share[2].get) % 2 == 1, share


def test_best_phase_wcsf_windows():
    need_games("wcsf_groningen_match1")
    from src.common.resample import best_phase
    from src.common.windows import extract_preset
    m = load_match("wcsf_groningen_match1", tracking_columns=["quality_flag"])
    ph = best_phase(m, 2.5)
    # P1: even period frames are measured; P2 starts at timeline index 28014 (= 2 mod 4), and its
    # measured rows are on odd period frames, so any odd window phase (1 or 3) is best
    assert ph[1] in (0, 2) and ph[2] in (1, 3), ph
    w0, w1 = extract_preset(m, "gen_20s_2p5hz", phase=0), extract_preset(m, "gen_20s_2p5hz", phase=ph)
    assert len(w0) == len(w1) == 98                         # phase never changes the counts
    p2 = w1.period == 2
    assert (w1.quality[~p2] == 0).all() and (w0.quality[~p2] == 0).all()
    s0, s1 = (w0.quality[p2] == 0).mean(), (w1.quality[p2] == 0).mean()
    print(f"    WCSF P2 measured share at 2.5 Hz: phase 0 {s0:.3f}, best phase {s1:.3f}")
    assert s1 > 0.95 and s0 < 0.05
    assert best_phase(load_match("idsse_DFL-MAT-J03WMX", tracking_columns=["quality_flag"]), 2.5) == {}


def test_quality_flag_preserved_idsse_5hz():
    m = load_match("idsse_DFL-MAT-J03WMX", tracking_columns=["quality_flag"])
    r = resample_match(m, 5.0)
    assert (r.tracking.quality_flag == "measured").all()
    assert len(r.ball) == (frame_index(m.ball.timestamp, 25) % 5 == 0).sum()


def test_null_quality_flag_metrica():
    """Metrica has quality_flag null on every row (string dtype): no flag, not a crash."""
    need_games("metrica_sample_game_1")
    from src.common.resample import best_phase
    from src.common.windows import count_preset
    m = load_match("metrica_sample_game_1", tracking_columns=["quality_flag"])
    assert m.tracking.quality_flag.isna().all()
    share = measured_share_by_phase(m, 5.0)
    assert all(v == 0.0 for by_ph in share.values() for v in by_ph.values()), share
    assert best_phase(m, 5.0) == {} and best_phase(m, 2.5) == {}
    assert count_preset(m, "pred_7s_5hz", split="test").usable == 343      # phase "auto" works


if __name__ == "__main__":
    sys.exit(run([test_exact_strides, test_non_exact_raises, test_synthetic_rows_and_phase,
                  test_quality_flag_preserved_wcsf, test_best_phase_wcsf_windows, test_quality_flag_preserved_idsse_5hz,
                  test_null_quality_flag_metrica]))
