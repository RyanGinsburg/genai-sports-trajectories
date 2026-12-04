"""Clips for Track A: gen_20s_2p5hz windows of the idsse_only view, as one record per clip.

Pipeline (docs/COMMON_API.md): load_match (native) -> normalize_match (home attacks +x in
every period) -> extract_preset("gen_20s_2p5hz", split=...) (train: train_stride_s = 10 s,
val/test: stride_s = 20 s). Slot order comes from common.ordering via Windows.player_ids
(GK first, then jersey ascending, per team; home slots 0..10, away 11..21).
Every match passes the IDSSE allowlist (src/trackA/allowlist.py) before it is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from src.common import splits
from src.common.load import Match, load_match
from src.common.normalize import normalize_match
from src.common.resample import stride_for
from src.common.windows import extract_preset, preset_params
from src.trackA.allowlist import assert_allowed

PRESET = "gen_20s_2p5hz"
VIEW = "idsse_only"
HOME_COLOR, AWAY_COLOR = "#2a78d6", "#eb6834"      # scripts/plot_frame.py palette


@dataclass
class Clip:
    clip_id: str                  # <game_id>/p<period>/<t_start in 0.1 s>
    game_id: str
    dataset: str
    split: str | None
    period: int
    t_start: float                # period clock (s) of the first sample
    rate_hz: float
    xy: np.ndarray                # (T, 22, 2) float, metres, normalized (home attacks +x)
    ball: np.ndarray              # (T, 2) float, NaN where no ball row
    in_play: np.ndarray           # (T,) int8 1/0/-1
    player_ids: list[str]         # (22,)
    jerseys: list[int | None]     # (22,)
    team: np.ndarray              # (22,) 1 home / 0 away
    native_frames: np.ndarray     # (T,) timeline indices on the native grid (for descriptors)
    home_name: str = ""
    away_name: str = ""
    pitch: tuple[float, float] = (105.0, 68.0)
    extra: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.xy.shape[0])


def load_normalized(game_id: str) -> Match:
    assert_allowed(game_id)
    m = load_match(game_id)
    assert_allowed(m.game_id, m.dataset)
    m, info = normalize_match(m)
    if not info.determined:
        raise ValueError(f"{game_id}: attack direction not determined ({info.reason})")
    return m


def clips_from_match(m: Match, split: str | None, preset: str = PRESET, **overrides) -> list[Clip]:
    """overrides go to extract_preset (e.g. input_s=8, stride_s=8 for the 8 s caption pilot)."""
    assert_allowed(m.game_id, m.dataset)
    w = extract_preset(m, preset, split=split, **overrides)
    if len(w) and w.xy.shape[2] != 22:
        raise ValueError(f"{m.game_id}: expected 22 slots, got {w.xy.shape[2]}")
    jersey = dict(zip(m.players.player_id, m.players.jersey_number))
    k = stride_for(m.fps, w.rate_hz)
    T = w.xy.shape[1]
    meta = m.metadata
    out = []
    for i in range(len(w)):
        pids = [str(p) for p in w.player_ids[i]]
        js = []
        for p in pids:
            j = jersey.get(p)
            js.append(None if j is None or (isinstance(j, float) and np.isnan(j)) else int(j))
        t0 = float(w.t_start[i])
        out.append(Clip(
            clip_id=f"{m.game_id}/p{int(w.period[i])}/{int(round(t0 * 10)):06d}",
            game_id=m.game_id, dataset=m.dataset, split=split, period=int(w.period[i]), t_start=t0,
            rate_hz=w.rate_hz, xy=w.xy[i].astype(float), ball=w.ball[i].astype(float),
            in_play=w.in_play[i].copy(), player_ids=pids, jerseys=js, team=w.team.copy(),
            native_frames=int(w.start_native[i]) + np.arange(T) * k,
            home_name=meta.get("home_team", ""), away_name=meta.get("away_team", ""),
            pitch=(float(meta.get("pitch_length_m", 105.0)), float(meta.get("pitch_width_m", 68.0))),
        ))
    return out


def split_games(split: str) -> list[str]:
    games = splits.view(VIEW)[split]
    for g in games:
        assert_allowed(g)
    return games


def iter_clips(split: str, preset: str = PRESET, with_match: bool = False) -> Iterator:
    """Yield Clip (or (Clip, Match) with with_match) for every usable clip of a split."""
    for g in split_games(split):
        m = load_normalized(g)
        for c in clips_from_match(m, split, preset):
            yield (c, m) if with_match else c


def preset_rate(preset: str = PRESET) -> float:
    return float(preset_params(preset)["rate_hz"])
