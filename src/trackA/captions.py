"""Caption labels (percentile thresholds fitted on TRAIN only) and caption text.

Thresholds live in configs/caption_thresholds.json (written by
scripts/trackA/fit_caption_thresholds.py). Labels:

  turnovers_frequent   poss_changes >= p80          turnovers_few   poss_changes <= p20
  end_to_end           half_cross >= p80 and poss_changes >= p60
  sustained_pressure   pressure (larger attacking-third ball share) >= p80, names the team
  tempo_high           speed_mean >= p80            tempo_slow      speed_mean <= p20
  stretched            team_area >= p80             compact         team_area <= p20
  shot                 a shot_at_goal event in the clip (not a percentile; goal mentioned if scored)

Phrasing: a clip that is both end_to_end and turnovers_frequent gets one "back and forth"
phrase instead of the two separate phrases (Gate 2 decision). The audit's strict "back and
forth" rule (poss_changes >= 3 and half_cross >= 3) is only counted, not used as a label.

Captions avoid left/right words, so they stay correct under common.normalize.random_mirror.
Teams are "the home team" / "the away team" (home attacks +x after normalization).
Text is deterministic given (seed, clip_id): random.Random(f"{seed}|{clip_id}").
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS_PATH = REPO_ROOT / "configs" / "caption_thresholds.json"

# label -> (descriptor, op, percentile); end_to_end has two conditions
RULES = {
    "turnovers_frequent": [("poss_changes", ">=", 80)],
    "turnovers_few": [("poss_changes", "<=", 20)],
    "end_to_end": [("half_cross", ">=", 80), ("poss_changes", ">=", 60)],
    "sustained_pressure": [("pressure", ">=", 80)],
    "tempo_high": [("speed_mean", ">=", 80)],
    "tempo_slow": [("speed_mean", "<=", 20)],
    "stretched": [("team_area", ">=", 80)],
    "compact": [("team_area", "<=", 20)],
}
EVENT_LABELS = ("shot",)
LABEL_ORDER = ("shot", "end_to_end", "turnovers_frequent", "turnovers_few", "sustained_pressure",
               "tempo_high", "tempo_slow", "stretched", "compact")

PHRASES = {
    "shot": [
        "There is a shot at goal.", "Someone gets a shot away.", "The move ends in an attempt on goal.",
        "A shot is taken during the passage.", "The clip includes a strike at goal.",
    ],
    "shot_goal": [
        "A shot goes in: it is a goal.", "The passage ends with a goal.", "Someone scores.",
        "A shot finds the net.", "The clip contains a goal.",
    ],
    "end_to_end": [
        "End-to-end play: the ball switches halves more than usual.",
        "Both teams get forward in an open spell.",
        "An open, end-to-end spell with the ball moving between the halves.",
        "Play swings from end to end.",
        "An open passage that moves between the two halves.",
    ],
    "back_and_forth": [                    # end_to_end AND turnovers_frequent (replaces both phrases)
        "It is back and forth: possession keeps changing and the ball moves from end to end.",
        "A back-and-forth spell, with the ball switching hands and halves.",
        "Back and forth: both teams win the ball and attack in turn.",
        "End-to-end, back-and-forth play with frequent turnovers.",
        "The game goes back and forth as possession changes hands and the ball crosses midfield.",
    ],
    "turnovers_frequent": [
        "Possession keeps changing hands.", "Lots of turnovers: neither team keeps the ball for long.",
        "The ball changes hands again and again.", "A scrappy spell with frequent changes of possession.",
        "Both teams keep giving the ball away.",
    ],
    "turnovers_few": [                     # used when poss_changes == 0
        "One team keeps the ball the whole time.", "There are no turnovers in this spell.",
        "Possession stays with the same team.", "A long, uninterrupted spell of possession.",
        "The team on the ball does not lose it.",
    ],
    "turnovers_few_nonzero": [             # used if a refit puts p20 above 0
        "Few turnovers in this spell.", "Possession rarely changes hands.", "The ball is seldom lost.",
        "Mostly one team on the ball, with few turnovers.", "Turnovers are rare here.",
    ],
    "sustained_pressure": [
        "The {team} team keeps the ball in the opponents' final third.",
        "Sustained pressure from the {team} team near the opposition goal.",
        "The {team} team pins its opponents back in their own third.",
        "The {other} team is stuck defending deep while the {team} team attacks.",
        "Play is camped in the {other} team's defensive third.",
    ],
    "tempo_high": [
        "The tempo is high, with players moving quickly.", "A fast, intense passage of play.",
        "Players are running hard throughout.", "High-tempo football with lots of movement.",
        "Everyone is moving at speed.",
    ],
    "tempo_slow": [
        "The tempo is slow, with little running.", "A calm, slow passage of play.",
        "Players move at a walking pace for much of the clip.", "Low intensity: not much movement off the ball.",
        "The game slows down here.",
    ],
    "stretched": [
        "Both teams are stretched out over a large area.", "The teams are spread thin, with big gaps.",
        "A stretched game: the shape of both teams is long and wide.",
        "The players are spread across much of the pitch.", "The teams look open and stretched.",
    ],
    "compact": [
        "Both teams stay compact.", "The teams keep a tight, narrow shape.",
        "Play is congested, with players close together.", "A compact game with little space between the lines.",
        "Both teams squeeze the space around the ball.",
    ],
    "none": [
        "A spell of ordinary open play.", "Normal open play with nothing unusual.",
        "A routine passage of play.", "Unremarkable open play.", "An everyday passage of open play.",
    ],
}


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ok(value, op, thr) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return value >= thr if op == ">=" else value <= thr


def labels_for(desc: dict, thresholds: dict) -> list[str]:
    """Labels of one clip given its descriptors and the fitted thresholds (in LABEL_ORDER)."""
    t = thresholds["labels"]
    out = []
    for lab in LABEL_ORDER:
        if lab == "shot":
            if desc.get("shot"):
                out.append(lab)
            continue
        if all(_ok(desc.get(c["descriptor"]), c["op"], c["value"]) for c in t[lab]["conditions"]):
            out.append(lab)
    return out


def _times(n: int, verb: str, zero: str) -> str:
    if n == 0:
        return zero
    if n == 1:
        return f"{verb} once"
    if n == 2:
        return f"{verb} twice"
    return f"{verb} {n} times"


def facts_sentence(d: dict) -> str:
    """Measured facts, e.g. 'Possession changed 4 times; the ball crossed midfield 3 times.'"""
    pc = int(d["poss_changes"])
    hc = int(d["half_cross"])
    s1 = _times(pc, "Possession changed", "Possession never changed")
    s2 = _times(hc, "the ball crossed midfield", "the ball stayed in one half")
    s3 = (f"Players averaged {d['speed_mean']:.1f} m/s; the ball spent "
          f"{100 * d['att3_home']:.0f}% of the time in the home team's attacking third and "
          f"{100 * d['att3_away']:.0f}% in the away team's.")
    return f"{s1}; {s2}. {s3}"


def phrase_keys(labels: list[str]) -> list[str]:
    """Labels as phrase pools: end_to_end + turnovers_frequent become one 'back_and_forth' phrase."""
    keys = list(labels)
    if "end_to_end" in keys and "turnovers_frequent" in keys:
        keys[keys.index("end_to_end")] = "back_and_forth"
        keys.remove("turnovers_frequent")
    return keys


def caption(desc: dict, labels: list[str], seed: int, clip_id: str, with_facts: bool = True) -> str:
    rng = random.Random(f"{seed}|{clip_id}")
    parts = []
    for lab in phrase_keys(labels):
        if lab == "shot":
            key = "shot_goal" if desc.get("goal") else "shot"
            parts.append(rng.choice(PHRASES[key]))
        elif lab == "turnovers_few":
            key = "turnovers_few" if int(desc["poss_changes"]) == 0 else "turnovers_few_nonzero"
            parts.append(rng.choice(PHRASES[key]))
        elif lab == "sustained_pressure":
            team = desc["pressure_team"]
            other = "away" if team == "home" else "home"
            parts.append(rng.choice(PHRASES[lab]).format(team=team, other=other))
        else:
            parts.append(rng.choice(PHRASES[lab]))
    if not parts:
        parts.append(rng.choice(PHRASES["none"]))
    if with_facts:
        parts.append(facts_sentence(desc))
    text = " ".join(parts)
    return text[0].upper() + text[1:]
