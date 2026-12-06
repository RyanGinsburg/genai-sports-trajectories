"""Thin prompt layer for the multi-tag model: natural-language request -> tag values (rule-based).

    from src.trackA.prompt_layer import interpret
    r = interpret("a back-and-forth game, but slow")
    r.speed, r.crossings, r.tag_line(), r.matched

No model call. The tags are the ones the multi-tag retrain trains on (docs/TRACK_A_CAPTION_PLAN.md,
"Multi-tag retrain"): mean player speed (m/s, 0.1 steps) and ball halfway-line crossings in a
20 s clip. The low / medium / high values are the dose-response levels the evaluation tests (20 s
train p10 / p50 / p90 for speed; 0 / 1 / 3 crossings), so the demo only asks for values that were
measured. Style phrases set only what the data supports: 20 s train clips with 3+ crossings
have a median speed of 2.41 m/s (medium), so "back-and-forth" sets crossings only, while
"slow build-up" (0 crossings, speed 1.9) matches 76 train clips. Precedence, highest first:

  1. explicit numbers   "speed 2.7", "2.7 m/s"; "3 crossings", "crosses halfway 3 times"
  2. tempo words        fast / slow / ...          -> speed only
  3. style phrases      back-and-forth / slow build-up / one-sided ...  -> speed and/or crossings
  4. defaults           the medium values (train medians)

A keyword preceded within two words (same clause, no punctuation between) by not / no / without /
never is skipped (and reported).
Every rule that fired is listed in .matched, so the demo can show how the request was read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SPEED = {"low": 1.9, "medium": 2.4, "high": 3.0}
CROSSINGS = {"low": 0, "medium": 1, "high": 3}
SPEED_RANGE = (1.1, 4.0)          # 20 s train tags, min / max
CROSSINGS_RANGE = (0, 6)

# (pattern, speed level or None, crossings level or None, label)
STYLE = [
    (r"back[- ]and[- ]forth|end[- ]to[- ]end|open game|basketball|ping[- ]pong|chaotic|transitions?",
     None, "high", "back-and-forth"),          # real 3+ crossing clips: median speed 2.41, not fast
    (r"slow build[- ]?up|build[- ]?up play|patient|probing|keep(?:s|ing)? the ball|controlled possession|"
     r"possession in (?:their|its|our|the) own half",
     "low", "low", "slow build-up"),
    (r"one[- ]sided|siege|camped|pinned back|park(?:s|ing)? the bus|stays? in one half|in one half",
     None, "low", "one-sided"),
]
TEMPO = [
    (r"fast|quick|high[- ]tempo|frantic|intense|high[- ]intensity|pressing|sprint\w*|rapid", "high", "fast"),
    (r"slow|low[- ]tempo|calm|quiet|walking|sluggish|lethargic|leisurely", "low", "slow"),
    (r"medium[- ]tempo|normal tempo|moderate|average pace", "medium", "medium tempo"),
]
_NEG = re.compile(r"\b(?:not|no|without|never|isn't|wasn't)\b(?:\s+\w+){0,2}\s*$")   # same clause only
_SPEED_NUM = re.compile(r"(?:speed\s*(?:of\s*)?(\d+(?:\.\d+)?))|(?:(\d+(?:\.\d+)?)\s*m/s)")
_CROSS_NUM = re.compile(r"(\d+)\s*(?:halfway\s*)?cross(?:ings|es)?\b|cross(?:es|ing)?\s*(?:the\s*)?halfway(?:\s*line)?\s*"
                        r"(\d+)\s*times?")


@dataclass
class TagRequest:
    text: str
    speed: float = SPEED["medium"]
    crossings: int = CROSSINGS["medium"]
    matched: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def tag_line(self) -> str:
        return f"Tags: speed {self.speed:.1f}, ball halfway crossings {self.crossings:d}\n"


def _hits(pattern: str, text: str) -> tuple[bool, bool]:
    """(matched un-negated, matched only negated)"""
    pos = neg = False
    for m in re.finditer(rf"\b(?:{pattern})\b", text):
        if _NEG.search(text[: m.start()]):
            neg = True
        else:
            pos = True
    return pos, neg and not pos


def interpret(text: str) -> TagRequest:
    t = " ".join(text.lower().split())
    r = TagRequest(text=text)
    speed_src = cross_src = None
    for pat, sp, cr, label in STYLE:
        pos, neg = _hits(pat, t)
        if neg:
            r.skipped.append(f"negated: {label}")
        if pos:
            r.matched.append(f"style: {label}")
            if sp:
                r.speed, speed_src = SPEED[sp], label
            if cr:
                r.crossings, cross_src = CROSSINGS[cr], label
    for pat, sp, label in TEMPO:
        pos, neg = _hits(pat, t)
        if neg:
            r.skipped.append(f"negated: {label}")
        if pos and speed_src not in ("tempo", "number"):
            r.matched.append(f"tempo: {label}")
            r.speed, speed_src = SPEED[sp], "tempo"
    m = _SPEED_NUM.search(t)
    if m:
        v = float(m.group(1) or m.group(2))
        r.speed = round(min(max(v, SPEED_RANGE[0]), SPEED_RANGE[1]), 1)
        r.matched.append(f"number: speed {r.speed:.1f}")
    m = _CROSS_NUM.search(t)
    if m:
        v = int(m.group(1) or m.group(2))
        r.crossings = min(max(v, CROSSINGS_RANGE[0]), CROSSINGS_RANGE[1])
        r.matched.append(f"number: crossings {r.crossings}")
    if not r.matched:
        r.matched.append("defaults (medium)")
    return r
