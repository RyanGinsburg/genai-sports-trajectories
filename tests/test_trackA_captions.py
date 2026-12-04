"""Caption text: phrasings, determinism, facts sentence (src/trackA/captions.py).

    .venv/bin/python tests/test_trackA_captions.py
"""

from __future__ import annotations

import re
import sys

from common_fixtures import run
from src.trackA.captions import LABEL_ORDER, PHRASES, caption, facts_sentence, labels_for, load_thresholds, phrase_keys

D = {"poss_changes": 4, "half_cross": 3, "pressure": 0.9, "pressure_team": "away", "speed_mean": 3.0,
     "team_area": 2000.0, "att3_home": 0.05, "att3_away": 0.9, "shot": True, "goal": False}


def test_at_least_five_phrasings_and_no_handedness():
    for key, ph in PHRASES.items():
        assert len(ph) >= 5 and len(set(ph)) == len(ph), key
        for p in ph:
            assert not re.search(r"\b(left|right)\b", p, re.I), p
    for lab in LABEL_ORDER:
        assert lab in PHRASES, lab


def test_facts_sentence():
    assert facts_sentence(D).startswith("Possession changed 4 times; the ball crossed midfield 3 times.")
    d1 = {**D, "poss_changes": 1, "half_cross": 0}
    assert facts_sentence(d1).startswith("Possession changed once; the ball stayed in one half.")
    d0 = {**D, "poss_changes": 0, "half_cross": 2}
    assert facts_sentence(d0).startswith("Possession never changed; the ball crossed midfield twice.")
    assert "3.0 m/s" in facts_sentence(D) and "90% in the away team's" in facts_sentence(D)


def test_labels_and_determinism():
    th = load_thresholds()
    labs = labels_for(D, th)
    assert labs[0] == "shot" and {"turnovers_frequent", "end_to_end", "sustained_pressure", "tempo_high",
                                  "stretched"} <= set(labs) and "turnovers_few" not in labs
    a = caption(D, labs, 0, "clip/x")
    assert a == caption(D, labs, 0, "clip/x")                       # same seed + clip -> same text
    texts = {caption(D, labs, s, "clip/x") for s in range(20)}
    assert len(texts) > 1                                          # phrasing varies with the seed
    assert "away team" in a or "home team" in a
    none = {k: v for k, v in D.items()}
    none.update(poss_changes=1, half_cross=1, pressure=0.3, speed_mean=2.3, team_area=1500.0, shot=False)
    assert labels_for(none, th) == []
    assert caption(none, [], 0, "c").split(". ")[0] + "." in PHRASES["none"]


def test_back_and_forth_wording_only_for_both_labels():
    assert phrase_keys(["shot", "end_to_end", "turnovers_frequent", "tempo_high"]) == ["shot", "back_and_forth", "tempo_high"]
    assert phrase_keys(["end_to_end", "tempo_high"]) == ["end_to_end", "tempo_high"]
    assert phrase_keys(["turnovers_frequent"]) == ["turnovers_frequent"]
    for p in PHRASES["end_to_end"] + PHRASES["turnovers_frequent"]:
        assert "back" not in p.lower(), p                       # the wording is reserved for the combination
    assert all("back" in p.lower() for p in PHRASES["back_and_forth"])
    d = {**D, "shot": False, "pressure": 0.1, "speed_mean": 2.3, "team_area": 1500.0}
    labs = labels_for(d, load_thresholds())
    assert labs == ["end_to_end", "turnovers_frequent"]
    for seed in range(10):
        c = caption(d, labs, seed, "c")
        assert any(c.startswith(p) for p in PHRASES["back_and_forth"]), c
        assert not any(p in c for p in PHRASES["end_to_end"] + PHRASES["turnovers_frequent"]), c


if __name__ == "__main__":
    sys.exit(run([test_at_least_five_phrasings_and_no_handedness, test_facts_sentence, test_labels_and_determinism,
                  test_back_and_forth_wording_only_for_both_labels]))
