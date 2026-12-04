"""Viewer JSON export (src/trackA/viewer_json.py) and viewer/index.html self-containment.

    .venv/bin/python tests/test_trackA_viewer.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from common_fixtures import REPO_ROOT, run
from src.trackA.clips import clips_from_match, load_normalized
from src.trackA.viewer_json import clip_to_viewer, write


def test_export_schema_and_values():
    c = clips_from_match(load_normalized("idsse_DFL-MAT-J03WMX"), "test")[0]
    d = clip_to_viewer(c, caption="test caption")
    with tempfile.TemporaryDirectory() as td:
        p = write(d, Path(td))
        back = json.loads(p.read_text())
    assert back["schema"] == 1 and back["source"] == "real" and back["caption"] == "test caption"
    assert back["pitch"] == {"length": 105.0, "width": 68.0} and back["rate_hz"] == 2.5
    assert len(back["slots"]) == 22 and len(back["frames"]) == 50
    assert [s["team"] for s in back["slots"]] == ["home"] * 11 + ["away"] * 11
    assert [s["jersey"] for s in back["slots"]] == c.jerseys
    f = back["frames"][7]
    assert abs(f["t"] - (c.t_start + 7 / 2.5)) < 1e-6
    assert np.allclose(np.array(f["p"]), c.xy[7], atol=0.005) and np.allclose(f["b"], c.ball[7], atol=0.005)
    assert back["teams"]["home"]["name"] == "1. FC Köln"


def test_viewer_is_self_contained():
    html = (REPO_ROOT / "viewer" / "index.html").read_text()
    assert not re.search(r"<script[^>]+src=", html) and not re.search(r"<link[^>]+href=", html)
    assert "http://" not in html and "https://" not in html
    for needed in ("type=\"file\"", "id=\"scrub\"", "id=\"speed\"", "id=\"caption\"", "id=\"clock\"", "jersey"):
        assert needed in html, needed


if __name__ == "__main__":
    sys.exit(run([test_export_schema_and_values, test_viewer_is_self_contained]))
