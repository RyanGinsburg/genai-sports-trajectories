"""Demo page builder (scripts/trackA/build_demo.py + viewer/demo_template.html), no network.

Needs the existing samples (delta-full, multitag-final) and their reports, all git-ignored.

    .venv/bin/python tests/test_trackA_demo.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys

from common_fixtures import REPO_ROOT, need_files, run
from test_trackA_river_scripts import no_network

TPL = REPO_ROOT / "viewer" / "demo_template.html"
TMP = REPO_ROOT / "data" / "processed" / "_test_demo"
SAMPLES = [REPO_ROOT / "data/processed/river/samples" / f for f in
           ("delta-full/samples.jsonl", "multitag-final/samples.jsonl", "multitag-final/multitag_report.json")]


def _load():
    spec = importlib.util.spec_from_file_location("build_demo", REPO_ROOT / "scripts" / "trackA" / "build_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _embedded(html: str) -> dict:
    m = re.search(r"const DEMO = (\{.*?\});\n", html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_template_has_no_data():
    t = TPL.read_text(encoding="utf-8")
    assert t.count("/*__DEMO_DATA__*/null") == 1
    assert "idsse_DFL" not in t and "http://" not in t and "https://" not in t
    assert "CC BY 4.0" in t and "doi:10.1038/s41597-025-04505-y" in t      # attribution footer


def test_build_page():
    need_files(*SAMPLES, how="needs the model samples from River (paid inference, see docs/WRITEUP.md)")
    bd = _load()
    try:
        with no_network():
            assert bd.main(["--out", str(TMP / "index.html")]) == 0
        html = (TMP / "index.html").read_text(encoding="utf-8")
        assert "/*__DEMO_DATA__*/" not in html and html.count("</script>") == 1
        d = _embedded(html)
        assert d["match"] == "idsse_DFL-MAT-J03WMX"
        c, s, x = d["continue"], d["speed"], d["crossings"]
        # fixed clip rules
        assert c["clip_id"] == "idsse_DFL-MAT-J03WMX/p1/000200" and c["test_position"] == 1 and not c["skipped"]
        assert s["clip_id"] == "idsse_DFL-MAT-J03WMX/p1/000600" and not s["skipped"]
        assert c["model"] == "delta-full-final-inf" and s["model"] == "multitag-final-inf"
        # continuation: 20 real + 30 generated frames; real panel unchanged in the observed part
        real, gen = c["panels"]
        assert len(real["frames"]) == len(gen["frames"]) == 50 and gen["extra"]["generated_from_frame"] == 20
        assert real["frames"][:20] == gen["frames"][:20] and real["frames"][20:] != gen["frames"][20:]
        assert round(c["table"]["model"]["12s"]["ade"], 2) == 11.57 and round(c["table"]["stand_still"]["12s"]["ade"], 2) == 10.46
        # speed: three levels, no observed frames, aggregate equals the scorer's
        assert [p["requested"] for p in s["panels"]] == [1.9, 2.4, 3.0]
        assert all(p["doc"]["extra"]["generated_from_frame"] == 0 for p in s["panels"])
        rep = json.loads((REPO_ROOT / "data/processed/river/samples/multitag-final/multitag_report.json").read_text())
        for a in s["aggregate"]:
            lv = rep["tags"]["speed"]["dose"]["by_level"][f"{a['requested']:g}"]
            assert a["n"] == lv["n"] and abs(a["mean_generated"] - lv["mean_generated"]) < 1e-9
            assert a["ci95"][0] < a["mean_generated"] < a["ci95"][1] and a["n_clips"] == s["n_dose_clips"]
        assert [round(a["mean_generated"], 2) for a in s["aggregate"]] == [1.94, 2.26, 2.54]
        assert [round(p["measured"], 2) for p in s["panels"]] == [2.08, 3.15, 3.16]
        assert round(s["stats"]["slope"], 2) == 0.55 and s["stats"]["pass"]
        assert round(x["slope"], 2) == -0.06 and not x["pass"] and not x["retrain_pass"]
        assert sum(x["generated_counts"].values()) == rep["n_valid"]
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


def test_refuses_output_outside_data():
    bd = _load()
    try:
        bd.main(["--out", str(REPO_ROOT / "viewer" / "demo.html")])
    except SystemExit as e:
        assert "data/" in str(e)
    else:
        raise AssertionError("wrote tracking data outside data/")
    assert not (REPO_ROOT / "viewer" / "demo.html").exists()


def test_publish_refuses_non_idsse():
    bd = _load()
    assert bd.non_idsse({"match": "idsse_A", "continue": {"clip_id": "idsse_A/p1/0", "panels": [{"game_id": "idsse_A"}]}}) == []
    assert bd.non_idsse({"speed": {"panels": [{"clip_id": "metrica_sample_game_1/p1/0"}]}}) == ["metrica_sample_game_1/p1/0"]
    assert bd.non_idsse([{"game_id": "wcsf_groningen_match1"}]) == ["wcsf_groningen_match1"]
    try:
        bd.main(["--publish", "--out", str(TMP / "x.html")])
    except SystemExit as e:
        assert e.code == 2                                     # argparse: not allowed together
    else:
        raise AssertionError("--publish with --out accepted")


def test_published_page_matches_build():
    """docs/demo/index.html (committed) holds IDSSE data only and the same data as a fresh build."""
    need_files(*SAMPLES, how="needs the model samples from River (paid inference, see docs/WRITEUP.md)")
    pub = (REPO_ROOT / "docs" / "demo" / "index.html")
    assert pub.exists(), "run scripts/trackA/build_demo.py --publish"
    d = _embedded(pub.read_text(encoding="utf-8"))
    assert _load().non_idsse(d) == [] and d["match"].startswith("idsse_")
    bd = _load()
    try:
        with no_network():
            assert bd.main(["--out", str(TMP / "index.html")]) == 0
        assert _embedded((TMP / "index.html").read_text(encoding="utf-8")) == d, "docs/demo is stale: rebuild with --publish"
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


CASES = ["a slow game", "a fast, frantic match", "frantic", "medium tempo please", "medium", "a calm, quiet spell",
         "A back-and-forth game", "not a fast game", "not slow, a fast back-and-forth game", "slow build-up from the back",
         "patient possession play", "end-to-end football", "speed 2.7 with 3 crossings", "high-tempo pressing", ""]


def test_tempo_only_rules():
    bd = _load()
    r = bd.tempo_request("A back-and-forth game")
    assert r["speed"] == 2.4 and r["matched"] is None and r["unsupported"] == ["back-and-forth"]
    assert bd.tempo_request("frantic")["speed"] == 3.0 and bd.tempo_request("a slow game")["speed"] == 1.9
    r = bd.tempo_request("not a fast game")
    assert r["speed"] == 2.4 and r["negated"] == ["fast"]
    r = bd.tempo_request("patient possession play")       # style phrase: reported, not mapped
    assert r["speed"] == 2.4 and r["unsupported"] == ["slow build-up"]
    assert bd.tempo_request("speed 2.7 with 3 crossings")["numbers_ignored"]


def test_tempo_js_matches_python():
    """The page's JS (hits + tempoRequest) gives the same result as tempo_request() for every case."""
    node = shutil.which("node")
    if not node:
        print("  (node not installed: JS parity skipped)")
        return
    bd = _load()
    t = TPL.read_text(encoding="utf-8")
    js = t[t.index("function hits("):t.index("function ask(")]
    prog = (f"const DEMO = {{rules: {json.dumps(bd.tempo_rules())}}};\n{js}\n"
            f"console.log(JSON.stringify({json.dumps(CASES)}.map(tempoRequest)));")
    out = subprocess.run([node, "-e", prog], capture_output=True, text=True, check=True).stdout
    got = json.loads(out)
    for text, g in zip(CASES, got):
        assert g == bd.tempo_request(text), (text, g, bd.tempo_request(text))


if __name__ == "__main__":
    sys.exit(run([test_template_has_no_data, test_build_page, test_refuses_output_outside_data,
                  test_publish_refuses_non_idsse, test_published_page_matches_build, test_tempo_only_rules,
                  test_tempo_js_matches_python]))
