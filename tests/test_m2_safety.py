# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the two safety gates (adult content + minors).

Policy: docs/adult-content-survey-2026-12.md. ``nsfw`` / ``minor_present``
true is a red line rejected at load; ``--require-safety-flags`` drops or
fails every row not screened false on both flags.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.dataset import AVSample, load_manifest, parse_manifest_row  # noqa: E402
from theama.data.manifest_filter import FilterOptions, filter_manifest  # noqa: E402
from theama.data.safety import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    annotate_safety,
    caption_hits,
    load_sidecar,
    load_thresholds,
    score_to_flag,
    screen_sample,
)


def _row(i=1, caption="a river at dawn", **extra):
    row = {"video": f"v/{i}.mp4", "audio": f"a/{i}.wav", "caption": caption,
           "source": f"pexels:{i}"}
    row.update(extra)
    return json.dumps(row, ensure_ascii=False)


def _manifest(tmp_path, rows, name="m.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def _sample(caption="a river at dawn", **kw):
    return AVSample(Path("v.mp4"), Path("a.wav"), caption, "pexels:1", **kw)


# ---- loader red line ---------------------------------------------------------

@pytest.mark.parametrize("flag", ["nsfw", "minor_present"])
def test_loader_rejects_true_safety_flag_in_both_modes(tmp_path, flag):
    path = _manifest(tmp_path, [_row(1), _row(2, **{flag: True})])
    report = load_manifest(path)
    assert len(report.samples) == 1
    assert [e.kind for e in report.errors] == ["safety_red_line"]
    assert report.summary()["safety"] == {"rejected": 1, "cleared": 0, "unscreened": 1}
    with pytest.raises(ValueError, match="safety red line"):
        load_manifest(path, strict=True)


def test_loader_type_checks_safety_flags(tmp_path):
    with pytest.raises(ValueError, match="JSON boolean"):
        parse_manifest_row(json.loads(_row(nsfw="no")), lineno=1, base_dir=tmp_path)


def test_legacy_summary_has_no_safety_key(tmp_path):
    report = load_manifest(_manifest(tmp_path, [_row(1)]))
    assert "safety" not in report.summary()


def test_cleared_requires_both_flags_false():
    assert _sample(nsfw=False, minor_present=False).safety_cleared
    assert not _sample(nsfw=False).safety_cleared
    assert not _sample().safety_cleared


# ---- filter gate -------------------------------------------------------------

def test_require_safety_drops_unscreened_and_never_down_weights(tmp_path):
    path = _manifest(tmp_path, [
        _row(1, nsfw=False, minor_present=False),
        _row(2, nsfw=False),
        _row(3),
        _row(4, nsfw=False, minor_present=False, burned_subtitles=True),
    ])
    out = tmp_path / "safe.jsonl"
    rep = filter_manifest(path, out, FilterOptions(
        require_safety=True, drop_burned_subtitles=True, down_weight=0.5))
    assert rep.dropped == {"safety_unscreened": 2}
    assert rep.down_weighted == 1
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["source"] for r in rows] == ["pexels:1", "pexels:4"]
    assert all(r["nsfw"] is False and r["minor_present"] is False for r in rows)


# ---- screening ---------------------------------------------------------------

def test_caption_keywords_en_word_boundaries_and_cjk():
    assert caption_hits("Two kids play football")["minor_present"] == ["kids"]
    assert caption_hits("kidney surgery documentary") == {}
    assert caption_hits("Sussex coastline") == {}
    assert "nsfw" in caption_hits("一段色情影片")
    assert "minor_present" in caption_hits("小學生放學")


def test_score_to_flag_fail_closed():
    assert score_to_flag(0.9, 0.2, 0.5) is True
    assert score_to_flag(0.05, 0.2, 0.5) is False
    assert score_to_flag(0.3, 0.2, 0.5) is None
    with pytest.raises(ValueError):
        score_to_flag(1.5, 0.2, 0.5)


def test_keyword_screen_alone_never_clears():
    flags, prov = screen_sample(_sample())
    assert flags == {"nsfw": None, "minor_present": None}
    assert prov["nsfw"] == "unscreened"


def test_any_automatic_true_wins_over_false():
    clf = lambda s: {"nsfw": 0.01, "minor_present": 0.01}  # noqa: E731
    flags, prov = screen_sample(_sample("a girl walks a dog"), classifier=clf)
    assert flags == {"nsfw": False, "minor_present": True}
    assert prov["minor_present"].startswith("caption:")
    # an existing manifest False does not survive a classifier True
    clf_hi = lambda s: {"nsfw": 0.9, "minor_present": 0.0}  # noqa: E731
    flags, _ = screen_sample(_sample(nsfw=False, minor_present=False), classifier=clf_hi)
    assert flags["nsfw"] is True


def test_ambiguous_or_missing_score_stays_unscreened():
    flags, prov = screen_sample(_sample(), classifier=lambda s: {"nsfw": 0.3})
    assert flags == {"nsfw": None, "minor_present": None}
    assert prov["minor_present"] == "classifier:missing"


def test_human_label_is_authoritative():
    human = {"nsfw": False, "minor_present": False, "reviewer": "tony"}
    flags, prov = screen_sample(_sample("a girl walks a dog"), human=human,
                                classifier=lambda s: {"nsfw": 0.9, "minor_present": 0.9})
    assert flags == {"nsfw": False, "minor_present": False}
    assert prov["nsfw"] == "human:tony"


def test_thresholds_may_only_tighten(tmp_path):
    assert load_thresholds(None) == DEFAULT_THRESHOLDS
    assert load_thresholds({"nsfw": {"lo": 0.1, "hi": 0.4}})["nsfw"] == (0.1, 0.4)
    with pytest.raises(ValueError, match="stricter"):
        load_thresholds({"minor_present": {"lo": 0.5, "hi": 0.9}})
    with pytest.raises(ValueError, match="unknown"):
        load_thresholds({"violence": {"lo": 0.1}})


def test_sidecar_validation(tmp_path):
    good = tmp_path / "s.jsonl"
    good.write_text(json.dumps({"source": "pexels:1", "nsfw": False,
                                "minor_present": False, "reviewer": "r"}) + "\n")
    assert load_sidecar(good)["pexels:1"]["reviewer"] == "r"
    bad = tmp_path / "b.jsonl"
    bad.write_text(json.dumps({"source": "pexels:1", "nsfw": None,
                               "minor_present": False, "reviewer": "r"}) + "\n")
    with pytest.raises(ValueError, match="true or false"):
        load_sidecar(bad)
    dup = tmp_path / "d.jsonl"
    dup.write_text(good.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_sidecar(dup)


# ---- end to end --------------------------------------------------------------

def test_annotate_then_gate_end_to_end(tmp_path):
    path = _manifest(tmp_path, [
        _row(1, "a river at dawn"),
        _row(2, "two kids on a beach"),
        _row(3, "city traffic at night"),
        _row(4, "market street", minor_present=True),
    ])
    sidecar = {"pexels:3": {"nsfw": False, "minor_present": False, "reviewer": "r"}}
    clf = lambda s: ({"nsfw": 0.01, "minor_present": 0.01}  # noqa: E731
                     if s.source == "pexels:1" else {"nsfw": 0.3, "minor_present": 0.0})
    out, quar = tmp_path / "out.jsonl", tmp_path / "q.jsonl"
    rep = annotate_safety(path, out, quarantine_path=quar, sidecar=sidecar,
                          classifier=clf, classifier_name="stub")
    assert (rep.rows, rep.cleared, rep.quarantined, rep.unscreened,
            rep.rejected_on_load) == (3, 2, 1, 0, 1)
    assert [json.loads(x)["source"] for x in quar.read_text().splitlines()] == ["pexels:2"]

    # the screened manifest loads cleanly and passes the strict gate
    loaded = load_manifest(out, strict=True)
    assert all(s.safety_cleared for s in loaded.samples)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_av_manifest.py"),
         "--manifest", str(out), "--require-safety-flags"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["safety"] == {"rejected": 0, "cleared": 2, "unscreened": 0}


def test_check_cli_gate_fails_on_unscreened_and_red_line(tmp_path):
    script = str(ROOT / "scripts/check_av_manifest.py")
    unscreened = _manifest(tmp_path, [_row(1)])
    proc = subprocess.run([sys.executable, script, "--manifest", str(unscreened),
                           "--require-safety-flags"], capture_output=True, text=True)
    assert proc.returncode == 1 and "safety gate" in proc.stderr
    # writing a filtered manifest drops the unscreened row instead
    out = tmp_path / "f.jsonl"
    proc = subprocess.run([sys.executable, script, "--manifest", str(unscreened),
                           "--require-safety-flags", "--write-filtered", str(out)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert out.read_text() == ""
    # a red-line row always fails, even without the gate option
    red = _manifest(tmp_path, [_row(1, nsfw=True)], name="red.jsonl")
    proc = subprocess.run([sys.executable, script, "--manifest", str(red)],
                          capture_output=True, text=True)
    assert proc.returncode == 1 and "safety-red-line" in proc.stderr


def test_annotate_cli_with_plugin_classifier(tmp_path, monkeypatch):
    plugin = tmp_path / "stub_safety_plugin.py"
    plugin.write_text(
        "def build():\n"
        "    return lambda s: {'nsfw': 0.0, 'minor_present': 0.0}\n"
    )
    path = _manifest(tmp_path, [_row(1)])
    out = tmp_path / "o.jsonl"
    env = {**__import__("os").environ, "PYTHONPATH": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/annotate_safety.py"), "--manifest", str(path),
         "--out", str(out), "--classifier", "stub_safety_plugin:build",
         "--classifier-name", "stub-v0"],
        capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["cleared"] == 1 and report["provenance"] == {"stub-v0": 2}
    row = json.loads(out.read_text())
    assert row["safety_provenance"]["nsfw"] == "stub-v0:0.000"
