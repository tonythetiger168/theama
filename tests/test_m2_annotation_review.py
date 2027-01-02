# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the human-review + calibration loop of the manifest annotator.

Covers stratified sampling, the offline review page (relative media paths,
script-injection-safe embedding), threshold suggestion (ok / insufficient /
overlap), calibration against a sidecar, the thresholds file round trip into
annotate_manifest, absolute-path sidecar matching, and both CLIs.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotate import annotate_manifest, load_thresholds  # noqa: E402
from theama.data.annotation_review import (  # noqa: E402
    calibrate,
    load_annotated_rows,
    select_review_sample,
    suggest_thresholds,
    write_review_page,
)


def _annotated_row(i: int, music: float, text: float, *, caption: str | None = None) -> dict:
    has_bgm = True if music >= 0.55 else (False if music <= 0.25 else None)
    subs = True if text >= 0.4 else (False if text <= 0.1 else None)
    return {
        "video": f"media/v{i}.mp4", "audio": f"media/a{i}.wav",
        "caption": caption or f"clip {i}", "source": f"pexels:{i}",
        "audio_caption": f"Moderate ambient sound {i}.",
        "has_bgm": has_bgm, "music_only": False, "burned_subtitles": subs,
        "annotation": {
            "has_bgm": {"source": "heuristic-v1", "score": {"music": music}},
            "burned_subtitles": {"source": "heuristic-v1", "score": {"text_frames": text}},
        },
    }


def _manifest(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "annotated.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _key(tmp_path: Path, i: int) -> str:
    return str((tmp_path / "media" / f"v{i}.mp4").resolve())


# ---- sampling + page -------------------------------------------------------------


def test_stratified_sample_covers_rare_buckets(tmp_path):
    rows = [_annotated_row(i, 0.0, 0.0) for i in range(90)]          # majority
    rows += [_annotated_row(90 + i, 0.9, 0.0) for i in range(5)]     # music
    rows += [_annotated_row(95 + i, 0.0, 0.9) for i in range(3)]     # subtitles
    rows += [_annotated_row(98 + i, 0.4, 0.0) for i in range(2)]     # unknown bgm
    loaded = load_annotated_rows(_manifest(tmp_path, rows))
    sample = select_review_sample(loaded, n=20, seed=1)
    assert len(sample) == 20
    labels = [(r.label("has_bgm"), r.label("burned_subtitles")) for r in sample]
    assert labels.count((True, False)) == 5 and labels.count((False, True)) == 3
    assert labels.count((None, False)) == 2
    assert sample == select_review_sample(loaded, n=20, seed=1)  # deterministic
    assert len(select_review_sample(loaded[:3], n=50)) == 3
    with pytest.raises(ValueError):
        select_review_sample(loaded, n=0)


def test_review_page_relative_paths_and_safe_embedding(tmp_path):
    rows = [_annotated_row(0, 0.9, 0.0, caption="evil </script><script>alert(1)</script>")]
    loaded = load_annotated_rows(_manifest(tmp_path, rows))
    page = write_review_page(loaded, tmp_path / "review")
    text = page.read_text(encoding="utf-8")
    assert text.count("</script>") == 1  # only the page's own closing tag
    items = json.loads((tmp_path / "review" / "review_items.json").read_text())
    assert items[0]["video_src"] == "../media/v0.mp4"
    assert items[0]["video_key"] == _key(tmp_path, 0)
    assert items[0]["suggested"]["has_bgm"] is True


def _launch_review_browser(browser_type, error_type, *, required):
    try:
        return browser_type.launch()
    except error_type as exc:
        if required:
            raise
        pytest.skip(f"browser unavailable: {exc}")


@pytest.mark.parametrize("required", [False, True])
def test_browser_launch_gate(required):
    class Unavailable(Exception):
        pass

    def fail():
        raise Unavailable("synthetic launch failure")

    expected = Unavailable if required else pytest.skip.Exception
    with pytest.raises(expected):
        _launch_review_browser(SimpleNamespace(launch=fail), Unavailable, required=required)


def test_successful_launch_preserved():
    browser = object()
    assert _launch_review_browser(
        SimpleNamespace(launch=lambda: browser), RuntimeError, required=True
    ) is browser


def test_review_page_runs_in_browser_and_exports_sidecar(tmp_path):
    required = os.environ.get("THEAMA_REQUIRE_BROWSER_TESTS") == "1"
    if required:
        import playwright.sync_api as pw
    else:
        pw = pytest.importorskip("playwright.sync_api")
    rows = [_annotated_row(0, 0.9, 0.0), _annotated_row(1, 0.0, 0.9)]
    loaded = load_annotated_rows(_manifest(tmp_path, rows))
    page_path = write_review_page(loaded, tmp_path / "review")
    with pw.sync_playwright() as p:
        browser = _launch_review_browser(p.chromium, pw.Error, required=required)
        try:
            page = browser.new_page(accept_downloads=True)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(page_path.as_uri())
            page.check("input[name=has_bgm0][value=false]")
            page.fill("#c1 textarea", "Footsteps on gravel. No background music.")
            with page.expect_download() as dl:
                page.click("text=下載 review.jsonl")
            out = tmp_path / "review.jsonl"
            dl.value.save_as(out)
        finally:
            browser.close()
    assert errors == []
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines[0] == {"video": _key(tmp_path, 0), "has_bgm": False, "music_only": False,
                        "burned_subtitles": False, "audio_caption": "Moderate ambient sound 0."}
    assert lines[1]["burned_subtitles"] is True
    assert lines[1]["audio_caption"] == "Footsteps on gravel. No background music."


# ---- thresholds -------------------------------------------------------------------


def test_suggest_thresholds_ok_insufficient_overlap():
    pairs = [(s, False) for s in (0.0, 0.05, 0.1, 0.2, 0.3)] + \
            [(s, True) for s in (0.45, 0.6, 0.7, 0.8, 0.95)]
    ok = suggest_thresholds(pairs)
    assert ok["status"] == "ok" and ok["lo"] == 0.3 and ok["hi"] == 0.45
    assert ok["coverage"] == 1.0
    assert suggest_thresholds(pairs[:7])["status"] == "insufficient"
    mixed = [(0.5, True), (0.5, False)] * 5
    assert suggest_thresholds(mixed)["status"] == "overlap"


def test_load_thresholds_validation(tmp_path):
    assert load_thresholds(None) == {}
    assert load_thresholds({"audio": {"music_lo": 0.2, "music_hi": 0.5}}) == {
        "audio": {"music_lo": 0.2, "music_hi": 0.5}}
    for bad in ({"video": {}}, {"audio": {"tempo": 0.1}}, {"subtitles": {"hi": 2}},
                {"audio": {"music_lo": 0.6, "music_hi": 0.5}}, {"subtitles": {"lo": True}}):
        with pytest.raises(ValueError):
            load_thresholds(bad)
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"subtitles": {"lo": 0.05, "hi": 0.3}}))
    assert load_thresholds(path) == {"subtitles": {"lo": 0.05, "hi": 0.3}}


# ---- calibration ---------------------------------------------------------------------


def _calibration_set(tmp_path: Path):
    # music scores: humans say True above 0.4 — the default hi (0.55) is too strict
    scores = [0.0, 0.05, 0.1, 0.15, 0.2, 0.42, 0.45, 0.5, 0.7, 0.9]
    rows = [_annotated_row(i, s, 0.0 if i % 2 else 0.6) for i, s in enumerate(scores)]
    manifest = _manifest(tmp_path, rows)
    sidecar = {
        _key(tmp_path, i): {"has_bgm": s >= 0.4, "burned_subtitles": i % 2 == 0,
                            "audio_caption": "Edited." if i == 0 else f"Moderate ambient sound {i}."}
        for i, s in enumerate(scores)
    }
    sidecar["/elsewhere/unknown.mp4"] = {"has_bgm": True}
    return manifest, sidecar


def test_calibrate_reports_confusion_and_thresholds(tmp_path):
    manifest, sidecar = _calibration_set(tmp_path)
    report = calibrate(load_annotated_rows(manifest), sidecar)
    assert report["reviewed"] == 10 and report["unmatched_sidecar"] == 1
    bgm = report["fields"]["has_bgm"]
    assert bgm["confusion"]["None->True"] == 3  # 0.42/0.45/0.5 were unknown
    assert bgm["heuristic_accuracy"] == 1.0
    assert bgm["suggestion"]["status"] == "ok" and bgm["suggestion"]["hi"] == 0.42
    assert report["thresholds"]["audio"] == {"music_lo": 0.2, "music_hi": 0.42}
    assert report["fields"]["burned_subtitles"]["suggestion"]["status"] == "ok"
    assert "music_only" in report["fields"] and "suggestion" not in report["fields"]["music_only"]
    assert report["audio_caption_edited"] == 1


def test_thresholds_feed_back_into_annotator(tmp_path):
    """An ambiguous music score becomes True once the calibrated hi applies."""
    from theama.data.annotate import analyze_audio

    sr = 44100
    t = np.arange(sr * 5) / sr
    rng = np.random.default_rng(3)
    chord = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0))
    wave = np.where(t < 2.0, chord, 0.1 * rng.standard_normal(t.size))
    score = analyze_audio(wave, sr).music_score
    assert 0.25 < score < 0.55  # default thresholds: unknown

    (tmp_path / "media").mkdir()
    src = tmp_path / "m.jsonl"
    src.write_text(json.dumps({"video": "media/v0.mp4", "audio": "media/a0.wav",
                               "caption": "c", "source": "pexels:0"}) + "\n")

    def fake_audio(path, sample_rate, seconds):
        return np.stack([wave, wave])

    def no_video(*a, **k):
        raise AssertionError("not requested")

    common = dict(fields=("has_bgm",), decode_audio_fn=fake_audio, decode_video_fn=no_video)
    annotate_manifest(src, tmp_path / "a.jsonl", **common)
    assert json.loads((tmp_path / "a.jsonl").read_text()).get("has_bgm") is None
    report = annotate_manifest(src, tmp_path / "b.jsonl",
                               thresholds={"audio": {"music_lo": 0.1, "music_hi": score - 0.01}},
                               **common)
    row = json.loads((tmp_path / "b.jsonl").read_text())
    assert row["has_bgm"] is True and row["annotation"]["has_bgm"]["calibrated"] is True
    assert report.as_dict()["thresholds"]["audio"]["music_lo"] == 0.1
    # absolute-path sidecar key (as review.html exports) overrides the heuristic
    sidecar = {str((tmp_path / "media" / "v0.mp4").resolve()): {"has_bgm": False}}
    annotate_manifest(src, tmp_path / "c.jsonl", sidecar=sidecar, **common)
    row = json.loads((tmp_path / "c.jsonl").read_text())
    assert row["has_bgm"] is False and row["annotation"]["has_bgm"] == {"source": "sidecar"}


# ---- CLIs ---------------------------------------------------------------------------------


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(name: str, argv: list[str], monkeypatch) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", [name, *argv])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = _script(name).main()
    return rc, out.getvalue()


def test_make_review_sheet_cli(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path, [_annotated_row(i, 0.9 * (i % 2), 0.0) for i in range(6)])
    rc, out = _run("make_review_sheet", ["--manifest", str(manifest), "--out",
                                          str(tmp_path / "rv"), "--n", "4"], monkeypatch)
    assert rc == 0 and json.loads(out)["sampled"] == 4
    assert (tmp_path / "rv" / "review.html").is_file()
    rc, _ = _run("make_review_sheet", ["--manifest", str(tmp_path / "nope.jsonl"),
                                        "--out", str(tmp_path / "rv2")], monkeypatch)
    assert rc == 1


def test_calibrate_annotations_cli(tmp_path, monkeypatch):
    manifest, sidecar = _calibration_set(tmp_path)
    side = tmp_path / "review.jsonl"
    side.write_text("".join(json.dumps({"video": k, **v}) + "\n" for k, v in sidecar.items()))
    thresholds = tmp_path / "t.json"
    rc, out = _run("calibrate_annotations", ["--manifest", str(manifest), "--sidecar", str(side),
                                              "--write-thresholds", str(thresholds)], monkeypatch)
    assert rc == 0 and json.loads(out)["written"] == str(thresholds)
    assert load_thresholds(thresholds)["audio"]["music_hi"] == 0.42
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"video": "/x.mp4", "has_bgm": True}) + "\n")
    rc, _ = _run("calibrate_annotations", ["--manifest", str(manifest), "--sidecar", str(empty)],
                 monkeypatch)
    assert rc == 1
