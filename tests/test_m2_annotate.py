# SPDX-License-Identifier: Apache-2.0
"""CPU tests for theama.data.annotate + scripts/annotate_av_manifest.py.

Synthetic signals stand in for licensed clips: sustained chords (music),
gliding-pitch syllable-gated harmonics (speech), white noise (ambience),
noise bursts (impacts), silence; and PIL-rendered frames with/without a
bottom-band subtitle line, a busy checkerboard scene and a mid-frame sign.
Decoders are injected, so no media files or ffmpeg are needed except in the
one end-to-end test that builds real media with ffmpeg (skipped without it).
"""

import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.annotate import (  # noqa: E402
    DETECTOR_VERSION,
    analyze_audio,
    analyze_subtitles,
    annotate_manifest,
    audio_caption_from_analysis,
    load_sidecar,
)
from theama.data.dataset import load_manifest  # noqa: E402
from theama.data.manifest_filter import NO_BGM_MARKER  # noqa: E402

SR = 44100
T = np.arange(SR * 5) / SR
H, W = 240, 432


def _chord() -> np.ndarray:
    x = np.zeros_like(T)
    for i in range(5):
        seg = (T >= i) & (T < i + 1)
        for f in (261.63, 329.63, 392.0):
            f *= 2 ** ((i % 3) * 2 / 12)
            for h in (1, 2, 3):
                x[seg] += 0.1 / h * np.sin(2 * np.pi * f * h * T[seg])
    return x


def _speech() -> np.ndarray:
    f0 = 140 + 40 * np.sin(2 * np.pi * 1.3 * T) + 20 * np.sin(2 * np.pi * 3.1 * T)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = sum(np.sin(h * phase) / h for h in range(1, 15))
    return 0.2 * voiced * np.clip(np.sin(2 * np.pi * 4 * T), 0, None) ** 2


def _noise(seed: int = 0) -> np.ndarray:
    return 0.1 * np.random.default_rng(seed).standard_normal(T.size)


def _impacts() -> np.ndarray:
    rng = np.random.default_rng(1)
    x = 0.01 * rng.standard_normal(T.size)
    for s in (0.5, 1.3, 2.2, 3.0, 4.1):
        i = int(s * SR)
        x[i:i + 400] += 0.8 * rng.standard_normal(400) * np.exp(-np.arange(400) / 80)
    return x


def _stereo(x: np.ndarray) -> np.ndarray:
    return np.stack([x, x]).astype(np.float32)


# ---- audio heuristics -----------------------------------------------------------


def test_music_only_clip():
    a = analyze_audio(_stereo(_chord()), SR)
    assert (a.has_bgm, a.music_only, a.speech) == (True, True, False)
    assert audio_caption_from_analysis(a) == "Moderate music only, no speech."


def test_speech_without_music():
    a = analyze_audio(_stereo(_speech()), SR)
    assert (a.has_bgm, a.music_only, a.speech) == (False, False, True)
    cap = audio_caption_from_analysis(a)
    assert "with speech" in cap and cap.endswith(NO_BGM_MARKER)


def test_speech_over_music():
    a = analyze_audio(_stereo(_chord() + _speech()), SR)
    assert (a.has_bgm, a.music_only, a.speech) == (True, False, True)
    assert "speech and background music" in audio_caption_from_analysis(a)


def test_noise_ambience_and_impacts():
    a = analyze_audio(_noise(), SR)  # mono input accepted
    assert (a.has_bgm, a.music_only) == (False, False)
    assert a.event_rate == 0.0
    assert audio_caption_from_analysis(a) == f"Moderate ambient noise. {NO_BGM_MARKER}"
    b = analyze_audio(_stereo(_impacts()), SR)
    assert b.has_bgm is False and b.event_rate >= 1.0
    assert "several sharp sound events" in audio_caption_from_analysis(b)


def test_silence_and_validation():
    a = analyze_audio(np.zeros((2, SR), dtype=np.float32), SR)
    assert a.silent and audio_caption_from_analysis(a) == f"Near silence. {NO_BGM_MARKER}"
    with pytest.raises(ValueError):
        analyze_audio(np.array([np.nan, 0.0]), SR)
    with pytest.raises(ValueError):
        analyze_audio(np.zeros((0,)), SR)


def test_ambiguous_music_score_is_unknown():
    # music on half the clip, noise on the other half -> between thresholds
    x = np.where(T < 2.0, _chord(), _noise(3))
    a = analyze_audio(_stereo(x), SR)
    assert a.has_bgm is None and a.music_only is None
    assert "music" not in audio_caption_from_analysis(a)
    assert NO_BGM_MARKER not in audio_caption_from_analysis(a)


# ---- subtitle heuristic ---------------------------------------------------------


def _bg(i: int, busy: bool = False) -> np.ndarray:
    rng = np.random.default_rng(i)
    img = np.linspace(40, 160, H)[:, None, None] + np.linspace(0, 60, W)[None, :, None]
    img = img + rng.normal(0, 6, (H, W, 3)) + 10 * i
    if busy:
        checker = ((np.arange(W)[None, :] // 6 + np.arange(H)[:, None] // 6) % 2) * 120
        img = img + checker[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _with_text(frame: np.ndarray, text: str, y_frac: float, stroke: int = 2) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(frame)
    ImageDraw.Draw(im).text((60, int(H * y_frac)), text, font=ImageFont.load_default(size=22),
                            fill=(255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0))
    return np.array(im)


def test_subtitles_detected_and_clean_scenes_not():
    subs = np.stack([_with_text(_bg(i), "I told you we should leave", 0.78) for i in range(10)])
    assert analyze_subtitles(subs).burned_subtitles is True
    assert analyze_subtitles(np.stack([_bg(i) for i in range(10)])).burned_subtitles is False
    busy = np.stack([_bg(i, busy=True) for i in range(10)])
    assert analyze_subtitles(busy).burned_subtitles is False
    sign = np.stack([_with_text(_bg(i), "OPEN 24 HOURS", 0.45, 0) for i in range(10)])
    assert analyze_subtitles(sign).burned_subtitles is False


def test_brief_subtitle_is_unknown_and_validation():
    frames = np.stack([_with_text(_bg(i), "Where?", 0.78) if i < 3 else _bg(i)
                       for i in range(10)])
    assert analyze_subtitles(frames).burned_subtitles is None
    with pytest.raises(ValueError):
        analyze_subtitles(np.zeros((4, 8, 8)))


# ---- manifest annotation ----------------------------------------------------------


def _write(path: Path, rows: list) -> Path:
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def _row(i: int, **extra) -> dict:
    return {"video": f"v{i}.mp4", "audio": f"a{i}.wav", "caption": f"clip {i}",
            "source": f"pexels:{i}", **extra}


AUDIO = {"a0.wav": _chord, "a1.wav": _speech, "a2.wav": _noise, "a3.wav": _speech}
VIDEO_SUBS = {"v1.mp4"}


def _fake_audio(path, sample_rate, seconds):
    return _stereo(AUDIO[Path(path).name]())


def _fake_video(path, fps, seconds):
    if Path(path).name == "v3.mp4":
        raise RuntimeError("corrupt stream")
    sub = Path(path).name in VIDEO_SUBS
    return np.stack([_with_text(_bg(i), "subtitle line here", 0.78) if sub else _bg(i)
                     for i in range(6)])


def test_annotate_manifest_precedence_and_provenance(tmp_path):
    src = _write(tmp_path / "m.jsonl", [
        _row(0),
        _row(1, audio_caption="A man talks over traffic."),  # manual value kept
        _row(2, has_bgm=True),                                  # sidecar overrides
        _row(3),                                                # video decode fails
        "{broken",
        _row(4, source="minimax-h3"),                           # red line: dropped
    ])
    sidecar = _write(tmp_path / "review.jsonl", [{"video": "v2.mp4", "has_bgm": False}])
    out = tmp_path / "annotated.jsonl"
    report = annotate_manifest(src, out, sidecar=load_sidecar(sidecar),
                               decode_audio_fn=_fake_audio, decode_video_fn=_fake_video)
    assert report.rows == 4 and report.invalid == 2 and report.decode_errors == 1
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    r0, r1, r2, r3 = rows
    assert r0["has_bgm"] is True and r0["music_only"] is True
    assert r0["burned_subtitles"] is False
    assert r0["annotation"]["has_bgm"]["source"] == DETECTOR_VERSION
    assert "music" in r0["annotation"]["has_bgm"]["score"]
    assert r1["audio_caption"] == "A man talks over traffic."
    assert r1["annotation"]["audio_caption"] == {"source": "manifest"}
    assert r1["has_bgm"] is False and r1["burned_subtitles"] is True
    assert r2["has_bgm"] is False and r2["annotation"]["has_bgm"] == {"source": "sidecar"}
    assert r3.get("burned_subtitles") is None  # decode failed -> unknown
    assert r3["has_bgm"] is False  # audio analysis still ran
    assert report.filled["burned_subtitles"]["unknown"] == 1
    # output is a valid manifest with the new fields typed correctly
    samples = load_manifest(out, strict=True).samples
    assert [s.has_bgm for s in samples] == [True, False, False, False]


def test_annotate_fields_subset_skips_decoders(tmp_path):
    src = _write(tmp_path / "m.jsonl", [_row(0)])

    def boom(*a, **k):
        raise AssertionError("video decoder must not run")

    report = annotate_manifest(src, tmp_path / "o.jsonl", fields=("has_bgm",),
                               decode_audio_fn=_fake_audio, decode_video_fn=boom)
    assert report.decode_errors == 0
    row = json.loads((tmp_path / "o.jsonl").read_text())
    assert row["has_bgm"] is True and "audio_caption" not in row
    with pytest.raises(ValueError, match="unknown fields"):
        annotate_manifest(src, tmp_path / "o2.jsonl", fields=("mood",),
                          decode_audio_fn=_fake_audio, decode_video_fn=boom)
    with pytest.raises(ValueError, match="in place"):
        annotate_manifest(src, src, decode_audio_fn=_fake_audio, decode_video_fn=boom)


def test_sidecar_validation(tmp_path):
    bad = _write(tmp_path / "s.jsonl", [{"video": "v0.mp4", "has_bgm": "yes"}])
    with pytest.raises(ValueError, match="has_bgm"):
        load_sidecar(bad)
    with pytest.raises(ValueError, match="video"):
        load_sidecar(_write(tmp_path / "s2.jsonl", [{"has_bgm": True}]))


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "annotate_av_manifest", ROOT / "scripts" / "annotate_av_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="needs ffmpeg")
def test_cli_end_to_end_with_real_media(tmp_path, monkeypatch):
    """Real ffmpeg decode path: a sine-chord WAV and a plain lavfi test video."""
    import soundfile as sf

    sf.write(tmp_path / "a0.wav", _stereo(_chord()).T, SR)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
         "color=c=gray:s=432x240:d=5:r=24", "-pix_fmt", "yuv420p", str(tmp_path / "v0.mp4")],
        check=True,
    )
    src = _write(tmp_path / "m.jsonl", [_row(0)])
    out = tmp_path / "out" / "annotated.jsonl"
    monkeypatch.setattr(sys, "argv", ["x", "--manifest", str(src), "--out", str(out)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        rc = _load_script().main()
    assert rc == 0
    summary = json.loads(buf.getvalue())
    assert summary["rows"] == 1 and summary["decode_errors"] == 0
    sample = load_manifest(out, strict=True).samples[0]
    assert sample.has_bgm is True and sample.burned_subtitles is False
    assert sample.video_path == (tmp_path / "v0.mp4").resolve()  # relocated


def test_cli_missing_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--manifest", str(tmp_path / "nope.jsonl"),
                                      "--out", str(tmp_path / "o.jsonl")])
    with contextlib.redirect_stderr(io.StringIO()):
        assert _load_script().main() == 1
