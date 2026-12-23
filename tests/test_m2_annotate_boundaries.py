# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.data.annotate (P0-3 manifest annotation heuristics).

test_m2_annotate.py covers the calibrated happy paths: music / speech /
noise / silence classification on synthetic signals, subtitle detection on
PIL frames, precedence + provenance, sidecar validation, CLI end-to-end.
This file pins the boundaries the base suite leaves unpinned — every
expectation below was probed against the real module before being written
down (quirks are pinned as observed values, not endorsed):

* module face: no ``__all__``; DETECTOR_VERSION / FIELDS / _AUDIO_FIELDS /
  _LOUD_THRESHOLDS exact values; signatures of all six public/private
  entry points (future-annotations stringified).
* load_thresholds: exact error texts for every rejection branch (non-dict,
  unknown section, non-dict section, unknown key, bool / non-finite /
  out-of-range bounds, lo >= hi for both sections); int bounds are coerced
  to float; 0 and 1 are accepted; partial sections pass through with only
  the given keys; a JSON path loads; a missing path is a bare
  FileNotFoundError.
* AudioAnalysis / SubtitleAnalysis dataclasses: field order, stringified
  annotations, mutable (not frozen), music_score is a read-only property
  mirroring music_fraction.
* analyze_audio: exact rejection texts (empty / non-finite / 3-D / bad
  sample rate); the silence short-circuit row; strict-< loudness band
  boundaries (just below/above each 0.03 / 0.6 cut); float sample rates are
  int()-coerced; stereo is channel-averaged *before* the silence gate;
  music lo/hi threshold overrides (inclusive cuts, partial override,
  unrelated sections ignored).
* audio_caption_from_analysis: every template branch verbatim, including
  the event-rate >= 0.5 cut and silence precedence over all other flags.
* analyze_subtitles: exact shape-rejection texts; the 32x32 spatial
  minimum is inclusive; inclusive fraction cuts (0.1 -> False, 0.4 ->
  True); threshold overrides; uint8 frames accepted.
* AnnotationReport: default as_dict golden; per-instance fresh dicts
  (thresholds, filled, and each nested per-field counter).
* load_sidecar: alias keys (raw / basename / resolved absolute) all map to
  the *same* entry object; audio_caption is stripped; unknown keys are
  dropped; the basename alias is computed from the *unstripped* video
  string (trailing-whitespace quirk pinned); every rejection text with its
  1-based line number; bad JSON is a bare JSONDecodeError; an entry with
  no recognized fields still gets its aliases.
* _sidecar_get: lookup order str(path) -> resolved -> basename; miss -> None.
* annotate_manifest: in-place refusal (resolve-equal spellings included)
  fires before field validation; unknown-fields text; fields=() skips
  decoders entirely and still emits ``annotation: {}``; heuristic score
  dict shape + DETECTOR_VERSION provenance; manifest value beats heuristic
  and suppresses the decoder; decode failures count once per stream per
  row, note via progress, and leave fields absent; sidecar beats manifest;
  ``calibrated: true`` only on heuristic entries under thresholds; invalid
  manifest rows are counted, not fatal.

All CPU: numpy + stdlib only, injected decoders — no GPU, no ffmpeg, no
network, no model weights.
"""

import dataclasses
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from theama.data import annotate as A  # noqa: E402

SR = 8000


def _tone(seconds=2.0, freq=220.0, amp=0.2):
    t = np.arange(int(SR * seconds)) / SR
    return amp * np.sin(2 * np.pi * freq * t)


def _mixed_windows():
    """16 x 0.25 s windows alternating tonal / noise -> music_fraction 0.5."""
    win = int(SR * 0.25)
    parts = []
    for i in range(16):
        if i % 2 == 0:
            parts.append(0.2 * np.sin(2 * np.pi * 220 * np.arange(win) / SR))
        else:
            parts.append(np.random.default_rng(i).normal(0, 0.1, win))
    return np.concatenate(parts)


def _subtitle_frames(subtitled, n=10, h=64, w=64):
    frames = np.zeros((n, h, w))
    for i in range(subtitled):
        frames[i, 50:62:2, 8:56] = 255.0
    return frames


def _audio_analysis(**kw):
    base = dict(has_bgm=False, music_only=False, speech=False, event_rate=0.0,
                silent=False, loudness="Moderate", rms=0.1)
    base.update(kw)
    return A.AudioAnalysis(**base)


def _write_manifest(path: Path, rows) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _row(name, **extra):
    row = {"video": name, "audio": name, "caption": "c", "source": "user"}
    row.update(extra)
    return row


# ---- module face ------------------------------------------------------------


def test_module_has_no___all__():
    assert not hasattr(A, "__all__")


def test_constants_exact():
    assert A.DETECTOR_VERSION == "heuristic-v1"
    assert A.FIELDS == ("audio_caption", "has_bgm", "music_only", "burned_subtitles")
    assert type(A.FIELDS) is tuple
    assert A._AUDIO_FIELDS == ("audio_caption", "has_bgm", "music_only")
    assert A._LOUD_THRESHOLDS == ((0.03, "Quiet"), (0.6, "Moderate"))


@pytest.mark.parametrize(
    "fn,expected",
    [
        (A.analyze_audio, "(waveform: 'np.ndarray', sr: 'int', thresholds: 'dict | None' = None) -> 'AudioAnalysis'"),
        (A.analyze_subtitles, "(frames: 'np.ndarray', thresholds: 'dict | None' = None) -> 'SubtitleAnalysis'"),
        (A.load_thresholds, "(obj) -> 'dict'"),
        (A.load_sidecar, "(path: 'str | Path') -> 'dict'"),
        (A._sidecar_get, "(sidecar: 'dict', video_path: 'Path')"),
    ],
)
def test_signatures(fn, expected):
    assert str(inspect.signature(fn)) == expected


def test_annotate_manifest_signature_defaults():
    sig = inspect.signature(A.annotate_manifest)
    params = sig.parameters
    assert params["fields"].default == A.FIELDS
    assert params["seconds"].default == 5.0
    assert params["sample_rate"].default == 44100
    assert params["fps"].default == 24
    assert params["sidecar"].default is None
    assert params["thresholds"].default is None
    assert params["progress"].default is None
    assert params["decode_audio_fn"].default.__name__ == "decode_audio"
    assert params["decode_video_fn"].default.__name__ == "decode_video"
    assert params["sidecar"].kind is inspect.Parameter.KEYWORD_ONLY


# ---- load_thresholds ---------------------------------------------------------


def test_thresholds_none_is_empty_dict():
    assert A.load_thresholds(None) == {}


def test_thresholds_non_dict_rejected():
    with pytest.raises(ValueError, match="^thresholds must be a dict or a JSON path$"):
        A.load_thresholds(123)


def test_thresholds_unknown_section():
    with pytest.raises(ValueError, match="^unknown thresholds section: 'bogus'$"):
        A.load_thresholds({"bogus": {}})


def test_thresholds_section_not_object():
    with pytest.raises(ValueError, match="^thresholds section 'audio' must be an object$"):
        A.load_thresholds({"audio": [0.1]})


def test_thresholds_unknown_key():
    with pytest.raises(ValueError, match="^unknown 'audio' threshold: 'bogus'$"):
        A.load_thresholds({"audio": {"bogus": 0.5}})


@pytest.mark.parametrize("bound", [True, float("nan"), float("inf"), 1.5, -0.1])
def test_thresholds_bound_range(bound):
    with pytest.raises(ValueError, match=r"^audio\.music_lo must be a number in \[0, 1\]$"):
        A.load_thresholds({"audio": {"music_lo": bound}})


@pytest.mark.parametrize(
    "section,keys",
    [
        ("audio", ("music_lo", "music_hi")),
        ("subtitles", ("lo", "hi")),
    ],
)
def test_thresholds_lo_must_be_smaller(section, keys):
    lo, hi = keys
    with pytest.raises(ValueError, match=f"^{section}: {lo} must be smaller than {hi}$"):
        A.load_thresholds({section: {lo: 0.5, hi: 0.5}})
    with pytest.raises(ValueError, match=f"^{section}: {lo} must be smaller than {hi}$"):
        A.load_thresholds({section: {lo: 0.6, hi: 0.5}})


def test_thresholds_int_coerced_to_float_and_extremes_ok():
    out = A.load_thresholds({"audio": {"music_lo": 0, "music_hi": 1}})
    assert out == {"audio": {"music_lo": 0.0, "music_hi": 1.0}}
    assert type(out["audio"]["music_lo"]) is float
    assert type(out["audio"]["music_hi"]) is float


def test_thresholds_partial_sections_pass_through():
    out = A.load_thresholds({"audio": {"music_lo": 0.2}, "subtitles": {"hi": 1}})
    assert out == {"audio": {"music_lo": 0.2}, "subtitles": {"hi": 1.0}}


def test_thresholds_from_json_path(tmp_path):
    p = tmp_path / "th.json"
    p.write_text(json.dumps({"subtitles": {"lo": 0.05}}), encoding="utf-8")
    assert A.load_thresholds(p) == {"subtitles": {"lo": 0.05}}


def test_thresholds_missing_path_is_file_not_found():
    with pytest.raises(FileNotFoundError):
        A.load_thresholds("/nonexistent/thresholds.json")


# ---- AudioAnalysis dataclass -------------------------------------------------


def test_audio_analysis_dataclass_shape():
    assert dataclasses.is_dataclass(A.AudioAnalysis)
    fields = dataclasses.fields(A.AudioAnalysis)
    assert [f.name for f in fields] == [
        "has_bgm", "music_only", "speech", "event_rate", "silent",
        "loudness", "rms", "music_fraction", "speech_mod_ratio",
        "voice_band_share",
    ]
    # future-annotations quirk: types are stored as strings
    assert fields[0].type == "bool | None"
    assert fields[7].type == "float"


def test_audio_analysis_defaults_and_mutability():
    a = _audio_analysis()
    assert (a.music_fraction, a.speech_mod_ratio, a.voice_band_share) == (0.0, 0.0, 0.0)
    a.rms = 1.0  # not frozen
    assert a.rms == 1.0


def test_music_score_is_read_only_property():
    a = _audio_analysis(music_fraction=0.42)
    assert a.music_score == 0.42
    assert "music_score" not in {f.name for f in dataclasses.fields(a)}
    with pytest.raises(AttributeError):
        a.music_score = 0.5


def test_subtitle_analysis_dataclass_shape():
    fields = dataclasses.fields(A.SubtitleAnalysis)
    assert [f.name for f in fields] == ["burned_subtitles", "subtitle_frame_fraction"]
    s = A.SubtitleAnalysis(True, 0.5)
    s.subtitle_frame_fraction = 0.1  # not frozen
    assert s.subtitle_frame_fraction == 0.1


# ---- analyze_audio -----------------------------------------------------------


def test_analyze_audio_empty_rejected():
    with pytest.raises(ValueError, match="^audio waveform is empty$"):
        A.analyze_audio(np.array([]), SR)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_analyze_audio_non_finite_rejected(bad):
    with pytest.raises(ValueError, match="^audio waveform has non-finite samples$"):
        A.analyze_audio(np.array([0.1, bad]), SR)


def test_analyze_audio_3d_rejected():
    with pytest.raises(ValueError, match=r"^audio must be \(N,\) or \(C, N\), got shape \(2, 3, 4\)$"):
        A.analyze_audio(np.zeros((2, 3, 4)), SR)


@pytest.mark.parametrize("sr", [0, -5])
def test_analyze_audio_bad_sample_rate(sr):
    with pytest.raises(ValueError, match=f"^bad sample rate: {sr}$"):
        A.analyze_audio(np.zeros(100), sr)


def test_analyze_audio_silence_short_circuit():
    r = A.analyze_audio(np.zeros(SR), SR)
    assert r.silent is True
    assert r.has_bgm is False and r.music_only is False and r.speech is False
    assert r.event_rate == 0.0 and r.loudness == "Quiet" and r.rms == 0.0


@pytest.mark.parametrize(
    "amp,word",
    [(0.0299, "Quiet"), (0.0301, "Moderate"), (0.5999, "Moderate"), (0.6001, "Loud"), (1.0, "Loud")],
)
def test_loudness_strict_less_than_bands(amp, word):
    # strict `<` against each band's upper bound (float-knife-edge amps avoided)
    r = A.analyze_audio(np.full(SR, amp), SR)
    assert r.loudness == word


def test_analyze_audio_float_sample_rate_coerced():
    r = A.analyze_audio(np.zeros(100), 44100.9)
    assert r.silent is True


def test_analyze_audio_stereo_averaged_before_silence_gate():
    left = np.full(SR, 0.1)
    right = np.full(SR, -0.1)
    r = A.analyze_audio(np.stack([left, right]), SR)
    assert r.silent is True and r.rms == 0.0


def test_analyze_audio_ambiguous_music_score_defaults():
    r = A.analyze_audio(_mixed_windows(), SR)
    assert r.music_fraction == pytest.approx(0.5)
    assert r.has_bgm is None and r.music_only is None


@pytest.mark.parametrize(
    "thresholds,expected_bgm",
    [
        ({"audio": {"music_lo": 0.2, "music_hi": 0.45}}, True),   # 0.5 >= hi
        ({"audio": {"music_lo": 0.55}}, False),                   # 0.5 <= lo
        ({"audio": {"music_lo": 0.5}}, False),                    # inclusive lo cut
        ({"subtitles": {"lo": 0.1, "hi": 0.2}}, None),            # unrelated section ignored
    ],
)
def test_analyze_audio_threshold_overrides(thresholds, expected_bgm):
    r = A.analyze_audio(_mixed_windows(), SR, thresholds)
    assert r.has_bgm is expected_bgm


def test_internal_helpers_degenerate_inputs():
    # envelope shorter than one hop falls back to a single RMS value
    env = A._envelope(np.array([0.5, -0.25, 0.125]), 100, 10)
    assert env.shape == (1,)
    assert env[0] == pytest.approx(float(np.sqrt(np.mean(np.array([0.5, -0.25, 0.125]) ** 2))))
    # constant detrended envelope -> zero band share
    assert A._band_share(np.ones(50), 50.0, 2.0, 8.0) == 0.0
    # zero / band-less frames -> zero chroma share
    assert A._chroma_top3_share(np.zeros(2048), SR) == 0.0
    assert A._chroma_top3_share(np.zeros(8), 4) == 0.0


# ---- audio_caption_from_analysis --------------------------------------------


def test_caption_silence_beats_everything():
    a = _audio_analysis(silent=True, loudness="Quiet", has_bgm=True, speech=True, event_rate=9.0)
    assert A.audio_caption_from_analysis(a) == "Near silence. No background music."


def test_caption_bgm_with_and_without_speech():
    assert A.audio_caption_from_analysis(
        _audio_analysis(has_bgm=True, speech=True, loudness="Loud")
    ) == "Loud audio with speech and background music."
    assert A.audio_caption_from_analysis(
        _audio_analysis(has_bgm=True, loudness="Quiet")
    ) == "Quiet music only, no speech."


@pytest.mark.parametrize("speech,tail", [(True, " with speech."), (False, ".")])
def test_caption_ambiguous_music(speech, tail):
    a = _audio_analysis(has_bgm=None, music_only=None, speech=speech)
    assert A.audio_caption_from_analysis(a) == f"Moderate mixed audio; tonal content unclear{tail}"


def test_caption_speech_no_bgm():
    assert A.audio_caption_from_analysis(
        _audio_analysis(speech=True)
    ) == "Moderate audio with speech. No background music."


@pytest.mark.parametrize(
    "rate,expected",
    [
        (0.5, "Moderate audio with several sharp sound events. No background music."),
        (0.49, "Moderate ambient noise. No background music."),
    ],
)
def test_caption_event_rate_cut(rate, expected):
    assert A.audio_caption_from_analysis(_audio_analysis(event_rate=rate)) == expected


# ---- analyze_subtitles -------------------------------------------------------


@pytest.mark.parametrize(
    "frames,shape",
    [
        (np.zeros((2, 40, 40, 2)), "(2, 40, 40, 2)"),
        (np.zeros((40, 40)), "(40, 40)"),
        (np.zeros((40,)), "(40,)"),
    ],
)
def test_subtitles_bad_shape_rejected(frames, shape):
    with pytest.raises(
        ValueError, match=rf"^frames must be \(N,H,W\) or \(N,H,W,3\), got {re_escape(shape)}$"
    ):
        A.analyze_subtitles(frames)


def re_escape(text):
    return text.replace("(", r"\(").replace(")", r"\)").replace(",", r"\,")


@pytest.mark.parametrize(
    "frames,shape",
    [
        (np.zeros((0, 40, 40)), "(0, 40, 40)"),
        (np.zeros((2, 31, 40)), "(2, 31, 40)"),
        (np.zeros((2, 40, 31)), "(2, 40, 31)"),
    ],
)
def test_subtitles_too_small_rejected(frames, shape):
    with pytest.raises(
        ValueError, match=rf"^frames too small for the subtitle heuristic: {re_escape(shape)}$"
    ):
        A.analyze_subtitles(frames)


def test_subtitles_minimum_size_is_inclusive():
    r = A.analyze_subtitles(np.zeros((1, 32, 32)))
    assert r == A.SubtitleAnalysis(False, 0.0)


def test_subtitles_single_channel_4d_accepted():
    r = A.analyze_subtitles(np.zeros((2, 40, 40, 1)))
    assert r == A.SubtitleAnalysis(False, 0.0)


@pytest.mark.parametrize(
    "subtitled,expected,frac",
    [(0, False, 0.0), (1, False, 0.1), (2, None, 0.2), (4, True, 0.4), (10, True, 1.0)],
)
def test_subtitles_fraction_inclusive_cuts(subtitled, expected, frac):
    r = A.analyze_subtitles(_subtitle_frames(subtitled))
    assert r.burned_subtitles is expected
    assert r.subtitle_frame_fraction == pytest.approx(frac)


@pytest.mark.parametrize(
    "thresholds,expected",
    [
        ({"subtitles": {"lo": 0.2, "hi": 0.9}}, False),  # 0.2 <= lo
        ({"subtitles": {"hi": 0.2}}, True),              # 0.2 >= hi
        ({"subtitles": {}}, None),
        ({"audio": {"music_lo": 0.1, "music_hi": 0.2}}, None),  # unrelated section
    ],
)
def test_subtitles_threshold_overrides(thresholds, expected):
    r = A.analyze_subtitles(_subtitle_frames(2), thresholds)
    assert r.burned_subtitles is expected


def test_subtitles_uint8_frames_accepted():
    r = A.analyze_subtitles(_subtitle_frames(4).astype(np.uint8))
    assert r.burned_subtitles is True
    assert r.subtitle_frame_fraction == pytest.approx(0.4)


# ---- AnnotationReport --------------------------------------------------------


def test_annotation_report_default_as_dict_golden():
    empty = {"sidecar": 0, "manifest": 0, "heuristic": 0, "unknown": 0}
    assert A.AnnotationReport().as_dict() == {
        "rows": 0,
        "invalid": 0,
        "decode_errors": 0,
        "thresholds": {},
        "filled": {f: dict(empty) for f in A.FIELDS},
    }


def test_annotation_report_fresh_dicts_per_instance():
    r1, r2 = A.AnnotationReport(), A.AnnotationReport()
    assert r1.thresholds is not r2.thresholds
    assert r1.filled is not r2.filled
    assert r1.filled["has_bgm"] is not r2.filled["has_bgm"]
    r1.filled["has_bgm"]["sidecar"] = 9
    assert r2.filled["has_bgm"]["sidecar"] == 0


# ---- load_sidecar ------------------------------------------------------------


def test_sidecar_alias_keys_share_one_entry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "sc.jsonl"
    p.write_text(
        "\n".join(["", "  ", json.dumps({"video": "a/b.mp4", "has_bgm": True,
                                          "audio_caption": "  hi there  ", "extra": 1})]) + "\n",
        encoding="utf-8",
    )
    sc = A.load_sidecar(p)
    assert set(sc) == {"a/b.mp4", "b.mp4", str(Path("a/b.mp4").resolve())}
    assert sc["a/b.mp4"] is sc["b.mp4"] is sc[str(Path("a/b.mp4").resolve())]
    # audio_caption stripped; unknown keys dropped
    assert sc["b.mp4"] == {"audio_caption": "hi there", "has_bgm": True}


def test_sidecar_basename_alias_uses_unstripped_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "  c/d.mp4 ", "music_only": False}) + "\n", encoding="utf-8")
    sc = A.load_sidecar(p)
    # quirk: Path(video).name keeps the trailing whitespace, the other two aliases strip
    assert set(sc) == {"c/d.mp4", "d.mp4 ", str(Path("c/d.mp4").resolve())}


@pytest.mark.parametrize("obj", [{"has_bgm": True}, {"video": 5}, {"video": "   "}])
def test_sidecar_missing_video_rejected(tmp_path, obj):
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "first.mp4", "has_bgm": False}) + "\n"
                 + json.dumps(obj) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="^sidecar line 2: missing 'video' key$"):
        A.load_sidecar(p)


@pytest.mark.parametrize("value", ["  ", 7])
def test_sidecar_audio_caption_rejected(tmp_path, value):
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "v.mp4", "audio_caption": value}) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match="^sidecar line 1: audio_caption must be a non-empty string$"
    ):
        A.load_sidecar(p)


@pytest.mark.parametrize("value", [1, None, "true"])
def test_sidecar_non_bool_flag_rejected(tmp_path, value):
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "v.mp4", "has_bgm": value}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="^sidecar line 1: has_bgm must be a JSON boolean$"):
        A.load_sidecar(p)


def test_sidecar_bad_json_is_bare_decode_error(tmp_path):
    p = tmp_path / "sc.jsonl"
    p.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        A.load_sidecar(p)


def test_sidecar_line_numbers_count_blank_lines(tmp_path):
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "a.mp4"}) + "\n\n" + json.dumps({"video": ""}) + "\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="^sidecar line 3: missing 'video' key$"):
        A.load_sidecar(p)


def test_sidecar_entry_with_no_known_fields_still_aliased(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "sc.jsonl"
    p.write_text(json.dumps({"video": "e/f.mp4"}) + "\n", encoding="utf-8")
    sc = A.load_sidecar(p)
    assert set(sc) == {"e/f.mp4", "f.mp4", str(Path("e/f.mp4").resolve())}
    assert sc["f.mp4"] == {}


# ---- _sidecar_get ------------------------------------------------------------


def test_sidecar_get_lookup_order_and_miss():
    assert A._sidecar_get({"f.mp4": {"x": 1}}, Path("/zzz/f.mp4")) == {"x": 1}
    resolved = str(Path("g.mp4").resolve())
    assert A._sidecar_get({resolved: {"y": 2}}, Path("g.mp4")) == {"y": 2}
    assert A._sidecar_get({}, Path("h.mp4")) is None
    # str(path) wins over the resolved-path alias
    assert A._sidecar_get({"i.mp4": {"a": 1}, str(Path("i.mp4").resolve()): {"b": 2}},
                          Path("i.mp4")) == {"a": 1}


# ---- annotate_manifest -------------------------------------------------------


def test_annotate_in_place_refused_before_field_validation(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("v1.mp4")])
    with pytest.raises(
        ValueError, match="^refusing to annotate a manifest in place; choose a new out path$"
    ):
        A.annotate_manifest(m, m)
    # resolve-equal spelling is also refused, and the check fires before fields validation
    with pytest.raises(ValueError, match="^refusing to annotate"):
        A.annotate_manifest(m, tmp_path / "sub" / ".." / "m.jsonl", fields=("bogus",))


def test_annotate_unknown_fields_rejected(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("v1.mp4")])
    with pytest.raises(
        ValueError,
        match=r"^unknown fields: \['bogus'\]; expected a subset of "
              r"\('audio_caption', 'has_bgm', 'music_only', 'burned_subtitles'\)$",
    ):
        A.annotate_manifest(m, tmp_path / "o.jsonl", fields=("has_bgm", "bogus"))


def test_annotate_empty_fields_skips_decoders(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("v1.mp4")])
    out = tmp_path / "nested" / "deep" / "o.jsonl"  # parents are created

    def boom(*a, **k):
        raise AssertionError("decoder must not be called")

    rep = A.annotate_manifest(m, out, fields=(), decode_audio_fn=boom, decode_video_fn=boom)
    assert rep.rows == 1 and rep.invalid == 0 and rep.decode_errors == 0
    row = json.loads(out.read_text().strip())
    assert row == {
        "video": str(tmp_path / "v1.mp4"),
        "audio": str(tmp_path / "v1.mp4"),
        "caption": "c",
        "source": "user",
        "annotation": {},
    }


def test_annotate_heuristic_provenance_shape(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("tone1.mp4")])
    out = tmp_path / "o.jsonl"
    rep = A.annotate_manifest(
        m, out, fields=("has_bgm", "audio_caption"),
        decode_audio_fn=lambda path, sample_rate, seconds: _tone(),
        decode_video_fn=lambda path, fps, seconds: np.zeros((8, 64, 64)),
    )
    assert rep.filled["has_bgm"]["heuristic"] == 1
    assert rep.filled["audio_caption"]["heuristic"] == 1
    row = json.loads(out.read_text().strip())
    assert row["has_bgm"] is True
    assert row["audio_caption"] == "Moderate music only, no speech."
    ann = row["annotation"]["has_bgm"]
    assert ann["source"] == A.DETECTOR_VERSION == "heuristic-v1"
    assert set(ann["score"]) == {"music", "speech_mod", "voice"}
    assert ann["score"]["music"] == 1.0
    assert "calibrated" not in ann
    assert row["annotation"]["audio_caption"] == ann


def test_annotate_manifest_value_beats_heuristic_and_suppresses_decode(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("n1.mp4", has_bgm=False)])
    out = tmp_path / "o.jsonl"
    calls = []

    def spy(path, sample_rate, seconds):
        calls.append(str(path))
        return _tone()

    rep = A.annotate_manifest(
        m, out, fields=("has_bgm",), decode_audio_fn=spy,
        decode_video_fn=lambda path, fps, seconds: np.zeros((8, 64, 64)),
    )
    assert calls == []  # every audio field resolved from the manifest: no decode
    assert rep.filled["has_bgm"] == {"sidecar": 0, "manifest": 1, "heuristic": 0, "unknown": 0}
    row = json.loads(out.read_text().strip())
    assert row["has_bgm"] is False
    assert row["annotation"] == {"has_bgm": {"source": "manifest"}}


def test_annotate_decode_failures_counted_and_noted(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("a1.mp4"), _row("a2.mp4")])
    out = tmp_path / "o.jsonl"
    notes = []

    def bad_audio(path, sample_rate, seconds):
        raise RuntimeError("boom")

    def bad_video(path, fps, seconds):
        raise OSError("vidboom")

    rep = A.annotate_manifest(
        m, out, fields=("audio_caption", "burned_subtitles"),
        decode_audio_fn=bad_audio, decode_video_fn=bad_video, progress=notes.append,
    )
    assert rep.decode_errors == 4
    assert rep.filled["audio_caption"]["unknown"] == 2
    assert rep.filled["burned_subtitles"]["unknown"] == 2
    assert notes == [
        f"audio decode failed: {tmp_path / 'a1.mp4'}",
        f"video decode failed: {tmp_path / 'a1.mp4'}",
        f"audio decode failed: {tmp_path / 'a2.mp4'}",
        f"video decode failed: {tmp_path / 'a2.mp4'}",
    ]
    for line in out.read_text().splitlines():
        row = json.loads(line)
        assert "audio_caption" not in row and "burned_subtitles" not in row
        assert row["annotation"] == {}


def test_annotate_progress_none_is_silent(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("a1.mp4")])
    out = tmp_path / "o.jsonl"

    def bad_audio(path, sample_rate, seconds):
        raise RuntimeError("boom")

    rep = A.annotate_manifest(
        m, out, fields=("has_bgm",), decode_audio_fn=bad_audio,
        decode_video_fn=lambda path, fps, seconds: np.zeros((8, 64, 64)),
    )
    assert rep.decode_errors == 1  # no progress callback, no crash


def test_annotate_sidecar_beats_manifest(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("n1.mp4", has_bgm=False)])
    sc_path = tmp_path / "sc.jsonl"
    sc_path.write_text(json.dumps({"video": str(tmp_path / "n1.mp4"), "has_bgm": True}) + "\n",
                       encoding="utf-8")
    out = tmp_path / "o.jsonl"
    rep = A.annotate_manifest(
        m, out, fields=("has_bgm",), sidecar=A.load_sidecar(sc_path),
        decode_audio_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no decode")),
        decode_video_fn=lambda path, fps, seconds: np.zeros((8, 64, 64)),
    )
    assert rep.filled["has_bgm"] == {"sidecar": 1, "manifest": 0, "heuristic": 0, "unknown": 0}
    row = json.loads(out.read_text().strip())
    assert row["has_bgm"] is True
    assert row["annotation"] == {"has_bgm": {"source": "sidecar"}}


def test_annotate_calibrated_flag_and_report_echo(tmp_path):
    m = _write_manifest(tmp_path / "m.jsonl", [_row("tone1.mp4")])
    out = tmp_path / "o.jsonl"
    rep = A.annotate_manifest(
        m, out, fields=("has_bgm",),
        thresholds={"audio": {"music_lo": 0.1, "music_hi": 0.9}},
        decode_audio_fn=lambda path, sample_rate, seconds: _tone(),
        decode_video_fn=lambda path, fps, seconds: np.zeros((8, 64, 64)),
    )
    assert rep.thresholds == {"audio": {"music_lo": 0.1, "music_hi": 0.9}}
    ann = json.loads(out.read_text().strip())["annotation"]["has_bgm"]
    assert ann["calibrated"] is True
    assert ann["source"] == "heuristic-v1"


def test_annotate_invalid_rows_counted_not_fatal(tmp_path):
    m = _write_manifest(
        tmp_path / "m.jsonl",
        ["{bad", {"video": "v.mp4"}, _row("ok.mp4")],
    )
    out = tmp_path / "o.jsonl"
    rep = A.annotate_manifest(m, out, fields=())
    assert rep.rows == 1 and rep.invalid == 2
    assert len(out.read_text().splitlines()) == 1
