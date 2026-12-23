# SPDX-License-Identifier: Apache-2.0
"""Boundary-contract pins for ``theama.data.decode`` (M2 decode half).

The sibling ``test_m2_decode.py`` covers the real-ffmpeg happy path. This
file pins module-boundary semantics with a fully mocked subprocess layer:
no ffmpeg/ffprobe binary, no media files, no network — pure CPU.

Pinned surface:
- module face (no ``__all__`` quirk, re-export identities, constants)
- ``MediaDecodeError`` taxonomy (RuntimeError subclass)
- ``MediaInfo`` frozen dataclass contract (fields, order, as_dict golden)
- stringified signatures (``from __future__ import annotations``)
- ``_require_tool`` / ``_stderr_tail`` helper edges
- ``probe_media`` ffprobe-JSON parsing edges (fps/duration/sample_rate
  fallbacks, stream selection, error messages)
- ``decode_audio`` / ``decode_video`` validation messages and numpy shaping
  (zero-pad, head-trim, loop-pad, centre-crop, odd-byte drop, empty-input
  quirks) with golden ffmpeg argv
"""

import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import theama.data.decode as decode_mod
from theama.data.decode import (
    MediaDecodeError,
    MediaInfo,
    decode_audio,
    decode_video,
    probe_media,
)


# ---------------------------------------------------------------- helpers


def _fake_run(stdout=b"", rc=0, stderr=b""):
    """Build a subprocess.run stand-in recording argv; returns (fn, calls)."""
    calls = []

    def _run(cmd, capture_output=False, text=False):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd, returncode=rc, stdout=stdout, stderr=stderr
        )

    return _run, calls


def _cp(rc, err):
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout="", stderr=err)


def _mkframes(n, h=4, w=6):
    fs = h * w * 3
    return b"".join(bytes([i]) * fs for i in range(n))


def _ffprobe_payload(streams, duration="2.5"):
    return json.dumps({"streams": streams, "format": {"duration": duration}})


VIDEO_STREAM = {"codec_type": "video", "width": 1920, "height": 1080,
                "avg_frame_rate": "24/1"}
AUDIO_STREAM = {"codec_type": "audio", "sample_rate": "44100"}


@pytest.fixture
def media_file(tmp_path):
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"fake media bytes")
    return p


# ---------------------------------------------------------------- module face


class TestModuleFace:
    def test_no_dunder_all_quirk(self):
        assert not hasattr(decode_mod, "__all__")

    def test_module_name(self):
        assert decode_mod.__name__ == "theama.data.decode"

    def test_public_names_golden(self):
        assert sorted(n for n in dir(decode_mod) if not n.startswith("__")) == [
            "MediaDecodeError", "MediaInfo", "Path", "_AUDIO_CHANNELS",
            "_STDERR_TAIL", "_require_tool", "_stderr_tail", "annotations",
            "dataclass", "decode_audio", "decode_video", "json", "np",
            "probe_media", "shutil", "subprocess",
        ]

    def test_stderr_tail_constant(self):
        assert decode_mod._STDERR_TAIL == 400

    def test_audio_channels_constant(self):
        assert decode_mod._AUDIO_CHANNELS == 2

    @pytest.mark.parametrize("name,mod", [
        ("json", json), ("shutil", shutil), ("subprocess", subprocess),
    ])
    def test_stdlib_reexport_identity(self, name, mod):
        assert getattr(decode_mod, name) is mod

    def test_path_reexport_identity(self):
        assert decode_mod.Path is Path

    def test_dataclass_reexport_identity(self):
        assert decode_mod.dataclass is dataclasses.dataclass

    def test_numpy_eager_import(self):
        assert decode_mod.np is np


class TestErrorTaxonomy:
    def test_is_runtime_error_subclass(self):
        assert issubclass(MediaDecodeError, RuntimeError)

    def test_direct_bases(self):
        assert MediaDecodeError.__bases__ == (RuntimeError,)

    def test_raise_and_str(self):
        with pytest.raises(RuntimeError) as ei:
            raise MediaDecodeError("boom")
        assert type(ei.value) is MediaDecodeError
        assert str(ei.value) == "boom"


class TestSignatures:
    @pytest.mark.parametrize("fn,golden", [
        (probe_media, "(path: 'str | Path') -> 'MediaInfo'"),
        (decode_audio,
         "(path: 'str | Path', *, sample_rate: 'int' = 44100, "
         "seconds: 'float' = 5.0) -> 'np.ndarray'"),
        (decode_video,
         "(path: 'str | Path', *, fps: 'int' = 24, seconds: 'float' = 5.0, "
         "height: 'int' = 240, width: 'int' = 432) -> 'np.ndarray'"),
        (decode_mod._require_tool, "(name: 'str') -> 'str'"),
        (decode_mod._stderr_tail,
         "(proc: 'subprocess.CompletedProcess') -> 'str'"),
        (MediaInfo.as_dict, "(self) -> 'dict'"),
    ])
    def test_signature_stringified(self, fn, golden):
        import inspect
        assert str(inspect.signature(fn)) == golden

    def test_mediainfo_init_signature(self):
        import inspect
        assert str(inspect.signature(MediaInfo)) == (
            "(path: 'Path', duration_seconds: 'float', has_video: 'bool', "
            "has_audio: 'bool', width: 'int | None' = None, "
            "height: 'int | None' = None, fps: 'float | None' = None, "
            "sample_rate: 'int | None' = None) -> None"
        )


# ---------------------------------------------------------------- MediaInfo


class TestMediaInfo:
    def test_is_frozen_dataclass(self):
        assert dataclasses.is_dataclass(MediaInfo)
        assert MediaInfo.__dataclass_params__.frozen is True

    def test_field_names_and_order(self):
        assert [f.name for f in dataclasses.fields(MediaInfo)] == [
            "path", "duration_seconds", "has_video", "has_audio",
            "width", "height", "fps", "sample_rate",
        ]

    @pytest.mark.parametrize("name,golden", [
        ("path", "Path"), ("duration_seconds", "float"),
        ("has_video", "bool"), ("has_audio", "bool"),
        ("width", "int | None"), ("height", "int | None"),
        ("fps", "float | None"), ("sample_rate", "int | None"),
    ])
    def test_field_type_stringified(self, name, golden):
        fields = {f.name: f for f in dataclasses.fields(MediaInfo)}
        assert fields[name].type == golden

    def test_required_four_missing(self):
        fields = {f.name: f for f in dataclasses.fields(MediaInfo)}
        for name in ("path", "duration_seconds", "has_video", "has_audio"):
            assert fields[name].default is dataclasses.MISSING

    def test_optional_four_default_none(self):
        fields = {f.name: f for f in dataclasses.fields(MediaInfo)}
        for name in ("width", "height", "fps", "sample_rate"):
            assert fields[name].default is None

    def test_as_dict_golden_defaults(self):
        mi = MediaInfo(path=Path("/x/y.mp4"), duration_seconds=2.5,
                       has_video=True, has_audio=False)
        assert mi.as_dict() == {
            "path": "/x/y.mp4", "duration_seconds": 2.5,
            "has_video": True, "has_audio": False,
            "width": None, "height": None, "fps": None, "sample_rate": None,
        }

    def test_as_dict_key_order(self):
        mi = MediaInfo(Path("/a"), 1.0, False, True)
        assert list(mi.as_dict().keys()) == [
            "path", "duration_seconds", "has_video", "has_audio",
            "width", "height", "fps", "sample_rate",
        ]

    def test_as_dict_full_golden(self):
        mi = MediaInfo(Path("/a"), 1.0, False, True, 1920, 1080, 24.0, 44100)
        assert mi.as_dict() == {
            "path": "/a", "duration_seconds": 1.0, "has_video": False,
            "has_audio": True, "width": 1920, "height": 1080,
            "fps": 24.0, "sample_rate": 44100,
        }

    def test_repr_golden(self):
        mi = MediaInfo(path=Path("/x/y.mp4"), duration_seconds=2.5,
                       has_video=True, has_audio=False)
        assert repr(mi) == (
            "MediaInfo(path=PosixPath('/x/y.mp4'), duration_seconds=2.5, "
            "has_video=True, has_audio=False, width=None, height=None, "
            "fps=None, sample_rate=None)"
        )

    def test_eq_and_hash_by_value(self):
        a = MediaInfo(Path("/x"), 2.5, True, False)
        b = MediaInfo(Path("/x"), 2.5, True, False)
        assert a == b
        assert hash(a) == hash(b)
        assert a != MediaInfo(Path("/x"), 2.5, True, True)

    def test_frozen_assignment_error_message(self):
        mi = MediaInfo(Path("/x"), 2.5, True, False)
        with pytest.raises(dataclasses.FrozenInstanceError) as ei:
            mi.width = 5
        assert str(ei.value) == "cannot assign to field 'width'"

    def test_positional_construction_order(self):
        mi = MediaInfo(Path("/p"), 1.5, True, True, 8, 6, 12.0, 8000)
        assert (mi.path, mi.duration_seconds, mi.has_video, mi.has_audio,
                mi.width, mi.height, mi.fps, mi.sample_rate) == (
            Path("/p"), 1.5, True, True, 8, 6, 12.0, 8000)


# ---------------------------------------------------------------- helpers


class TestRequireTool:
    def test_missing_tool_message(self, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: None)
        with pytest.raises(MediaDecodeError) as ei:
            decode_mod._require_tool("ffmpeg")
        assert str(ei.value) == (
            "ffmpeg not found on PATH; install FFmpeg (the M2 decode route)"
        )

    def test_found_returns_path(self, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)
        assert decode_mod._require_tool("ffprobe") == "/usr/bin/ffprobe"

    def test_which_called_with_name(self, monkeypatch):
        seen = []
        monkeypatch.setattr(shutil, "which", lambda n: seen.append(n) or "/t")
        decode_mod._require_tool("ffmpeg")
        assert seen == ["ffmpeg"]


class TestStderrTail:
    def test_empty_stderr_falls_back_to_exit_code(self):
        assert decode_mod._stderr_tail(_cp(1, "")) == "exit code 1"

    def test_none_stderr_falls_back_to_exit_code(self):
        assert decode_mod._stderr_tail(_cp(2, None)) == "exit code 2"

    def test_whitespace_only_falls_back_to_exit_code(self):
        assert decode_mod._stderr_tail(_cp(3, "   \n  ")) == "exit code 3"

    def test_short_tail_passthrough(self):
        assert decode_mod._stderr_tail(_cp(1, "boom details")) == "boom details"

    def test_exactly_400_chars_kept(self):
        assert decode_mod._stderr_tail(_cp(1, "y" * 400)) == "y" * 400

    def test_over_400_truncated_to_last_400(self):
        tail = decode_mod._stderr_tail(_cp(1, "head" + "y" * 500))
        assert tail == ("head" + "y" * 500)[-400:]
        assert len(tail) == 400

    def test_returncode_zero_tail_used_verbatim(self):
        assert decode_mod._stderr_tail(_cp(0, "ok tail")) == "ok tail"


# ---------------------------------------------------------------- probe_media


class TestProbeMedia:
    def test_missing_file_message(self, tmp_path):
        missing = tmp_path / "nope.mp4"
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(missing)
        assert str(ei.value) == f"media file not found: {missing}"

    def test_missing_file_before_tool_check(self, tmp_path, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: None)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(tmp_path / "nope.mp4")
        assert str(ei.value).startswith("media file not found:")

    def test_happy_path_golden(self, media_file, monkeypatch):
        fake, calls = _fake_run(stdout=_ffprobe_payload([VIDEO_STREAM,
                                                         AUDIO_STREAM], "5.5"))
        monkeypatch.setattr(subprocess, "run", fake)
        mi = probe_media(media_file)
        assert mi.as_dict() == {
            "path": str(media_file), "duration_seconds": 5.5,
            "has_video": True, "has_audio": True,
            "width": 1920, "height": 1080, "fps": 24.0, "sample_rate": 44100,
        }

    def test_ffprobe_argv_golden(self, media_file, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)
        fake, calls = _fake_run(stdout=_ffprobe_payload([], "1.0"))
        monkeypatch.setattr(subprocess, "run", fake)
        probe_media(media_file)
        assert calls == [[
            "/usr/bin/ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(media_file),
        ]]

    def test_path_str_coerced_to_posixpath(self, media_file, monkeypatch):
        fake, _ = _fake_run(stdout=_ffprobe_payload([], "1.0"))
        monkeypatch.setattr(subprocess, "run", fake)
        mi = probe_media(str(media_file))
        assert type(mi.path) is type(Path("x"))  # PosixPath on Linux
        assert isinstance(mi.path, Path)

    @pytest.mark.parametrize("rate,golden", [
        ("24/1", 24.0),
        ("30000/1001", 29.97002997002997),
        ("0/0", None),
        ("", None),
        ("garbage", None),
        ("60/1", 60.0),
    ])
    def test_fps_variants(self, media_file, monkeypatch, rate, golden):
        stream = {"codec_type": "video", "width": 8, "height": 6,
                  "avg_frame_rate": rate}
        fake, _ = _fake_run(stdout=_ffprobe_payload([stream]))
        monkeypatch.setattr(subprocess, "run", fake)
        assert probe_media(media_file).fps == golden

    def test_fps_falls_back_to_r_frame_rate(self, media_file, monkeypatch):
        stream = {"codec_type": "video", "width": 8, "height": 6,
                  "avg_frame_rate": "", "r_frame_rate": "25/1"}
        fake, _ = _fake_run(stdout=_ffprobe_payload([stream]))
        monkeypatch.setattr(subprocess, "run", fake)
        assert probe_media(media_file).fps == 25.0

    def test_avg_frame_rate_preferred_over_r_frame_rate(self, media_file,
                                                        monkeypatch):
        stream = {"codec_type": "video", "width": 8, "height": 6,
                  "avg_frame_rate": "24/1", "r_frame_rate": "25/1"}
        fake, _ = _fake_run(stdout=_ffprobe_payload([stream]))
        monkeypatch.setattr(subprocess, "run", fake)
        assert probe_media(media_file).fps == 24.0

    @pytest.mark.parametrize("duration", [
        None, "abc", "0", "-1", "NaN", "inf",
    ])
    def test_unusable_duration_raises(self, media_file, monkeypatch, duration):
        fake, _ = _fake_run(stdout=_ffprobe_payload([], duration))
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(media_file)
        assert str(ei.value) == f"no usable duration for {media_file}"

    def test_missing_format_key_raises(self, media_file, monkeypatch):
        fake, _ = _fake_run(stdout=json.dumps({"streams": []}))
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(media_file)
        assert str(ei.value) == f"no usable duration for {media_file}"

    def test_tiny_positive_duration_accepted(self, media_file, monkeypatch):
        fake, _ = _fake_run(stdout=_ffprobe_payload([], "0.001"))
        monkeypatch.setattr(subprocess, "run", fake)
        assert probe_media(media_file).duration_seconds == 0.001

    @pytest.mark.parametrize("sr,golden", [
        ("44100", 44100), ("bad", None), (None, None),
    ])
    def test_sample_rate_variants(self, media_file, monkeypatch, sr, golden):
        fake, _ = _fake_run(stdout=_ffprobe_payload(
            [{"codec_type": "audio", "sample_rate": sr}]))
        monkeypatch.setattr(subprocess, "run", fake)
        mi = probe_media(media_file)
        assert mi.sample_rate == golden
        assert mi.has_audio is True  # stream present even when sr unparsable

    def test_ffprobe_failure_message(self, media_file, monkeypatch):
        fake, _ = _fake_run(rc=1, stderr="boom details")
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(media_file)
        assert str(ei.value) == (
            f"ffprobe failed for {media_file}: boom details"
        )

    def test_invalid_json_message_and_cause(self, media_file, monkeypatch):
        fake, _ = _fake_run(stdout="not json")
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(media_file)
        assert str(ei.value).startswith(
            f"ffprobe returned invalid JSON for {media_file}: "
        )
        assert type(ei.value.__cause__) is json.JSONDecodeError

    @pytest.mark.parametrize("streams,has_v,has_a,w,h,fps,sr", [
        ([AUDIO_STREAM], False, True, None, None, None, 44100),
        ([VIDEO_STREAM], True, False, 1920, 1080, 24.0, None),
        ([], False, False, None, None, None, None),
        (None, False, False, None, None, None, None),  # streams: null
    ])
    def test_stream_combinations(self, media_file, monkeypatch,
                                 streams, has_v, has_a, w, h, fps, sr):
        fake, _ = _fake_run(stdout=_ffprobe_payload(streams))
        monkeypatch.setattr(subprocess, "run", fake)
        mi = probe_media(media_file)
        assert (mi.has_video, mi.has_audio, mi.width, mi.height,
                mi.fps, mi.sample_rate) == (has_v, has_a, w, h, fps, sr)

    def test_duplicate_video_streams_first_wins(self, media_file, monkeypatch):
        streams = [
            {"codec_type": "video", "width": 100, "height": 50,
             "avg_frame_rate": "1/1"},
            {"codec_type": "video", "width": 999, "height": 999,
             "avg_frame_rate": "60/1"},
        ]
        fake, _ = _fake_run(stdout=_ffprobe_payload(streams))
        monkeypatch.setattr(subprocess, "run", fake)
        mi = probe_media(media_file)
        assert (mi.width, mi.height, mi.fps) == (100, 50, 1.0)

    def test_missing_tool_raises_before_run(self, media_file, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: None)
        fake, calls = _fake_run()
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            probe_media(media_file)
        assert str(ei.value) == (
            "ffprobe not found on PATH; install FFmpeg (the M2 decode route)"
        )
        assert calls == []


# ---------------------------------------------------------------- decode_audio


class TestDecodeAudioValidation:
    @pytest.mark.parametrize("sr,seconds", [
        (0, 5.0), (-1, 5.0), (44100, 0.0), (44100, -1.0),
    ])
    def test_bad_shape_messages(self, media_file, sr, seconds):
        with pytest.raises(ValueError) as ei:
            decode_audio(media_file, sample_rate=sr, seconds=seconds)
        assert str(ei.value) == (
            f"bad audio shape request: sr={sr}, seconds={seconds}"
        )

    def test_validation_before_file_check(self, tmp_path):
        with pytest.raises(ValueError):
            decode_audio(tmp_path / "nope.wav", sample_rate=0, seconds=5.0)

    def test_missing_file_message(self, tmp_path):
        missing = tmp_path / "nope.wav"
        with pytest.raises(MediaDecodeError) as ei:
            decode_audio(missing)
        assert str(ei.value) == f"media file not found: {missing}"

    def test_ffmpeg_argv_golden(self, media_file, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)
        fake, calls = _fake_run(stdout=b"\x00" * 16)
        monkeypatch.setattr(subprocess, "run", fake)
        decode_audio(media_file, sample_rate=8000, seconds=0.001)
        assert calls == [[
            "/usr/bin/ffmpeg", "-v", "error", "-i", str(media_file),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2",
            "-ar", "8000", "-",
        ]]

    def test_ffmpeg_failure_message_bytes_repr_quirk(self, media_file,
                                                     monkeypatch):
        fake, _ = _fake_run(rc=1, stderr=b"audio boom")
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            decode_audio(media_file)
        assert str(ei.value) == (
            f"ffmpeg audio decode failed for {media_file}: b'audio boom'"
        )


class TestDecodeAudioShaping:
    def _decode(self, monkeypatch, media_file, pcm_f32_interleaved, sr, sec):
        fake, _ = _fake_run(stdout=pcm_f32_interleaved)
        monkeypatch.setattr(subprocess, "run", fake)
        return decode_audio(media_file, sample_rate=sr, seconds=sec)

    def test_exact_target_stereo_split(self, monkeypatch, media_file):
        pcm = np.sin(np.linspace(0, 20, 16000)).astype(np.float32)
        inter = np.repeat(pcm, 2).astype(np.float32).tobytes()
        w = self._decode(monkeypatch, media_file, inter, 8000, 2.0)
        assert w.shape == (2, 16000)
        assert w.dtype == np.float32
        assert np.array_equal(w[0], w[1])
        assert np.allclose(w[0], pcm)

    def test_short_input_zero_padded(self, monkeypatch, media_file):
        pcm = np.sin(np.linspace(0, 20, 8000)).astype(np.float32)
        inter = np.repeat(pcm, 2).astype(np.float32).tobytes()
        w = self._decode(monkeypatch, media_file, inter, 8000, 2.0)
        assert w.shape == (2, 16000)
        assert np.allclose(w[0, :8000], pcm)
        assert bool(np.all(w[:, 8000:] == 0.0))

    def test_long_input_head_kept(self, monkeypatch, media_file):
        pcm = np.linspace(-0.9, 0.9, 32000, dtype=np.float32)
        inter = np.repeat(pcm, 2).astype(np.float32).tobytes()
        w = self._decode(monkeypatch, media_file, inter, 8000, 2.0)
        assert w.shape == (2, 16000)
        assert np.allclose(w[0], pcm[:16000])
        assert not np.allclose(w[0], pcm[-16000:])

    def test_odd_float_count_drops_trailing(self, monkeypatch, media_file):
        pcm = np.sin(np.linspace(0, 20, 16000)).astype(np.float32)
        inter = np.repeat(pcm, 2).astype(np.float32).tobytes()
        inter += b"\x00\x00\x00\x00"  # one dangling float (odd channel count)
        w = self._decode(monkeypatch, media_file, inter, 8000, 2.0)
        assert w.shape == (2, 16000)

    def test_out_of_range_clipped(self, monkeypatch, media_file):
        over = np.array([2.0, -2.0] * 8000, dtype=np.float32).tobytes()
        w = self._decode(monkeypatch, media_file, over, 8000, 1.0)
        assert float(w.min()) == -1.0
        assert float(w.max()) == 1.0

    def test_empty_decode_pads_to_all_zeros_quirk(self, monkeypatch,
                                                  media_file):
        w = self._decode(monkeypatch, media_file, b"", 8000, 1.0)
        assert w.shape == (2, 8000)
        assert bool(np.all(w == 0.0))

    def test_target_samples_rounded(self, monkeypatch, media_file):
        w = self._decode(monkeypatch, media_file, b"", 8000, 0.0006)
        # round(8000 * 0.0006) == round(4.8) == 5
        assert w.shape == (2, 5)


# ---------------------------------------------------------------- decode_video


class TestDecodeVideoValidation:
    @pytest.mark.parametrize("fps,seconds,h,w,golden", [
        (0, 5.0, 240, 432,
         "bad video shape request: fps=0, seconds=5.0, size=432x240"),
        (24, 0.0, 240, 432,
         "bad video shape request: fps=24, seconds=0.0, size=432x240"),
        (24, -1.0, 240, 432,
         "bad video shape request: fps=24, seconds=-1.0, size=432x240"),
        (24, 5.0, 0, 432,
         "bad video shape request: fps=24, seconds=5.0, size=432x0"),
        (24, 5.0, 240, 0,
         "bad video shape request: fps=24, seconds=5.0, size=0x240"),
        (24, 5.0, -5, 432,
         "bad video shape request: fps=24, seconds=5.0, size=432x-5"),
    ])
    def test_bad_shape_messages(self, media_file, fps, seconds, h, w, golden):
        with pytest.raises(ValueError) as ei:
            decode_video(media_file, fps=fps, seconds=seconds,
                         height=h, width=w)
        assert str(ei.value) == golden

    def test_validation_before_file_check(self, tmp_path):
        with pytest.raises(ValueError):
            decode_video(tmp_path / "nope.mp4", fps=0)

    def test_missing_file_message(self, tmp_path):
        missing = tmp_path / "nope.mp4"
        with pytest.raises(MediaDecodeError) as ei:
            decode_video(missing)
        assert str(ei.value) == f"media file not found: {missing}"

    def test_ffmpeg_argv_golden(self, media_file, monkeypatch):
        monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)
        fake, calls = _fake_run(stdout=_mkframes(8))
        monkeypatch.setattr(subprocess, "run", fake)
        decode_video(media_file, fps=8, seconds=1.0, height=4, width=6)
        assert calls == [[
            "/usr/bin/ffmpeg", "-v", "error", "-i", str(media_file),
            "-vf", "fps=8,scale=6:4", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-",
        ]]

    def test_ffmpeg_failure_message_bytes_repr_quirk(self, media_file,
                                                     monkeypatch):
        fake, _ = _fake_run(rc=1, stderr=b"video boom")
        monkeypatch.setattr(subprocess, "run", fake)
        with pytest.raises(MediaDecodeError) as ei:
            decode_video(media_file, fps=8, seconds=1.0, height=4, width=6)
        assert str(ei.value) == (
            f"ffmpeg video decode failed for {media_file}: b'video boom'"
        )


class TestDecodeVideoShaping:
    H, W = 4, 6

    def _decode(self, monkeypatch, media_file, raw, fps=8, sec=1.0):
        fake, _ = _fake_run(stdout=raw)
        monkeypatch.setattr(subprocess, "run", fake)
        return decode_video(media_file, fps=fps, seconds=sec,
                            height=self.H, width=self.W)

    def test_exact_target(self, monkeypatch, media_file):
        v = self._decode(monkeypatch, media_file, _mkframes(8))
        assert v.shape == (8, self.H, self.W, 3)
        assert v.dtype == np.uint8
        assert [int(v[i, 0, 0, 0]) for i in range(8)] == list(range(8))

    def test_short_input_loop_pads_last_frame(self, monkeypatch, media_file):
        v = self._decode(monkeypatch, media_file, _mkframes(5))
        assert [int(v[i, 0, 0, 0]) for i in range(8)] == [0, 1, 2, 3, 4, 4, 4, 4]

    def test_long_input_centre_crop_even(self, monkeypatch, media_file):
        v = self._decode(monkeypatch, media_file, _mkframes(12))
        # start = (12 - 8) // 2 == 2 -> frames 2..9
        assert [int(v[i, 0, 0, 0]) for i in range(8)] == [2, 3, 4, 5, 6, 7, 8, 9]

    def test_long_input_centre_crop_odd(self, monkeypatch, media_file):
        v = self._decode(monkeypatch, media_file, _mkframes(11))
        # start = (11 - 8) // 2 == 1 -> frames 1..8
        assert [int(v[i, 0, 0, 0]) for i in range(8)] == [1, 2, 3, 4, 5, 6, 7, 8]

    def test_zero_frames_raises(self, monkeypatch, media_file):
        with pytest.raises(MediaDecodeError) as ei:
            self._decode(monkeypatch, media_file, b"")
        assert str(ei.value) == f"no decodable frames in {media_file}"

    def test_partial_frame_bytes_dropped_then_padded(self, monkeypatch,
                                                     media_file):
        raw = _mkframes(2) + b"0123456789"  # dangling partial frame
        v = self._decode(monkeypatch, media_file, raw)
        assert [int(v[i, 0, 0, 0]) for i in range(8)] == [0, 1, 1, 1, 1, 1, 1, 1]

    def test_returned_array_is_independent_copy(self, monkeypatch, media_file):
        v = self._decode(monkeypatch, media_file, _mkframes(8))
        v[0, 0, 0, 0] = 99
        v2 = self._decode(monkeypatch, media_file, _mkframes(8))
        assert int(v2[0, 0, 0, 0]) == 0

    def test_target_frames_rounded(self, monkeypatch, media_file):
        # round(8 * 0.6) == round(4.8) == 5 target frames
        v = self._decode(monkeypatch, media_file, _mkframes(5), fps=8, sec=0.6)
        assert v.shape == (5, self.H, self.W, 3)
