# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.inference.hls (M4 HLS packaging module).

test_m4_hls.py covers the happy-path ladder behaviour plus ffmpeg
integration; this file pins the module *boundary* semantics that the
packaging CLI and the M4 dashboard implicitly rely on but nobody locks:

- module surface: no ``__all__`` (quirk), the LADDER golden table with its
  exact key order, the RFC 6381 codec-tag table, and the symbols
  re-exported from ``theama.inference.mux`` by identity;
- ``build_ladder``: verbatim MuxError messages, hdr-validated-before-
  geometry ordering, inclusive ``<=`` rung boundaries (719 vs 720),
  sub-480 clamp economics inherited from the 480p rung, fresh-dict
  isolation from the LADDER constant, and the banker's-rounding width
  quirks of ``2 * round(w * h / src_h / 2)`` (a 1x1 source gets width 0);
- ``codecs_string``: KeyError (not MuxError) passthrough for an
  unregistered vcodec;
- ``render_master_playlist``: empty-rungs header-only output, the golden
  4K ladder text, HDR absent from the playlist, single trailing newline;
- ``_encode_rung``: full golden ffmpeg argv for SDR/HDR rungs, GOP derived
  as ``max(1, round((fps or 24.0) * 2))`` (falsy fps -> 24.0), HDR colour
  flags spliced after ``-sc_threshold 0`` and before ``-c:a``, cwd pinned
  to the variant dir, and the MuxError with ``stderr[-2000:]`` truncation;
- ``_verify_rung``: problem accumulation order, KeyError passthrough on an
  unregistered vcodec, segment counting via ``seg_*.m4s`` glob;
- ``package_hls``: ``_require("ffmpeg")`` fires before the input-existence
  check, verbatim failure messages, fps/hls_time passthrough into
  ``_encode_rung``, and the summary dict golden key order;
- ``summary_json``: sort_keys + indent=2 + ensure_ascii=False + trailing
  newline.

All probes run against the real module with subprocess.run / probe_mp4 /
_require mocked — pure CPU, no GPU, no network, no weights, no ffmpeg.
"""

from __future__ import annotations

import inspect
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import theama.inference.hls as hls  # noqa: E402
from theama.inference import mux  # noqa: E402
from theama.inference.mux import MuxError  # noqa: E402


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------


def test_module_has_no___all___quirk():
    assert not hasattr(hls, "__all__")


def test_ladder_is_tuple_of_four_dicts():
    assert type(hls.LADDER) is tuple
    assert len(hls.LADDER) == 4
    assert all(type(rung) is dict for rung in hls.LADDER)


def test_ladder_golden_table_and_key_order():
    assert list(hls.LADDER[0].keys()) == ["name", "height", "vcodec", "video_kbps", "audio_kbps"]
    assert list(hls.LADDER) == [
        {"name": "2160p", "height": 2160, "vcodec": "av1", "video_kbps": 12000, "audio_kbps": 192},
        {"name": "1080p", "height": 1080, "vcodec": "hevc", "video_kbps": 6000, "audio_kbps": 192},
        {"name": "720p", "height": 720, "vcodec": "h264", "video_kbps": 3000, "audio_kbps": 128},
        {"name": "480p", "height": 480, "vcodec": "h264", "video_kbps": 1200, "audio_kbps": 128},
    ]


def test_codecs_tag_golden_table():
    assert list(hls._CODECS_TAG.keys()) == ["h264", "hevc", "av1"]
    assert hls._CODECS_TAG == {
        "h264": "avc1.640028",
        "hevc": "hvc1.1.6.L123.90",
        "av1": "av01.0.13M.10",
    }


def test_audio_tag_verbatim():
    assert hls._AUDIO_TAG == "mp4a.40.2"


def test_mux_symbols_reexported_by_identity():
    assert hls.MuxError is mux.MuxError
    assert hls.probe_mp4 is mux.probe_mp4
    assert hls._require is mux._require
    assert hls.HDR_FORMATS is mux.HDR_FORMATS
    assert hls.VCODECS is mux.VCODECS


@pytest.mark.parametrize(
    "name,expected",
    [
        ("build_ladder", "(width: 'int', height: 'int', hdr: 'str | None' = None) -> 'list[dict]'"),
        ("codecs_string", "(rung: 'dict') -> 'str'"),
        ("render_master_playlist", "(rungs: 'list[dict]') -> 'str'"),
        ("_encode_rung", "(ffmpeg: 'str', src: 'Path', rung: 'dict', variant_dir: 'Path', fps: 'float', hls_time: 'int') -> 'None'"),
        ("_verify_rung", "(rung: 'dict', variant_dir: 'Path') -> 'dict'"),
        ("package_hls", "(input_path: 'str | Path', out_dir: 'str | Path', hdr: 'str | None' = None, hls_time: 'int' = 4) -> 'dict'"),
        ("summary_json", "(summary: 'dict') -> 'str'"),
    ],
)
def test_public_signatures_verbatim(name, expected):
    fn = getattr(hls, name)
    assert fn.__module__ == "theama.inference.hls"
    assert str(inspect.signature(fn)) == expected


# ---------------------------------------------------------------------------
# build_ladder
# ---------------------------------------------------------------------------


def test_bad_hdr_message_verbatim():
    with pytest.raises(MuxError) as ei:
        hls.build_ladder(3840, 2160, hdr="dolby-vision")
    assert str(ei.value) == "unknown hdr 'dolby-vision'; expected one of ['hdr10', 'hlg']"


def test_bad_hdr_empty_string_and_case_sensitive():
    with pytest.raises(MuxError) as ei:
        hls.build_ladder(3840, 2160, hdr="")
    assert str(ei.value) == "unknown hdr ''; expected one of ['hdr10', 'hlg']"
    with pytest.raises(MuxError) as ei2:
        hls.build_ladder(3840, 2160, hdr="HDR10")
    assert str(ei2.value) == "unknown hdr 'HDR10'; expected one of ['hdr10', 'hlg']"


@pytest.mark.parametrize(
    "width,height,msg",
    [
        (0, 1080, "invalid source geometry 0x1080"),
        (1920, 0, "invalid source geometry 1920x0"),
        (-1, -2, "invalid source geometry -1x-2"),
    ],
)
def test_invalid_geometry_messages_verbatim(width, height, msg):
    with pytest.raises(MuxError) as ei:
        hls.build_ladder(width, height)
    assert str(ei.value) == msg


def test_hdr_validated_before_geometry():
    # both bad -> the hdr error wins
    with pytest.raises(MuxError) as ei:
        hls.build_ladder(0, 0, hdr="dolby-vision")
    assert str(ei.value) == "unknown hdr 'dolby-vision'; expected one of ['hdr10', 'hlg']"


@pytest.mark.parametrize(
    "height,names",
    [
        (479, ["479p"]),
        (480, ["480p"]),
        (481, ["480p"]),
        (719, ["480p"]),
        (720, ["720p", "480p"]),
        (721, ["720p", "480p"]),
        (1079, ["720p", "480p"]),
        (1080, ["1080p", "720p", "480p"]),
        (1081, ["1080p", "720p", "480p"]),
        (2159, ["1080p", "720p", "480p"]),
        (2160, ["2160p", "1080p", "720p", "480p"]),
        (2161, ["2160p", "1080p", "720p", "480p"]),
    ],
)
def test_inclusive_rung_boundaries(height, names):
    rungs = hls.build_ladder(10000, height)
    assert [r["name"] for r in rungs] == names


def test_sub_480_clamp_inherits_480p_economics():
    rung = hls.build_ladder(640, 360)[0]
    assert rung == {
        "name": "360p", "height": 360, "vcodec": "h264",
        "video_kbps": 1200, "audio_kbps": 128,
        "width": 640, "bandwidth": 1328000, "hdr": None,
    }
    assert list(rung.keys()) == [
        "name", "height", "vcodec", "video_kbps", "audio_kbps",
        "width", "bandwidth", "hdr",
    ]


def test_clamped_single_rung_takes_hdr_as_top():
    rung = hls.build_ladder(100, 100, hdr="hlg")[0]
    assert (rung["name"], rung["hdr"]) == ("100p", "hlg")
    assert (rung["video_kbps"], rung["audio_kbps"]) == (1200, 128)


def test_returned_rungs_are_fresh_dicts():
    rungs = hls.build_ladder(1920, 1080)
    assert not any(r is hls.LADDER[i] for i, r in enumerate(rungs))
    again = hls.build_ladder(1920, 1080)
    assert not any(a is b for a, b in zip(rungs, again))
    rungs[0]["width"] = -999
    assert hls.build_ladder(1920, 1080)[0]["width"] == 1920


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (1, 1, [("1p", 0, 1)]),          # round(0.5) == 0 (banker's) -> width 0
        (3, 3, [("3p", 4, 3)]),                   # round(1.5) == 2 -> width 4
        (7, 5, [("5p", 8, 5)]),                   # round(3.5) == 4 -> width 8
        (853, 480, [("480p", 852, 480)]),         # 426.5 -> 426 -> 852
        (1279, 720, [("720p", 1280, 720), ("480p", 852, 480)]),
        (1919, 1080, [("1080p", 1920, 1080), ("720p", 1280, 720), ("480p", 852, 480)]),
    ],
)
def test_width_even_forcing_and_bankers_rounding(width, height, expected):
    rungs = hls.build_ladder(width, height)
    assert [(r["name"], r["width"], r["height"]) for r in rungs] == expected
    assert all(r["width"] % 2 == 0 for r in rungs)


def test_bandwidth_is_video_plus_audio_kbps_times_1000():
    rungs = hls.build_ladder(3840, 2160)
    assert [r["bandwidth"] for r in rungs] == [12192000, 6192000, 3128000, 1328000]


# ---------------------------------------------------------------------------
# codecs_string
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vcodec,expected",
    [
        ("h264", "avc1.640028,mp4a.40.2"),
        ("hevc", "hvc1.1.6.L123.90,mp4a.40.2"),
        ("av1", "av01.0.13M.10,mp4a.40.2"),
    ],
)
def test_codecs_string_golden(vcodec, expected):
    assert hls.codecs_string({"vcodec": vcodec}) == expected


def test_codecs_string_unknown_vcodec_keyerror_passthrough():
    with pytest.raises(KeyError) as ei:
        hls.codecs_string({"vcodec": "vp9"})
    assert str(ei.value) == "'vp9'"
    with pytest.raises(KeyError) as ei2:
        hls.codecs_string({})
    assert str(ei2.value) == "'vcodec'"


# ---------------------------------------------------------------------------
# render_master_playlist
# ---------------------------------------------------------------------------


def test_render_empty_rungs_header_only():
    assert hls.render_master_playlist([]) == "#EXTM3U\n#EXT-X-VERSION:7\n"


def test_render_4k_ladder_golden_text():
    text = hls.render_master_playlist(hls.build_ladder(3840, 2160, hdr="hdr10"))
    assert text == (
        "#EXTM3U\n"
        "#EXT-X-VERSION:7\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=12192000,AVERAGE-BANDWIDTH=12192000,RESOLUTION=3840x2160,CODECS="av01.0.13M.10,mp4a.40.2"\n'
        "2160p/index.m3u8\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=6192000,AVERAGE-BANDWIDTH=6192000,RESOLUTION=1920x1080,CODECS="hvc1.1.6.L123.90,mp4a.40.2"\n'
        "1080p/index.m3u8\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=3128000,AVERAGE-BANDWIDTH=3128000,RESOLUTION=1280x720,CODECS="avc1.640028,mp4a.40.2"\n'
        "720p/index.m3u8\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=1328000,AVERAGE-BANDWIDTH=1328000,RESOLUTION=854x480,CODECS="avc1.640028,mp4a.40.2"\n'
        "480p/index.m3u8\n"
    )


def test_render_hdr_never_in_playlist_text():
    text = hls.render_master_playlist(hls.build_ladder(3840, 2160, hdr="hdr10"))
    assert "hdr" not in text.lower()


def test_render_single_trailing_newline():
    text = hls.render_master_playlist(hls.build_ladder(854, 480))
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert text == (
        "#EXTM3U\n"
        "#EXT-X-VERSION:7\n"
        '#EXT-X-STREAM-INF:BANDWIDTH=1328000,AVERAGE-BANDWIDTH=1328000,RESOLUTION=854x480,CODECS="avc1.640028,mp4a.40.2"\n'
        "480p/index.m3u8\n"
    )


# ---------------------------------------------------------------------------
# _encode_rung (subprocess.run mocked)
# ---------------------------------------------------------------------------


def _capture(cmd_holder, rc=0, stderr=""):
    class _Proc:
        def __init__(self):
            self.returncode = rc
            self.stderr = stderr

    def _run(cmd, **kw):
        cmd_holder.append({"cmd": list(cmd), "kw": kw})
        return _Proc()

    return _run


def test_encode_rung_1080p_sdr_golden_argv_and_cwd():
    calls = []
    with mock.patch.object(hls.subprocess, "run", _capture(calls)):
        hls._encode_rung("ffmpeg", Path("/src/master.mp4"),
                         hls.build_ladder(1920, 1080)[0], Path("/out/1080p"), 29.97, 6)
    assert calls == [{
        "cmd": [
            "ffmpeg", "-y", "-v", "error",
            "-i", "/src/master.mp4",
            "-vf", "scale=-2:1080",
            "-c:v", "libx265", "-tag:v", "hvc1",
            "-pix_fmt", "yuv420p",
            "-b:v", "6000k", "-maxrate", "9000k", "-bufsize", "12000k",
            "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
            "-c:a", "aac", "-b:a", "192k",
            "-f", "hls", "-hls_time", "6",
            "-hls_playlist_type", "vod",
            "-hls_segment_type", "fmp4",
            "-hls_fmp4_init_filename", "init.mp4",
            "-hls_segment_filename", "seg_%05d.m4s",
            "-hls_flags", "independent_segments",
            "index.m3u8",
        ],
        "kw": {"capture_output": True, "text": True, "cwd": Path("/out/1080p")},
    }]


def test_encode_rung_hdr_flags_spliced_between_sc_threshold_and_audio():
    calls = []
    with mock.patch.object(hls.subprocess, "run", _capture(calls)):
        hls._encode_rung("ffmpeg", Path("/src/m.mp4"),
                         hls.build_ladder(3840, 2160, hdr="hlg")[0], Path("/out/2160p"), None, 4)
    cmd = calls[0]["cmd"]
    assert cmd[cmd.index("-pix_fmt") + 1] == "yuv420p10le"
    sc, ca = cmd.index("-sc_threshold"), cmd.index("-c:a")
    assert cmd[sc + 2:ca] == [
        "-color_primaries", "bt2020",
        "-color_trc", "arib-std-b67",
        "-colorspace", "bt2020nc",
    ]
    # fps None -> default 24.0 -> gop 48
    assert cmd[cmd.index("-g") + 1] == "48"
    assert cmd[cmd.index("-b:v") + 1] == "12000k"
    assert cmd[cmd.index("-maxrate") + 1] == "18000k"
    assert cmd[cmd.index("-bufsize") + 1] == "24000k"


@pytest.mark.parametrize(
    "fps,gop",
    [(0, "48"), (0.0, "48"), (None, "48"), (12.0, "24"), (23.976, "48"), (0.1, "1")],
)
def test_encode_rung_gop_from_fps_or_default_24(fps, gop):
    calls = []
    with mock.patch.object(hls.subprocess, "run", _capture(calls)):
        hls._encode_rung("ff", Path("/s"), hls.build_ladder(1280, 720)[0], Path("/o"), fps, 4)
    cmd = calls[0]["cmd"]
    assert cmd[cmd.index("-g") + 1] == gop
    assert cmd[cmd.index("-keyint_min") + 1] == gop


def test_encode_rung_failure_muxerror_stderr_truncated_2000():
    calls = []
    with mock.patch.object(hls.subprocess, "run", _capture(calls, rc=3, stderr="E" * 2500)):
        with pytest.raises(MuxError) as ei:
            hls._encode_rung("ff", Path("/s"), hls.build_ladder(1280, 720)[0], Path("/o"), 24.0, 4)
    msg = str(ei.value)
    assert msg.startswith("ffmpeg failed for rung 720p (3): ")
    assert msg == "ffmpeg failed for rung 720p (3): " + "E" * 2000


# ---------------------------------------------------------------------------
# _verify_rung (probe_mp4 mocked)
# ---------------------------------------------------------------------------


def _probe(**over):
    base = {"video_codec": "h264", "width": 1280, "height": 720,
            "has_audio": True, "duration": 1.23456, "fps": 24.0}
    base.update(over)
    return base


def test_verify_rung_ok_golden_dict():
    with tempfile.TemporaryDirectory() as td:
        vd = Path(td)
        (vd / "init.mp4").write_bytes(b"x")
        for i in range(3):
            (vd / f"seg_{i:05d}.m4s").write_bytes(b"x")
        seen = {}
        def fake_probe(p):
            seen["path"] = p
            return _probe()
        with mock.patch.object(hls, "probe_mp4", fake_probe):
            result = hls._verify_rung(hls.build_ladder(1280, 720)[0], vd)
        assert seen["path"] == vd / "index.m3u8"
        assert list(result.keys()) == [
            "name", "vcodec", "width", "height", "bandwidth", "hdr", "segments", "duration",
        ]
        assert result == {
            "name": "720p", "vcodec": "h264", "width": 1280, "height": 720,
            "bandwidth": 3128000, "hdr": None, "segments": 3, "duration": 1.235,
        }


def test_verify_rung_problems_joined_in_order():
    with tempfile.TemporaryDirectory() as td:
        vd = Path(td)
        (vd / "init.mp4").write_bytes(b"x")
        (vd / "seg_00000.m4s").write_bytes(b"x")
        probe = _probe(video_codec="vp9", height=480, has_audio=False)
        with mock.patch.object(hls, "probe_mp4", lambda p: probe):
            with pytest.raises(MuxError) as ei:
                hls._verify_rung(hls.build_ladder(1280, 720)[0], vd)
        assert str(ei.value) == (
            "rung 720p failed verification: "
            "codec vp9 != h264; height 480 != 720; audio stream missing"
        )


def test_verify_rung_missing_init_and_segments_verbatim():
    with tempfile.TemporaryDirectory() as td:
        with mock.patch.object(hls, "probe_mp4", lambda p: _probe()):
            with pytest.raises(MuxError) as ei:
                hls._verify_rung(hls.build_ladder(1280, 720)[0], Path(td))
        assert str(ei.value) == "rung 720p failed verification: fMP4 init/segments missing"


def test_verify_rung_unknown_vcodec_keyerror_passthrough():
    with tempfile.TemporaryDirectory() as td:
        vd = Path(td)
        (vd / "init.mp4").write_bytes(b"x")
        (vd / "seg_00000.m4s").write_bytes(b"x")
        rung = {"name": "x", "vcodec": "vp9", "height": 1, "bandwidth": 1, "hdr": None}
        with mock.patch.object(hls, "probe_mp4", lambda p: _probe()):
            with pytest.raises(KeyError) as ei:
                hls._verify_rung(rung, vd)
        assert str(ei.value) == "'vp9'"


# ---------------------------------------------------------------------------
# package_hls (everything below the orchestration mocked)
# ---------------------------------------------------------------------------


def test_package_require_ffmpeg_fires_before_input_check():
    with tempfile.TemporaryDirectory() as td:
        with mock.patch.object(hls, "_require",
                               side_effect=MuxError("ffmpeg not found on PATH")):
            with pytest.raises(MuxError) as ei:
                hls.package_hls(Path(td) / "nope.mp4", Path(td) / "o")
        assert str(ei.value) == "ffmpeg not found on PATH"


def test_package_missing_input_verbatim():
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "nope.mp4"
        with mock.patch.object(hls, "_require", lambda t: t):
            with pytest.raises(MuxError) as ei:
                hls.package_hls(missing, Path(td) / "o")
        assert str(ei.value) == f"input not found: {missing}"


@pytest.mark.parametrize("probe_over", [{"width": 0}, {"height": 0}])
def test_package_no_video_stream_verbatim(probe_over):
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.mp4"
        src.write_bytes(b"x")
        probe = {"width": 1280, "height": 720, "fps": 24.0, "duration": 1.0}
        probe.update(probe_over)
        with mock.patch.object(hls, "_require", lambda t: t), \
             mock.patch.object(hls, "probe_mp4", lambda p: probe):
            with pytest.raises(MuxError) as ei:
                hls.package_hls(src, Path(td) / "o")
        assert str(ei.value) == f"no video stream in {src.resolve()}"


def test_package_bad_hdr_propagates_verbatim():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.mp4"
        src.write_bytes(b"x")
        with mock.patch.object(hls, "_require", lambda t: t), \
             mock.patch.object(hls, "probe_mp4",
                               lambda p: {"width": 1280, "height": 720, "fps": 24.0, "duration": 1.0}):
            with pytest.raises(MuxError) as ei:
                hls.package_hls(src, Path(td) / "o", hdr="dolby")
        assert str(ei.value) == "unknown hdr 'dolby'; expected one of ['hdr10', 'hlg']"


def test_package_summary_golden_and_passthrough():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "sub" / "in.mp4"
        src.parent.mkdir()
        src.write_bytes(b"x")
        outdir = Path(td) / "pkg"
        probe = {"width": 1280, "height": 720, "fps": 23.9761, "duration": 2.00001}
        seen = {}

        def fake_encode(ffmpeg, s, rung, vd, fps, hls_time):
            seen.setdefault("encode", []).append(
                {"ffmpeg": ffmpeg, "src": s, "fps": fps, "hls_time": hls_time,
                 "rung": rung["name"], "variant_dir": vd})

        def fake_verify(rung, vd):
            return {"name": rung["name"], "vcodec": rung["vcodec"],
                    "width": rung["width"], "height": rung["height"],
                    "bandwidth": rung["bandwidth"], "hdr": rung["hdr"],
                    "segments": 2, "duration": 2.0}

        with mock.patch.object(hls, "_require", lambda t: "FFBIN"), \
             mock.patch.object(hls, "probe_mp4", lambda p: probe), \
             mock.patch.object(hls, "_encode_rung", fake_encode), \
             mock.patch.object(hls, "_verify_rung", fake_verify):
            summary = hls.package_hls(str(src), outdir, hdr=None, hls_time=9)

        assert list(summary.keys()) == [
            "input", "source", "hdr", "hls_time", "master", "variants", "verified",
        ]
        assert summary["input"] == str(src.resolve())
        assert summary["source"] == {"width": 1280, "height": 720, "fps": 23.976, "duration": 2.0}
        assert summary["hdr"] is None
        assert summary["hls_time"] == 9
        assert summary["master"] == str(outdir / "master.m3u8")
        assert summary["verified"] is True
        assert [v["name"] for v in summary["variants"]] == ["720p", "480p"]
        # fps / hls_time passthrough into every rung encode
        assert [(c["fps"], c["hls_time"]) for c in seen["encode"]] == [(23.9761, 9), (23.9761, 9)]
        assert [c["variant_dir"] for c in seen["encode"]] == [outdir / "720p", outdir / "480p"]
        assert all(c["ffmpeg"] == "FFBIN" for c in seen["encode"])
        # master playlist written verbatim from the same rungs
        assert (outdir / "master.m3u8").read_text(encoding="utf-8") == (
            "#EXTM3U\n"
            "#EXT-X-VERSION:7\n"
            '#EXT-X-STREAM-INF:BANDWIDTH=3128000,AVERAGE-BANDWIDTH=3128000,RESOLUTION=1280x720,CODECS="avc1.640028,mp4a.40.2"\n'
            "720p/index.m3u8\n"
            '#EXT-X-STREAM-INF:BANDWIDTH=1328000,AVERAGE-BANDWIDTH=1328000,RESOLUTION=854x480,CODECS="avc1.640028,mp4a.40.2"\n'
            "480p/index.m3u8\n"
        )


# ---------------------------------------------------------------------------
# summary_json
# ---------------------------------------------------------------------------


def test_summary_json_sorted_indent2_unicode_passthrough_trailing_nl():
    assert hls.summary_json({"b": 1, "a": "中"}) == '{\n  "a": "中",\n  "b": 1\n}\n'


def test_summary_json_empty_dict():
    assert hls.summary_json({}) == "{}\n"
