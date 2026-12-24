# SPDX-License-Identifier: Apache-2.0
"""M4 dash.py module edge pins — second layer on test_m4_dash_boundaries.

Where the boundary file pins exact error messages, passthrough exception
types, the happy-path MPD golden, and the package_dash gate order, this
edge layer pins what is left: module face, formatting-function rounding
quirks (banker's rounding, subtick collapse), last-wins duplicate-tag
quirks, multi-codec AdaptationSet grouping order, per-codec RFC 6381
codec strings, and package_dash summary shape/rounding on multi-rung
bundles. ffprobe/subprocess are mocked — no ffmpeg, no network, no
weights. All expected values were probed against the real module first
(probe scripts: /tmp/wl338_0801b/probe_dash.py, probe_dash2.py).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from theama.inference import dash, hls, mux  # noqa: E402
from theama.inference.dash import (  # noqa: E402
    _format_fps,
    _iso_duration,
    _probe_mpd,
    _segment_timeline,
    package_dash,
    parse_master_playlist,
    parse_variant_playlist,
    render_mpd,
)
from theama.inference.mux import MuxError  # noqa: E402


# ---------------------------------------------------------- module face


def test_no___all___quirk():
    assert not hasattr(dash, "__all__")


def test_module_name_verbatim():
    assert dash.__name__ == "theama.inference.dash"


def test_public_names_golden():
    assert sorted(n for n in vars(dash) if not n.startswith("__")) == [
        "MuxError", "Path", "_PROBE_CODEC", "_TAG_TO_VCODEC", "_TIMESCALE",
        "_format_fps", "_iso_duration", "_probe_mpd", "_require",
        "_segment_timeline", "annotations", "codecs_string", "json",
        "package_dash", "parse_master_playlist", "parse_variant_playlist",
        "probe_mp4", "re", "render_mpd", "subprocess",
    ]


@pytest.mark.parametrize("name,stdlib", [
    ("json", json), ("re", re), ("subprocess", subprocess), ("Path", Path),
])
def test_stdlib_reexport_identity(name, stdlib):
    assert getattr(dash, name) is stdlib


def test_codecs_string_from_hls_identity():
    assert dash.codecs_string is hls.codecs_string


@pytest.mark.parametrize("name", ["MuxError", "_require", "probe_mp4"])
def test_mux_reexport_identity(name):
    assert getattr(dash, name) is getattr(mux, name)


import inspect  # noqa: E402


@pytest.mark.parametrize("fn,expected", [
    (dash.parse_variant_playlist, "(text: 'str', rung: 'str' = '?') -> 'dict'"),
    (dash.parse_master_playlist, "(text: 'str') -> 'list[dict]'"),
    (dash._segment_timeline, "(durations: 'list[float]') -> 'list[list[int]]'"),
    (dash.render_mpd, "(reps: 'list[dict]') -> 'str'"),
    (dash._probe_mpd, "(ffprobe: 'str', mpd_path: 'Path') -> 'None'"),
    (dash.package_dash, "(hls_dir: 'str | Path') -> 'dict'"),
    (dash._iso_duration, "(seconds: 'float') -> 'str'"),
    (dash._format_fps, "(fps: 'float') -> 'str'"),
])
def test_signatures_stringized(fn, expected):
    assert str(inspect.signature(fn)) == expected


def test_timescale_is_int_type():
    assert type(dash._TIMESCALE) is int


# ---------------------------------------------------------- _iso_duration


@pytest.mark.parametrize("value,expected", [
    (3600.0, "PT3600S"),
    (0.5, "PT0.5S"),
    (0.0000004, "PT0S"),        # subtick collapses to PT0S, no error
    (2.0000001, "PT2S"),        # 6-decimal round drops the fraction
    (1_000_000.25, "PT1000000.25S"),
])
def test_iso_duration_edge_formatting(value, expected):
    assert _iso_duration(value) == expected


# ------------------------------------------------------------ _format_fps


@pytest.mark.parametrize("value,expected", [
    (0.0, "0"),
    (59.94, "59.94"),
    (120.0, "120"),
    (-24.0, "-24"),             # no sign guard
    (25.5, "25.5"),
])
def test_format_fps_edge_formatting(value, expected):
    assert _format_fps(value) == expected


# -------------------------------------------------- parse_variant_playlist


def test_variant_mismatch_interpolates_custom_rung():
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist(
            '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXTINF:1.0,\ns0.m4s\n'
            "#EXTINF:2.0,\n", "480p"
        )
    assert str(ei.value) == "480p: 2 EXTINF entries vs 1 segment URIs"


def test_variant_missing_map_interpolates_custom_rung():
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist("#EXTM3U\n#EXTINF:1.0,\ns0.m4s\n", "480p")
    assert str(ei.value) == "480p: missing EXT-X-MAP (not an fMP4 variant)"


def test_variant_no_extinf_interpolates_custom_rung():
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist('#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n', "480p")
    assert str(ei.value) == "480p: no EXTINF entries"


def test_variant_target_duration_parsed_float():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXT-X-TARGETDURATION:4\n'
        "#EXTINF:4.0,\ns0.m4s\n"
    )
    assert v["target_duration"] == 4.0
    assert type(v["target_duration"]) is float
    assert type(v["durations"][0]) is float


def test_variant_garbage_targetduration_valueerror_passthrough():
    with pytest.raises(ValueError) as ei:
        parse_variant_playlist(
            '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXT-X-TARGETDURATION:abc\n'
            "#EXTINF:4.0,\ns0.m4s\n"
        )
    assert str(ei.value) == "could not convert string to float: 'abc'"
    assert not isinstance(ei.value, MuxError)


def test_variant_duplicate_map_last_wins_quirk():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="first.mp4"\n#EXT-X-MAP:URI="second.mp4"\n'
        "#EXTINF:1.0,\ns0.m4s\n"
    )
    assert v["init_uri"] == "second.mp4"


def test_variant_duplicate_targetduration_last_wins_quirk():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXT-X-TARGETDURATION:6\n'
        "#EXT-X-TARGETDURATION:4\n#EXTINF:1.0,\ns0.m4s\n"
    )
    assert v["target_duration"] == 4.0


def test_variant_crlf_tolerated():
    v = parse_variant_playlist(
        '#EXTM3U\r\n#EXT-X-MAP:URI="i.mp4"\r\n#EXTINF:1.0,\r\ns0.m4s\r\n'
    )
    assert v["init_uri"] == "i.mp4"
    assert v["segment_uris"] == ["s0.m4s"]
    assert v["durations"] == [1.0]


def test_variant_leading_whitespace_tolerated_quirk():
    # every line is stripped, so even the header may be indented
    v = parse_variant_playlist(
        '  #EXTM3U  \n#EXT-X-MAP:URI="i.mp4"\n#EXTINF:1.0,\ns0.m4s\n'
    )
    assert v["init_uri"] == "i.mp4"


def test_variant_return_key_order_golden():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXTINF:1.0,\ns0.m4s\n'
    )
    assert list(v.keys()) == [
        "init_uri", "segment_uris", "durations", "target_duration",
    ]


def test_variant_extinf_title_with_commas_parses():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="i.mp4"\n#EXTINF:1.5,a,b\ns0.m4s\n'
    )
    assert v["durations"] == [1.5]


# --------------------------------------------------- parse_master_playlist


def test_master_trailing_streaminf_rejected():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\n")
    assert str(ei.value) == "EXT-X-STREAM-INF without a following URI"


def test_master_comment_only_no_variants_verbatim():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist("#EXTM3U\n# just a comment\n")
    assert str(ei.value) == "no variants declared in master playlist"


def test_master_two_rungs_order_golden():
    declared = parse_master_playlist(
        '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=9,RESOLUTION=1280x720,'
        'CODECS="avc1.640028"\n720p/index.m3u8\n'
        '#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,'
        'CODECS="av01.0.08M"\n360p/index.m3u8\n'
    )
    assert declared == [
        {"name": "720p", "uri": "720p/index.m3u8", "bandwidth": 9,
         "width": 1280, "height": 720, "vcodec": "h264"},
        {"name": "360p", "uri": "360p/index.m3u8", "bandwidth": 1,
         "width": 640, "height": 360, "vcodec": "av1"},
    ]


def test_master_tag_without_dot_maps_h264():
    declared = parse_master_playlist(
        '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,'
        'CODECS="avc1"\n360p/index.m3u8\n'
    )
    assert declared[0]["vcodec"] == "h264"


def test_master_vp09_tag_rejected_verbatim():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,'
            'CODECS="vp09.00.10.08"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == "unrecognised video codec tag in 'vp09.00.10.08'"


def test_master_resolution_trailing_x_valueerror_passthrough():
    with pytest.raises(ValueError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360x,'
            'CODECS="avc1.640028"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == "invalid literal for int() with base 10: '360x'"
    assert not isinstance(ei.value, MuxError)


def test_master_resolution_uppercase_x_valueerror_passthrough():
    with pytest.raises(ValueError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640X360,'
            'CODECS="avc1.640028"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == "invalid literal for int() with base 10: '640X360'"
    assert not isinstance(ei.value, MuxError)


def test_master_unknown_extra_attribute_ignored():
    declared = parse_master_playlist(
        '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,'
        'CODECS="avc1.640028",EXTRA-K="v"\n360p/index.m3u8\n'
    )
    assert declared == [{
        "name": "360p", "uri": "360p/index.m3u8", "bandwidth": 1,
        "width": 640, "height": 360, "vcodec": "h264",
    }]


# ------------------------------------------------------- _segment_timeline


def test_timeline_triple_run_merges_to_r2():
    assert _segment_timeline([4.0, 4.0, 4.0]) == [[4000000, 2]]


def test_timeline_leading_pair_merges():
    assert _segment_timeline([1.5, 1.5, 4.0]) == [[1500000, 1], [4000000, 0]]


def test_timeline_empty_list_no_error_quirk():
    assert _segment_timeline([]) == []


def test_timeline_zero_duration_verbatim():
    with pytest.raises(MuxError) as ei:
        _segment_timeline([0.0])
    assert str(ei.value) == "non-positive segment duration 0.0"


def test_timeline_half_tick_bankers_rounding_rejected():
    # round(0.5) == 0 (round-half-even) at timescale 1e6
    with pytest.raises(MuxError) as ei:
        _segment_timeline([0.0000005])
    assert str(ei.value) == "non-positive segment duration 5e-07"


@pytest.mark.parametrize("d", [0.0000015, 0.0000025])
def test_timeline_subtick_bankers_rounding_to_two(d):
    # round(1.5) == 2 and round(2.5) == 2 (round-half-even)
    assert _segment_timeline([d]) == [[2, 0]]


# ------------------------------------------------------------- render_mpd

_REP = {"name": "720p", "vcodec": "h264", "width": 1280, "height": 720,
        "bandwidth": 3128000, "durations": [4.0, 4.0, 1.5]}


@pytest.mark.parametrize("vcodec,codecs", [
    ("h264", "avc1.640028,mp4a.40.2"),
    ("hevc", "hvc1.1.6.L123.90,mp4a.40.2"),
    ("av1", "av01.0.13M.10,mp4a.40.2"),
])
def test_mpd_codecs_attr_per_codec(vcodec, codecs):
    out = render_mpd([dict(_REP, vcodec=vcodec)])
    assert f'codecs="{codecs}"' in out


def test_mpd_multi_codec_first_appearance_grouping():
    reps = [
        dict(_REP),
        dict(_REP, name="540h", vcodec="hevc", height=540,
             bandwidth=2000000, durations=[4.0]),
        dict(_REP, name="360a", vcodec="av1", width=640, height=360,
             bandwidth=1000000, durations=[2.0, 2.0]),
    ]
    out = render_mpd(reps)
    opens = [ln for ln in out.splitlines() if ln.strip().startswith("<AdaptationSet")]
    assert [ln.split('id="')[1].split('"')[0] for ln in opens] == ["0", "1", "2"]
    rep_ids = [ln.split('id="')[1].split('"')[0]
               for ln in out.splitlines() if "Representation id" in ln]
    assert rep_ids == ["720p", "540h", "360a"]
    # every AdaptationSet gets exactly one Representation here
    assert out.count("<AdaptationSet") == 3
    assert 'mediaPresentationDuration="PT9.5S"' in out.splitlines()[1]
    assert 'minBufferTime="PT2S"' in out.splitlines()[1]


def test_mpd_same_codec_two_reps_share_one_adaptationset():
    out = render_mpd([
        dict(_REP),
        dict(_REP, name="480p", height=480, bandwidth=1500000,
             durations=[4.0]),
    ])
    assert out.count("<AdaptationSet") == 1
    assert out.count("<Representation id=") == 2


def test_mpd_framerate_attr_golden_line():
    out = render_mpd([dict(_REP, fps=30000 / 1001)])
    line = [ln for ln in out.splitlines() if "Representation id" in ln][0]
    assert line == (
        '      <Representation id="720p" bandwidth="3128000" '
        'width="1280" height="720" frameRate="29.97" '
        'codecs="avc1.640028,mp4a.40.2">'
    )


def test_mpd_timeline_r2_rendering():
    out = render_mpd([dict(_REP, durations=[4.0, 4.0, 4.0])])
    assert '            <S t="0" d="4000000" r="2"/>' in out


def test_mpd_no_reps_verbatim():
    with pytest.raises(MuxError) as ei:
        render_mpd([])
    assert str(ei.value) == "no representations to render"


# -------------------------------------------------------------- _probe_mpd


class _Proc:
    def __init__(self, returncode=0, stdout='{"streams":[{"codec_type":"video"}]}',
                 stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_probe_mpd_argv_and_cwd_golden():
    box = {}

    def run_rec(argv, **kw):
        box["argv"] = list(argv)
        box["kw"] = kw
        return _Proc()

    with mock.patch.object(dash.subprocess, "run", run_rec):
        _probe_mpd("/fake/ffprobe", Path("/x/y/manifest.mpd"))
    assert box["argv"] == [
        "/fake/ffprobe", "-v", "error",
        "-protocol_whitelist", "file,crypto,data",
        "-show_entries", "stream=codec_type",
        "-of", "json", "manifest.mpd",
    ]
    assert box["kw"]["cwd"] == Path("/x/y")
    assert box["kw"]["capture_output"] is True
    assert box["kw"]["text"] is True


def test_probe_mpd_streams_null_typeerror_passthrough():
    with mock.patch.object(
        dash.subprocess, "run",
        lambda *a, **k: _Proc(stdout='{"streams": null}'),
    ):
        with pytest.raises(TypeError) as ei:
            _probe_mpd("/f", Path("/x/manifest.mpd"))
    assert str(ei.value) == "'NoneType' object is not iterable"
    assert not isinstance(ei.value, MuxError)


def test_probe_mpd_video_second_stream_passes():
    with mock.patch.object(
        dash.subprocess, "run",
        lambda *a, **k: _Proc(
            stdout='{"streams":[{"codec_type":"audio"},'
                   '{"codec_type":"video"}]}'
        ),
    ):
        _probe_mpd("/f", Path("/x/manifest.mpd"))  # no raise


# ------------------------------------------------------------ package_dash

_MASTER2 = (
    '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=3128000,RESOLUTION=1280x720,'
    'CODECS="avc1.640028,mp4a.40.2"\n720p/index.m3u8\n'
    '#EXT-X-STREAM-INF:BANDWIDTH=1328000,RESOLUTION=640x360,'
    'CODECS="avc1.640028,mp4a.40.2"\n360p/index.m3u8\n'
)


def _variant_text(durations):
    body = "".join(
        f"#EXTINF:{d:.6f},\nseg_{i:05d}.m4s\n"
        for i, d in enumerate(durations)
    )
    return '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n' + body


def _bundle2(root, rungs):
    root.mkdir(parents=True, exist_ok=True)
    (root / "master.m3u8").write_text(_MASTER2, encoding="utf-8")
    for name, durations in rungs:
        d = root / name
        d.mkdir(exist_ok=True)
        (d / "index.m3u8").write_text(_variant_text(durations), encoding="utf-8")
        (d / "init.mp4").write_bytes(b"")
        for i in range(len(durations)):
            (d / f"seg_{i:05d}.m4s").write_bytes(b"")


def _fake_probe(widths):
    def probe(p):
        rung = "720p" if "720p" in str(p) else "360p"
        return {"video_codec": "h264", "width": widths[rung][0],
                "height": widths[rung][1], "fps": 24.0}
    return probe


def _install_fakes(monkeypatch, calls, probe_fn):
    monkeypatch.setattr(dash, "_require",
                        lambda tool: calls.append(("require", tool))
                        or "/fake/ffprobe")
    monkeypatch.setattr(dash, "probe_mp4",
                        lambda p: calls.append(("probe", p)) or probe_fn(p))
    monkeypatch.setattr(dash.subprocess, "run", lambda *a, **k: _Proc())


def test_package_summary_key_orders_golden(tmp_path, monkeypatch):
    calls = []
    _bundle2(tmp_path, [("720p", [4.0]), ("360p", [4.0])])
    _install_fakes(monkeypatch, calls, _fake_probe({"720p": (1280, 720),
                                                    "360p": (640, 360)}))
    s = package_dash(tmp_path)
    assert list(s.keys()) == [
        "hls_dir", "manifest", "representations", "duration", "verified",
    ]
    assert list(s["representations"][0].keys()) == [
        "name", "vcodec", "width", "height", "bandwidth", "segments",
        "duration",
    ]
    assert s["verified"] is True


def test_package_multi_rung_summary_and_probe_order(tmp_path, monkeypatch):
    calls = []
    _bundle2(tmp_path, [("720p", [0.1, 0.2, 0.3]), ("360p", [4.0, 4.0, 1.5555])])
    _install_fakes(monkeypatch, calls, _fake_probe({"720p": (1280, 720),
                                                    "360p": (640, 360)}))
    s = package_dash(tmp_path)
    assert s["representations"] == [
        {"name": "720p", "vcodec": "h264", "width": 1280, "height": 720,
         "bandwidth": 3128000, "segments": 3, "duration": 0.6},
        {"name": "360p", "vcodec": "h264", "width": 640, "height": 360,
         "bandwidth": 1328000, "segments": 3, "duration": 9.556},
    ]
    # round(9.5555, 3) == 9.556; duration is the max across representations
    assert s["duration"] == 9.556
    probe_paths = [p for kind, p in calls if kind == "probe"]
    assert probe_paths == [
        tmp_path / "720p" / "index.m3u8",
        tmp_path / "360p" / "index.m3u8",
    ]
    assert [t for kind, t in calls if kind == "require"] == ["ffprobe"]


def test_package_str_hls_dir_trailing_slash_normalized(tmp_path, monkeypatch):
    calls = []
    _bundle2(tmp_path, [("720p", [4.0]), ("360p", [4.0])])
    _install_fakes(monkeypatch, calls, _fake_probe({"720p": (1280, 720),
                                                    "360p": (640, 360)}))
    s = package_dash(str(tmp_path) + "/")
    assert s["hls_dir"] == str(tmp_path)
    assert s["manifest"] == str(tmp_path / "manifest.mpd")


def test_package_codec_mismatch_writes_no_manifest(tmp_path, monkeypatch):
    calls = []
    _bundle2(tmp_path, [("720p", [4.0]), ("360p", [4.0])])

    def bad_probe(p):
        return {"video_codec": "hevc", "width": 1280, "height": 720,
                "fps": 24.0}

    _install_fakes(monkeypatch, calls, bad_probe)
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == "720p: probed codec hevc != declared h264"
    # the mismatch gate fires before render: no half-shipped manifest
    assert not (tmp_path / "manifest.mpd").exists()
