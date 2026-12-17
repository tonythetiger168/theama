# SPDX-License-Identifier: Apache-2.0
"""M4 dash.py module boundary pins — complements test_m4_dash.py happy paths.

Pure-CPU boundary layer for the DASH manifest packager: exact error
messages, passthrough exception types (ValueError/KeyError/IndexError are
NOT wrapped in MuxError), formatting quirks, and the package_dash gate
order. ffprobe/subprocess are mocked — no ffmpeg, no network, no weights.
All expected values were probed against the real module first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from theama.inference import dash  # noqa: E402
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


# ---------- module constants ----------

def test_timescale_constant():
    assert dash._TIMESCALE == 1_000_000


def test_probe_codec_map_exact():
    assert dash._PROBE_CODEC == {"h264": "h264", "hevc": "hevc", "av1": "av1"}


def test_tag_to_vcodec_map_exact():
    assert dash._TAG_TO_VCODEC == {"avc1": "h264", "hvc1": "hevc", "av01": "av1"}


# ---------- _iso_duration ----------

@pytest.mark.parametrize("value,expected", [
    (0.0, "PT0S"),
    (4.10, "PT4.1S"),
    (0.000001, "PT0.000001S"),
    (2.50, "PT2.5S"),
    (13.5000001, "PT13.5S"),  # 6-decimal round + trailing-zero trim
])
def test_iso_duration_formatting_edges(value, expected):
    assert _iso_duration(value) == expected


def test_iso_duration_negative_passthrough_quirk():
    # no sign guard: negative seconds render straight through
    assert _iso_duration(-1.5) == "PT-1.5S"


# ---------- _format_fps ----------

@pytest.mark.parametrize("value,expected", [
    (24.0, "24"),
    (16.0, "16"),
    (23.976, "23.976"),
    (30000 / 1001, "29.97"),  # 3-decimal round, trailing zeros trimmed
])
def test_format_fps_edges(value, expected):
    assert _format_fps(value) == expected


# ---------- _segment_timeline ----------

def test_timeline_non_adjacent_equal_ticks_do_not_merge():
    assert _segment_timeline([4.0, 1.5, 4.0]) == [
        [4000000, 0], [1500000, 0], [4000000, 0],
    ]


def test_timeline_single_entry_no_repeat():
    assert _segment_timeline([2.0]) == [[2000000, 0]]


def test_timeline_negative_exact_message():
    with pytest.raises(MuxError) as ei:
        _segment_timeline([-1.0])
    assert str(ei.value) == "non-positive segment duration -1.0"


def test_timeline_subtick_duration_rounds_to_zero_exact_message():
    # 4e-7 s rounds to 0 ticks at timescale 1e6 -> rejected with the
    # original float interpolated in repr-shortened form
    with pytest.raises(MuxError) as ei:
        _segment_timeline([0.0000004])
    assert str(ei.value) == "non-positive segment duration 4e-07"


# ---------- parse_variant_playlist ----------

def test_variant_map_without_uri_uses_default_rung():
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist("#EXTM3U\n#EXT-X-MAP:noquote\n")
    assert str(ei.value) == "?: EXT-X-MAP without URI"


def test_variant_target_duration_absent_is_none():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n#EXTINF:4.0,\nseg_0.m4s\n'
    )
    assert sorted(v.keys()) == ["durations", "init_uri", "segment_uris",
                                "target_duration"]
    assert v["target_duration"] is None


def test_variant_extinf_without_comma_parses():
    v = parse_variant_playlist(
        '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n#EXTINF:4.0\nseg_0.m4s\n'
    )
    assert v["durations"] == [4.0]


def test_variant_extinf_non_numeric_raises_valueerror_not_muxerror():
    with pytest.raises(ValueError) as ei:
        parse_variant_playlist(
            '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n#EXTINF:abc,\nseg_0.m4s\n'
        )
    assert not isinstance(ei.value, MuxError)
    assert str(ei.value) == "could not convert string to float: 'abc'"


def test_variant_uri_lines_before_map_are_collected_quirk():
    # a bare URI line appearing BEFORE the EXT-X-MAP is still a segment URI
    v = parse_variant_playlist(
        '#EXTM3U\nseg_early.m4s\n#EXT-X-MAP:URI="i.mp4"\n#EXTINF:1.0,\n'
    )
    assert v["segment_uris"] == ["seg_early.m4s"]
    assert v["init_uri"] == "i.mp4"
    assert v["durations"] == [1.0]


def test_variant_count_mismatch_includes_early_uris():
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist(
            '#EXTM3U\nseg_early.m4s\n#EXT-X-MAP:URI="i.mp4"\n'
            "#EXTINF:1.0,\nseg_early.m4s\n"
        )
    assert str(ei.value) == "?: 1 EXTINF entries vs 2 segment URIs"


@pytest.mark.parametrize("text,rung,expected", [
    ("", "?", "?: not an m3u8 playlist"),
    ("hello\n", "?", "?: not an m3u8 playlist"),
    ("hello\n", "480p", "480p: not an m3u8 playlist"),
])
def test_variant_header_rejection_interpolates_rung(text, rung, expected):
    with pytest.raises(MuxError) as ei:
        parse_variant_playlist(text, rung)
    assert str(ei.value) == expected


# ---------- parse_master_playlist ----------

def test_master_missing_bandwidth_keyerror_passthrough():
    with pytest.raises(KeyError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:RESOLUTION=640x360,'
            'CODECS="avc1.640028"\n360p/index.m3u8\n'
        )
    assert ei.value.args == ("BANDWIDTH",)
    assert not isinstance(ei.value, MuxError)


def test_master_missing_resolution_valueerror_passthrough():
    with pytest.raises(ValueError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,CODECS="avc1.640028"\n'
            "360p/index.m3u8\n"
        )
    assert str(ei.value) == "invalid literal for int() with base 10: ''"
    assert not isinstance(ei.value, MuxError)


def test_master_resolution_without_separator_indexerror_passthrough():
    with pytest.raises(IndexError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=1280,'
            'CODECS="avc1.640028"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == "list index out of range"


def test_master_missing_codecs_exact_message():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist(
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360\n"
            "360p/index.m3u8\n"
        )
    assert str(ei.value) == "unrecognised video codec tag in ''"


def test_master_audio_first_codec_tag_rejected():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist(
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,"
            'CODECS="mp4a.40.2,avc1.640028"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == (
        "unrecognised video codec tag in 'mp4a.40.2,avc1.640028'"
    )


@pytest.mark.parametrize("tag,expected", [
    ("hvc1.2.4", "hevc"),
    ("av01.0.08M", "av1"),
])
def test_master_codec_tag_mapping(tag, expected):
    declared = parse_master_playlist(
        f'#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=9,RESOLUTION=1280x720,'
        f'CODECS="{tag}"\n720p/index.m3u8\n'
    )
    assert declared == [{
        "name": "720p", "uri": "720p/index.m3u8", "bandwidth": 9,
        "width": 1280, "height": 720, "vcodec": expected,
    }]


def test_master_uri_before_streaminf_exact_message():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist("#EXTM3U\n720p/index.m3u8\n")
    assert str(ei.value) == (
        "variant URI '720p/index.m3u8' without EXT-X-STREAM-INF"
    )


def test_master_double_streaminf_rejected():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist(
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\n"
            "#EXT-X-STREAM-INF:BANDWIDTH=2\n720p/index.m3u8\n"
        )
    assert str(ei.value) == "EXT-X-STREAM-INF without a following URI"


def test_master_quoted_bandwidth_valueerror_passthrough_quirk():
    # the attribute regex keeps the quotes on quoted values; int() then
    # fails on the quote characters themselves
    with pytest.raises(ValueError) as ei:
        parse_master_playlist(
            '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH="abc",RESOLUTION=640x360,'
            'CODECS="avc1.640028"\n360p/index.m3u8\n'
        )
    assert str(ei.value) == "invalid literal for int() with base 10: '\"abc\"'"
    assert not isinstance(ei.value, MuxError)


def test_master_nested_variant_name_kept():
    declared = parse_master_playlist(
        '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=640x360,'
        'CODECS="avc1.640028"\na/b/index.m3u8\n'
    )
    assert declared[0]["name"] == "a/b"
    assert declared[0]["uri"] == "a/b/index.m3u8"


def test_master_empty_input_exact_message():
    with pytest.raises(MuxError) as ei:
        parse_master_playlist("")
    assert str(ei.value) == "not an m3u8 master playlist"


# ---------- render_mpd ----------

_REP = {"name": "720p", "vcodec": "h264", "width": 1280, "height": 720,
        "bandwidth": 3128000, "durations": [4.0, 4.0, 1.5]}


@pytest.mark.parametrize("maker", [
    lambda r: r,                       # fps key absent
    lambda r: dict(r, fps=None),       # explicit None
    lambda r: dict(r, fps=0),          # falsy zero
])
def test_mpd_framerate_attr_absent_without_truthy_fps(maker):
    assert "frameRate" not in render_mpd([maker(dict(_REP))])


def test_mpd_presentation_duration_is_max_across_reps():
    reps = [dict(_REP), dict(_REP, name="480p", height=480,
                             bandwidth=1328000, durations=[4.0])]
    out = render_mpd(reps)
    head = out.splitlines()[1]
    assert 'mediaPresentationDuration="PT9.5S"' in head
    assert 'maxSegmentDuration="PT4S"' in head
    assert '<Period id="0" duration="PT9.5S">' in out


def test_mpd_single_rep_single_timeline_golden():
    assert render_mpd([dict(_REP)]) == (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
        'mediaPresentationDuration="PT9.5S" maxSegmentDuration="PT4S" '
        'minBufferTime="PT2S" '
        'profiles="urn:mpeg:dash:profile:isoff-live:2011">\n'
        '  <Period id="0" duration="PT9.5S">\n'
        '    <AdaptationSet id="0" contentType="video" '
        'mimeType="video/mp4" segmentAlignment="true" startWithSAP="1">\n'
        '      <Representation id="720p" bandwidth="3128000" '
        'width="1280" height="720" codecs="avc1.640028,mp4a.40.2">\n'
        '        <SegmentTemplate timescale="1000000" startNumber="0" '
        'initialization="720p/init.mp4" '
        'media="720p/seg_$Number%05d$.m4s">\n'
        '          <SegmentTimeline>\n'
        '            <S t="0" d="4000000" r="1"/>\n'
        '            <S d="1500000"/>\n'
        '          </SegmentTimeline>\n'
        '        </SegmentTemplate>\n'
        '      </Representation>\n'
        '    </AdaptationSet>\n'
        '  </Period>\n'
        '</MPD>\n'
    )


def test_mpd_rep_name_not_xml_escaped_quirk():
    out = render_mpd([dict(_REP, name='720p<odd>&"')])
    assert '<Representation id="720p<odd>&"" bandwidth="3128000"' in out


# ---------- package_dash gates (mocked ffprobe) ----------

_MASTER = (
    '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=3128000,RESOLUTION=1280x720,'
    'CODECS="avc1.640028,mp4a.40.2"\n720p/index.m3u8\n'
)
_VARIANT = (
    '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n'
    "#EXTINF:4.000000,\nseg_00000.m4s\n"
    "#EXTINF:4.000000,\nseg_00001.m4s\n"
    "#EXTINF:1.500000,\nseg_00002.m4s\n"
)
_PROBE_OK = {"video_codec": "h264", "width": 1280, "height": 720,
             "fps": 24.0}


def _bundle(root: Path) -> None:
    (root / "720p").mkdir(parents=True)
    (root / "master.m3u8").write_text(_MASTER, encoding="utf-8")
    (root / "720p" / "index.m3u8").write_text(_VARIANT, encoding="utf-8")
    (root / "720p" / "init.mp4").write_bytes(b"")
    for i in range(3):
        (root / "720p" / f"seg_0000{i}.m4s").write_bytes(b"")


class _Proc:
    def __init__(self, returncode=0, stdout='{"streams":[{"codec_type":"video"}]}',
                 stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _install_fakes(monkeypatch, calls, probe_ret=None, run_impl=None):
    monkeypatch.setattr(
        dash, "_require",
        lambda tool: calls.setdefault("require", []).append(tool)
        or "/fake/ffprobe",
    )
    monkeypatch.setattr(
        dash, "probe_mp4",
        lambda p: calls.setdefault("probe", []).append(p)
        or (probe_ret or _PROBE_OK),
    )
    def _run(argv, **kw):
        calls.setdefault("run", []).append((argv, kw))
        return (run_impl or _Proc)()
    monkeypatch.setattr(dash.subprocess, "run", _run)


def test_package_require_ffprobe_before_master_check(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls)
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == (
        f"{tmp_path}: master.m3u8 not found — run package_hls first"
    )
    assert calls["require"] == ["ffprobe"]  # tool gate precedes file gate


def test_package_missing_variant_index(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls)
    (tmp_path / "master.m3u8").write_text(_MASTER, encoding="utf-8")
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == "720p: index.m3u8 missing"


def test_package_missing_init_segment(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls)
    _bundle(tmp_path)
    (tmp_path / "720p" / "init.mp4").unlink()
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == "720p: init segment init.mp4 missing on disk"


def test_package_missing_segments_count_and_first(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls)
    _bundle(tmp_path)
    (tmp_path / "720p" / "seg_00000.m4s").unlink()
    (tmp_path / "720p" / "seg_00001.m4s").unlink()
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == (
        "720p: 2 segments missing on disk (first: seg_00000.m4s)"
    )


def test_package_codec_mismatch_exact(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls,
                   probe_ret=dict(_PROBE_OK, video_codec="hevc"))
    _bundle(tmp_path)
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == "720p: probed codec hevc != declared h264"


def test_package_resolution_mismatch_exact(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls,
                   probe_ret=dict(_PROBE_OK, width=640, height=480))
    _bundle(tmp_path)
    with pytest.raises(MuxError) as ei:
        package_dash(tmp_path)
    assert str(ei.value) == "720p: probed 640x480 != declared 1280x720"


def test_package_success_summary_calls_and_written_mpd(tmp_path, monkeypatch):
    calls = {}
    _install_fakes(monkeypatch, calls)
    _bundle(tmp_path)
    summary = package_dash(tmp_path)
    assert summary == {
        "hls_dir": str(tmp_path),
        "manifest": str(tmp_path / "manifest.mpd"),
        "representations": [{
            "name": "720p", "vcodec": "h264", "width": 1280, "height": 720,
            "bandwidth": 3128000, "segments": 3, "duration": 9.5,
        }],
        "duration": 9.5,
        "verified": True,
    }
    assert calls["require"] == ["ffprobe"]
    # the variant playlist (not an mp4) is what gets probe_mp4'd
    assert calls["probe"] == [tmp_path / "720p" / "index.m3u8"]
    argv, kw = calls["run"][0]
    assert argv == ["/fake/ffprobe", "-v", "error",
                    "-protocol_whitelist", "file,crypto,data",
                    "-show_entries", "stream=codec_type",
                    "-of", "json", "manifest.mpd"]
    assert kw["capture_output"] is True and kw["text"] is True
    assert kw["cwd"] == tmp_path
    written = (tmp_path / "manifest.mpd").read_text(encoding="utf-8")
    assert written == render_mpd([dict(_REP, fps=24.0)])


# ---------- _probe_mpd ----------

def test_probe_mpd_failure_truncates_stderr_to_2000(monkeypatch):
    monkeypatch.setattr(
        dash.subprocess, "run",
        lambda *a, **k: _Proc(returncode=1, stdout="", stderr="E" * 2500),
    )
    with pytest.raises(MuxError) as ei:
        _probe_mpd("/fake/ffprobe", Path("/x/manifest.mpd"))
    msg = str(ei.value)
    assert msg == "ffprobe could not parse manifest.mpd: " + "E" * 2000
    assert len(msg) == 2038


@pytest.mark.parametrize("stdout", [
    '{"streams":[{"codec_type":"audio"}]}',  # audio-only
    "{}",                                     # streams key absent
])
def test_probe_mpd_no_video_stream_exact(monkeypatch, stdout):
    monkeypatch.setattr(
        dash.subprocess, "run",
        lambda *a, **k: _Proc(returncode=0, stdout=stdout),
    )
    with pytest.raises(MuxError) as ei:
        _probe_mpd("/fake/ffprobe", Path("/x/manifest.mpd"))
    assert str(ei.value) == "manifest.mpd: no video stream visible to ffprobe"


def test_probe_mpd_bad_json_passthrough(monkeypatch):
    import json
    monkeypatch.setattr(
        dash.subprocess, "run",
        lambda *a, **k: _Proc(returncode=0, stdout="not json"),
    )
    with pytest.raises(json.JSONDecodeError) as ei:
        _probe_mpd("/fake/ffprobe", Path("/x/manifest.mpd"))
    assert str(ei.value) == "Expecting value: line 1 column 1 (char 0)"
