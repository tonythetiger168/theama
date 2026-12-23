# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for ``theama.data.dataset`` (M2 data pipeline).

Pure-CPU contract tests: no GPU, no network, no ffmpeg, no weights.
``__getitem__`` decode calls are stubbed at the module boundary so the
tensor-shaping contract is pinned without touching real media.
"""

import dataclasses
import inspect
import json

import numpy as np
import pytest
import torch

import theama.data.dataset as m
from theama.data.dataset import (
    AVSample,
    AVDataset,
    ManifestReport,
    ManifestRowError,
    check_source,
    load_manifest,
    parse_manifest_row,
)


def _row(**over):
    base = {"video": "v.mp4", "audio": "a.wav", "caption": "c", "source": "pexels:1"}
    base.update(over)
    return base


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _jsonl(tmp_path, rows, name="m.jsonl"):
    return _write(tmp_path, name, "\n".join(json.dumps(r) for r in rows) + "\n")


# ---------------------------------------------------------------- module face


class TestModuleFace:
    def test_no_all_quirk(self):
        assert not hasattr(m, "__all__")

    def test_module_name(self):
        assert m.__name__ == "theama.data.dataset"

    def test_forbidden_sources_golden(self):
        assert m.FORBIDDEN_SOURCES == ("minimax", "hailuo", "h3-", "ltx", "lightricks")
        assert isinstance(m.FORBIDDEN_SOURCES, tuple)

    def test_required_keys_golden(self):
        assert m.REQUIRED_KEYS == ("video", "audio", "caption", "source")

    def test_quality_flags_golden(self):
        assert m.QUALITY_FLAGS == ("burned_subtitles", "has_bgm", "music_only")

    def test_raw_snippet_constant(self):
        assert m._RAW_SNIPPET == 120
        assert isinstance(m._RAW_SNIPPET, int)

    def test_decoders_reexported_from_decode_module(self):
        assert m.decode_video.__module__ == "theama.data.decode"
        assert m.decode_audio.__module__ == "theama.data.decode"

    def test_avdataset_is_torch_dataset(self):
        assert issubclass(AVDataset, torch.utils.data.Dataset)


class TestSignatures:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("check_source", "(source: 'str') -> 'None'"),
            ("_snippet", "(raw: 'str') -> 'str'"),
            (
                "parse_manifest_row",
                "(obj: 'object', *, lineno: 'int', base_dir: 'Path', raw: 'str' = '') -> 'AVSample'",
            ),
            (
                "load_manifest",
                "(manifest_path: 'str | Path', *, strict: 'bool' = False) -> 'ManifestReport'",
            ),
        ],
    )
    def test_function_signature_strings(self, name, expected):
        assert str(inspect.signature(getattr(m, name))) == expected

    def test_avdataset_init_signature(self):
        assert str(inspect.signature(AVDataset.__init__)) == (
            "(self, manifest_path: 'str | Path', seconds: 'int' = 5, fps: 'int' = 24, "
            "sample_rate: 'int' = 44100, *, height: 'int' = 240, width: 'int' = 432, "
            "strict: 'bool' = False)"
        )

    def test_avdataset_getitem_signature(self):
        assert str(inspect.signature(AVDataset.__getitem__)) == "(self, idx: 'int') -> 'dict[str, object]'"

    def test_check_source_is_staticmethod(self):
        assert type(inspect.getattr_static(AVDataset, "check_source")).__name__ == "staticmethod"


# ------------------------------------------------------------------ AVSample


class TestAVSample:
    def test_dataclass_mutable(self):
        assert dataclasses.is_dataclass(AVSample)
        assert not AVSample.__dataclass_params__.frozen
        assert AVSample.__module__ == "theama.data.dataset"

    def test_field_names_order(self):
        assert [f.name for f in dataclasses.fields(AVSample)] == [
            "video_path",
            "audio_path",
            "caption",
            "source",
            "audio_caption",
            "burned_subtitles",
            "has_bgm",
            "music_only",
            "weight",
        ]

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("video_path", "Path"),
            ("audio_path", "Path"),
            ("caption", "str"),
            ("source", "str"),
            ("audio_caption", "str | None"),
            ("burned_subtitles", "bool | None"),
            ("has_bgm", "bool | None"),
            ("music_only", "bool | None"),
            ("weight", "float | None"),
        ],
    )
    def test_field_type_strings(self, name, expected):
        assert {f.name: f.type for f in dataclasses.fields(AVSample)}[name] == expected

    def test_defaults(self):
        fields = {f.name: f for f in dataclasses.fields(AVSample)}
        for name in ("video_path", "audio_path", "caption", "source"):
            assert fields[name].default is dataclasses.MISSING
        for name in ("audio_caption", "burned_subtitles", "has_bgm", "music_only", "weight"):
            assert fields[name].default is None
        assert all(f.default_factory is dataclasses.MISSING for f in dataclasses.fields(AVSample))

    def test_audio_text_prefers_audio_caption(self):
        s = AVSample("v", "a", "cap", "s:1", audio_caption="amb")
        assert s.audio_text == "amb"

    def test_audio_text_falls_back_to_caption(self):
        s = AVSample("v", "a", "cap", "s:1")
        assert s.audio_text == "cap"

    def test_audio_text_empty_string_falsy_fallback_quirk(self):
        s = AVSample("v", "a", "cap", "s:1", audio_caption="")
        assert s.audio_text == "cap"

    def test_flags_golden(self):
        s = AVSample("v", "a", "c", "s:1", burned_subtitles=False, has_bgm=True)
        assert s.flags() == {"burned_subtitles": False, "has_bgm": True, "music_only": None}

    def test_eq_by_value(self):
        a = AVSample("v", "a", "c", "s:1")
        b = AVSample("v", "a", "c", "s:1")
        assert a == b

    def test_ne_on_weight_flip(self):
        a = AVSample("v", "a", "c", "s:1", weight=0.5)
        b = AVSample("v", "a", "c", "s:1", weight=0.6)
        assert a != b

    def test_unhashable_exact(self):
        with pytest.raises(TypeError) as exc:
            hash(AVSample("v", "a", "c", "s:1"))
        assert str(exc.value) == "unhashable type: 'AVSample'"

    def test_repr_golden(self):
        s = parse_manifest_row(_row(), lineno=1, base_dir=m.Path("/base"))
        assert repr(s) == (
            "AVSample(video_path=PosixPath('/base/v.mp4'), audio_path=PosixPath('/base/a.wav'), "
            "caption='c', source='pexels:1', audio_caption=None, burned_subtitles=None, "
            "has_bgm=None, music_only=None, weight=None)"
        )


# ----------------------------------------------------------- ManifestRowError


class TestManifestRowError:
    def test_frozen_dataclass(self):
        assert dataclasses.is_dataclass(ManifestRowError)
        assert ManifestRowError.__dataclass_params__.frozen
        assert ManifestRowError.__module__ == "theama.data.dataset"

    def test_fields_and_default(self):
        fields = dataclasses.fields(ManifestRowError)
        assert [f.name for f in fields] == ["lineno", "kind", "message", "raw"]
        assert fields[3].default == ""

    def test_as_dict_golden(self):
        e = ManifestRowError(3, "schema", "key 'video' must be a non-empty string", "RAW")
        assert e.as_dict() == {
            "lineno": 3,
            "kind": "schema",
            "message": "key 'video' must be a non-empty string",
            "raw": "RAW",
        }

    def test_repr_golden(self):
        e = ManifestRowError(1, "json", "boom")
        assert repr(e) == "ManifestRowError(lineno=1, kind='json', message='boom', raw='')"

    def test_frozen_hashable(self):
        assert isinstance(hash(ManifestRowError(1, "json", "boom")), int)

    def test_frozen_assignment_exact(self):
        e = ManifestRowError(1, "json", "boom")
        with pytest.raises(dataclasses.FrozenInstanceError) as exc:
            e.lineno = 2
        assert str(exc.value) == "cannot assign to field 'lineno'"


# -------------------------------------------------------------- ManifestReport


class TestManifestReport:
    def test_fields_factories(self):
        fields = {f.name: f for f in dataclasses.fields(ManifestReport)}
        assert list(fields) == ["samples", "errors", "duplicates"]
        assert fields["samples"].default_factory is list
        assert fields["errors"].default_factory is list
        assert fields["duplicates"].default == 0

    def test_per_instance_lists(self):
        a, b = ManifestReport(), ManifestReport()
        a.samples.append("x")
        assert b.samples == []

    def test_summary_empty_golden(self):
        assert ManifestReport().summary() == {
            "samples": 0,
            "errors": 0,
            "duplicates": 0,
            "sources": {},
            "forbidden_rejected": 0,
        }

    def test_summary_sources_sorted(self):
        rep = ManifestReport(
            samples=[
                AVSample("v", "a", "c", "z:1"),
                AVSample("v2", "a", "c", "a:1"),
                AVSample("v3", "a", "c", "z:2"),
            ]
        )
        assert list(rep.summary()["sources"].items()) == [("a:1", 1), ("z:1", 1), ("z:2", 1)]

    def test_summary_audio_caption_key_conditional(self):
        with_ac = ManifestReport(samples=[AVSample("v", "a", "c", "s:1", audio_caption="amb")])
        assert with_ac.summary()["audio_caption"] == 1
        without = ManifestReport(samples=[AVSample("v", "a", "c", "s:1")])
        assert "audio_caption" not in without.summary()

    def test_summary_flags_block_conditional(self):
        plain = ManifestReport(samples=[AVSample("v", "a", "c", "s:1")])
        assert "flags" not in plain.summary()
        flagged = ManifestReport(samples=[AVSample("v", "a", "c", "s:1", has_bgm=True)])
        assert flagged.summary()["flags"]["has_bgm"] == {"true": 1, "false": 0, "unknown": 0}

    def test_summary_forbidden_rejected_counts_only_forbidden(self):
        rep = ManifestReport(
            errors=[
                ManifestRowError(1, "forbidden_source", "x"),
                ManifestRowError(2, "schema", "y"),
                ManifestRowError(3, "json", "z"),
            ]
        )
        assert rep.summary()["forbidden_rejected"] == 1


# --------------------------------------------------------------- check_source


class TestCheckSource:
    @pytest.mark.parametrize("bad", ["minimax", "hailuo", "h3-", "ltx", "lightricks"])
    def test_forbidden_exact_message(self, bad):
        with pytest.raises(ValueError) as exc:
            check_source(f"{bad}clip")
        assert str(exc.value) == f"forbidden training source (license red line): {bad}clip"

    @pytest.mark.parametrize("src", ["MINIMAX", "H3-X", "Ltx-V2", "LIGHTricks"])
    def test_case_insensitive(self, src):
        with pytest.raises(ValueError, match="forbidden training source"):
            check_source(src)

    def test_substring_anywhere_quirk(self):
        with pytest.raises(ValueError) as exc:
            check_source("pexels-minimax-mirror:9")
        assert str(exc.value) == "forbidden training source (license red line): pexels-minimax-mirror:9"

    def test_ok_returns_none(self):
        assert check_source("pexels:12345") is None

    def test_empty_string_passes(self):
        assert check_source("") is None

    def test_non_str_attribute_error_exact(self):
        with pytest.raises(AttributeError) as exc:
            check_source(123)
        assert str(exc.value) == "'int' object has no attribute 'lower'"


# -------------------------------------------------------------------- _snippet


class TestSnippet:
    def test_strips(self):
        assert m._snippet("  abc  ") == "abc"

    def test_exactly_120_unchanged(self):
        assert m._snippet("x" * 120) == "x" * 120

    def test_121_truncated_with_ellipsis(self):
        out = m._snippet("y" * 121)
        assert len(out) == 120
        assert out == "y" * 119 + "\u2026"

    def test_empty(self):
        assert m._snippet("   ") == ""

    def test_119_unchanged(self):
        assert m._snippet("z" * 119) == "z" * 119


# ---------------------------------------------------------- parse_manifest_row


class TestParseManifestRow:
    @pytest.mark.parametrize(
        "obj,typename",
        [([1, 2], "list"), ("s", "str"), (42, "int"), (None, "NoneType"), (1.5, "float"), (True, "bool")],
    )
    def test_non_dict_exact(self, obj, typename):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(obj, lineno=7, base_dir=m.Path("/b"))
        assert str(exc.value) == f"row must be a JSON object, got {typename}"

    def test_missing_keys_order_golden(self):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row({"video": "v"}, lineno=1, base_dir=m.Path("/b"))
        assert str(exc.value) == "missing required keys: ['audio', 'caption', 'source']"

    @pytest.mark.parametrize("bad", [123, "", "   ", None, ["x"], {"k": 1}, 1.5, True])
    def test_bad_video_values_exact(self, bad):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(video=bad), lineno=2, base_dir=m.Path("/b"))
        assert str(exc.value) == "key 'video' must be a non-empty string"

    def test_bad_audio_key_echo(self):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(audio=0), lineno=2, base_dir=m.Path("/b"))
        assert str(exc.value) == "key 'audio' must be a non-empty string"

    def test_values_stripped(self):
        s = parse_manifest_row(
            _row(video=" v.mp4 ", audio=" a.wav ", caption=" hi ", source=" pexels:1 "),
            lineno=1,
            base_dir=m.Path("/base"),
        )
        assert (str(s.video_path), str(s.audio_path), s.caption, s.source) == (
            "/base/v.mp4",
            "/base/a.wav",
            "hi",
            "pexels:1",
        )

    def test_unknown_keys_ignored(self):
        s = parse_manifest_row(_row(future_key=9, duration=3.5), lineno=1, base_dir=m.Path("/b"))
        assert s.source == "pexels:1"

    def test_relative_resolves_against_base_dir(self):
        s = parse_manifest_row(_row(), lineno=1, base_dir=m.Path("/base"))
        assert s.video_path == m.Path("/base/v.mp4")
        assert isinstance(s.video_path, m.Path)

    def test_absolute_path_passthrough(self):
        s = parse_manifest_row(_row(video="/abs/v.mp4"), lineno=1, base_dir=m.Path("/base"))
        assert s.video_path == m.Path("/abs/v.mp4")

    def test_forbidden_source_propagates(self):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(source="minimax-x"), lineno=3, base_dir=m.Path("/b"))
        assert str(exc.value) == "forbidden training source (license red line): minimax-x"

    def test_lineno_keyword_only_exact(self):
        with pytest.raises(TypeError) as exc:
            parse_manifest_row(_row(), 1, m.Path("/b"))
        assert str(exc.value) == "parse_manifest_row() takes 1 positional argument but 3 were given"

    @pytest.mark.parametrize("ac", ["", "  ", 123, ["x"], True])
    def test_audio_caption_bad_exact(self, ac):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(audio_caption=ac), lineno=1, base_dir=m.Path("/b"))
        assert str(exc.value) == "key 'audio_caption' must be a non-empty string or null"

    def test_audio_caption_stripped(self):
        s = parse_manifest_row(_row(audio_caption=" ac "), lineno=1, base_dir=m.Path("/b"))
        assert s.audio_caption == "ac"
        assert s.audio_text == "ac"

    @pytest.mark.parametrize("flag", ["burned_subtitles", "has_bgm", "music_only"])
    @pytest.mark.parametrize("bad", [1, "true", 0.5])
    def test_flag_bad_exact(self, flag, bad):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(**{flag: bad}), lineno=1, base_dir=m.Path("/b"))
        assert str(exc.value) == f"key {flag!r} must be a JSON boolean or null"

    def test_flags_stored(self):
        s = parse_manifest_row(
            _row(burned_subtitles=False, has_bgm=True, music_only=None), lineno=1, base_dir=m.Path("/b")
        )
        assert s.flags() == {"burned_subtitles": False, "has_bgm": True, "music_only": None}

    @pytest.mark.parametrize("bad", [True, False, "0.5", [0.5]])
    def test_weight_non_number_exact(self, bad):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(weight=bad), lineno=1, base_dir=m.Path("/b"))
        assert str(exc.value) == "key 'weight' must be a number in (0, 1] or null"

    @pytest.mark.parametrize(
        "bad,rendered", [(0, "0.0"), (-0.1, "-0.1"), (1.5, "1.5"), (2, "2.0")]
    )
    def test_weight_out_of_range_exact(self, bad, rendered):
        with pytest.raises(ValueError) as exc:
            parse_manifest_row(_row(weight=bad), lineno=1, base_dir=m.Path("/b"))
        assert str(exc.value) == f"key 'weight' must be in (0, 1], got {rendered}"

    def test_weight_int_coerced_to_float(self):
        s = parse_manifest_row(_row(weight=1), lineno=1, base_dir=m.Path("/b"))
        assert s.weight == 1.0
        assert isinstance(s.weight, float)

    def test_weight_valid_kept(self):
        s = parse_manifest_row(_row(weight=0.5), lineno=1, base_dir=m.Path("/b"))
        assert s.weight == 0.5


# --------------------------------------------------------------- load_manifest


class TestLoadManifest:
    def test_missing_file_exact(self, tmp_path):
        with pytest.raises(FileNotFoundError) as exc:
            load_manifest(tmp_path / "nope.jsonl")
        assert str(exc.value) == f"manifest not found: {tmp_path / 'nope.jsonl'}"

    def test_directory_treated_as_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError) as exc:
            load_manifest(tmp_path)
        assert str(exc.value) == f"manifest not found: {tmp_path}"

    def test_str_path_accepted(self, tmp_path):
        p = _jsonl(tmp_path, [_row()])
        rep = load_manifest(str(p))
        assert isinstance(rep, ManifestReport)
        assert len(rep.samples) == 1

    def test_blank_lines_skipped(self, tmp_path):
        p = _write(tmp_path, "blank.jsonl", "\n   \n\t\n")
        rep = load_manifest(p)
        assert rep.samples == []
        assert rep.errors == []
        assert rep.duplicates == 0

    def test_invalid_json_tolerant_collected(self, tmp_path):
        p = _write(tmp_path, "bad.jsonl", "{not json}\n")
        rep = load_manifest(p)
        assert rep.samples == []
        assert len(rep.errors) == 1
        err = rep.errors[0]
        assert (err.lineno, err.kind, err.raw) == (1, "json", "{not json}")

    def test_invalid_json_strict_raises_with_cause(self, tmp_path):
        p = _write(tmp_path, "bad.jsonl", "{not json}\n")
        with pytest.raises(ValueError) as exc:
            load_manifest(p, strict=True)
        assert str(exc.value) == (
            "manifest line 1: invalid JSON: Expecting property name enclosed in "
            "double quotes: line 1 column 2 (char 1)"
        )
        assert isinstance(exc.value.__cause__, json.JSONDecodeError)

    def test_schema_error_tolerant_kind(self, tmp_path):
        p = _jsonl(tmp_path, [_row(video=1)])
        rep = load_manifest(p)
        assert [(e.lineno, e.kind, e.message) for e in rep.errors] == [
            (1, "schema", "key 'video' must be a non-empty string")
        ]

    def test_schema_error_strict_exact(self, tmp_path):
        p = _jsonl(tmp_path, [_row(video=1)])
        with pytest.raises(ValueError) as exc:
            load_manifest(p, strict=True)
        assert str(exc.value) == "manifest line 1: key 'video' must be a non-empty string"
        assert isinstance(exc.value.__cause__, ValueError)

    def test_forbidden_tolerant_kind(self, tmp_path):
        p = _jsonl(tmp_path, [_row(source="minimax-x")])
        rep = load_manifest(p)
        assert rep.samples == []
        assert [(e.lineno, e.kind) for e in rep.errors] == [(1, "forbidden_source")]

    def test_forbidden_strict_exact(self, tmp_path):
        p = _jsonl(tmp_path, [_row(source="minimax-x")])
        with pytest.raises(ValueError) as exc:
            load_manifest(p, strict=True)
        assert str(exc.value) == "manifest line 1: forbidden training source (license red line): minimax-x"

    def test_duplicates_first_wins(self, tmp_path):
        rows = [
            _row(caption="c1", source="s:1"),
            _row(caption="c2", source="s:2"),
            _row(video="v2.mp4", caption="c3", source="s:3"),
        ]
        rep = load_manifest(_jsonl(tmp_path, rows))
        assert len(rep.samples) == 2
        assert rep.duplicates == 1
        assert [s.caption for s in rep.samples] == ["c1", "c3"]

    def test_duplicates_also_deduped_in_strict(self, tmp_path):
        rows = [_row(), _row()]
        rep = load_manifest(_jsonl(tmp_path, rows), strict=True)
        assert len(rep.samples) == 1
        assert rep.duplicates == 1

    def test_mixed_report_counts(self, tmp_path):
        rows = [
            _row(audio_caption="amb", burned_subtitles=False, has_bgm=True, weight=0.5),
            _row(caption="dup", source="pexels:2"),
            _row(video=3, source="s:9"),
            _row(video="v2.mp4", audio="a2.wav", caption="c2", source="h3-bad"),
            _row(video="v2.mp4", audio="a2.wav", caption="c2", source="pexels:3", music_only=None),
        ]
        rep = load_manifest(_jsonl(tmp_path, rows))
        assert len(rep.samples) == 2
        assert rep.duplicates == 1
        assert [(e.lineno, e.kind) for e in rep.errors] == [(3, "schema"), (4, "forbidden_source")]
        assert rep.summary() == {
            "samples": 2,
            "errors": 2,
            "duplicates": 1,
            "sources": {"pexels:1": 1, "pexels:3": 1},
            "forbidden_rejected": 1,
            "audio_caption": 1,
            "flags": {
                "burned_subtitles": {"true": 0, "false": 1, "unknown": 1},
                "has_bgm": {"true": 1, "false": 0, "unknown": 1},
                "music_only": {"true": 0, "false": 0, "unknown": 2},
            },
        }

    def test_error_raw_snippet_truncated(self, tmp_path):
        line = '{"video": 1, "pad": "' + "x" * 200 + '"}\n'
        rep = load_manifest(_write(tmp_path, "long.jsonl", line))
        assert len(rep.errors[0].raw) == 120
        assert rep.errors[0].raw.endswith("x\u2026")


# ------------------------------------------------------------------- AVDataset


class TestAVDataset:
    def test_init_defaults(self, tmp_path):
        ds = AVDataset(_jsonl(tmp_path, [_row()]))
        assert (ds.seconds, ds.fps, ds.sample_rate, ds.height, ds.width) == (5, 24, 44100, 240, 432)

    def test_init_custom(self, tmp_path):
        ds = AVDataset(_jsonl(tmp_path, [_row()]), seconds=3, fps=8, sample_rate=16000, height=64, width=96)
        assert (ds.seconds, ds.fps, ds.sample_rate, ds.height, ds.width) == (3, 8, 16000, 64, 96)

    def test_no_strict_attribute_quirk(self, tmp_path):
        ds = AVDataset(_jsonl(tmp_path, [_row()]), strict=True)
        assert not hasattr(ds, "strict")

    def test_manifest_path_coerced_to_path(self, tmp_path):
        p = _jsonl(tmp_path, [_row()])
        ds = AVDataset(str(p))
        assert ds.manifest_path == p
        assert isinstance(ds.manifest_path, m.Path)

    def test_report_wiring(self, tmp_path):
        p = _write(tmp_path, "mix.jsonl", json.dumps(_row()) + "\n{not json}\n" + json.dumps(_row()) + "\n")
        ds = AVDataset(p)
        assert len(ds.samples) == 1
        assert len(ds.errors) == 1
        assert ds.duplicates == 1
        assert len(ds) == 1

    def test_static_check_source(self):
        assert AVDataset.check_source("pexels:9") is None
        with pytest.raises(ValueError):
            AVDataset.check_source("h3-x")

    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            AVDataset(tmp_path / "zzz.jsonl")

    def test_strict_raises_on_bad_row(self, tmp_path):
        p = _write(tmp_path, "bad.jsonl", "{not json}\n")
        with pytest.raises(ValueError, match="manifest line 1: invalid JSON"):
            AVDataset(p, strict=True)


class TestGetItem:
    @pytest.fixture()
    def ds(self, tmp_path, monkeypatch):
        p = _jsonl(tmp_path, [_row(caption="hello")])
        d = AVDataset(p, seconds=2, fps=4, sample_rate=8000, height=8, width=12)
        monkeypatch.setattr(
            m,
            "decode_video",
            lambda path, fps, seconds, height, width: np.full(
                (seconds * fps, height, width, 3), 255, dtype=np.uint8
            ),
        )
        monkeypatch.setattr(
            m,
            "decode_audio",
            lambda path, sample_rate, seconds: np.full((2, sample_rate * seconds), 0.5, dtype=np.float32),
        )
        return d

    def test_keys_and_meta(self, ds):
        item = ds[0]
        assert sorted(item.keys()) == ["audio", "caption", "source", "video"]
        assert item["caption"] == "hello"
        assert item["source"] == "pexels:1"

    def test_video_shape_dtype_range(self, ds):
        v = ds[0]["video"]
        assert tuple(v.shape) == (3, 8, 8, 12)
        assert v.dtype == torch.float32
        assert float(v.min()) == 1.0
        assert float(v.max()) == 1.0

    def test_video_midscale_value(self, ds, monkeypatch):
        monkeypatch.setattr(
            m,
            "decode_video",
            lambda path, fps, seconds, height, width: np.full((1, height, width, 3), 64, dtype=np.uint8),
        )
        v = ds[0]["video"]
        assert torch.allclose(v, torch.full_like(v, 64 / 127.5 - 1.0))

    def test_audio_passthrough(self, ds):
        a = ds[0]["audio"]
        assert tuple(a.shape) == (2, 16000)
        assert a.dtype == torch.float32
        assert float(a.min()) == 0.5

    def test_defence_in_depth_source_recheck(self, ds):
        ds.samples[0].source = "ltx-evil"
        with pytest.raises(ValueError) as exc:
            ds[0]
        assert str(exc.value) == "forbidden training source (license red line): ltx-evil"
