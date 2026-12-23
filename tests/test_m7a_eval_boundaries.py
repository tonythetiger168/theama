# SPDX-License-Identifier: Apache-2.0
"""Boundary-pinning tests for theama.image.eval (M7a T2I eval-set loader).

Base coverage (test_m7a.py / test_m7a_script_split.py) exercises the happy
path against the real seed set plus a few rejection cases. This file pins the
module's exact boundary semantics instead: constants, dataclass contract,
verbatim error messages, strip / lineno / ordering quirks. All values were
probed against the real module before writing. Pure CPU: no GPU, no network,
no model weights, no ffmpeg.
"""

import dataclasses
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.image import eval as ieval  # noqa: E402
from theama.image.eval import (  # noqa: E402
    REQUIRED_KEYS,
    SCRIPT_VALUES,
    T2IEvalPrompt,
    _parse_row,
    load_t2i_eval,
    summarize_t2i_eval,
)


def _row(**over):
    base = {"id": "i", "category": "c", "prompt": "p", "expected_text": "e"}
    base.update(over)
    return base


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _line(obj):
    return json.dumps(obj) + "\n"


# ---------------------------------------------------------------------------
# module face
# ---------------------------------------------------------------------------

def test_module_has_no___all__():
    assert not hasattr(ieval, "__all__")


def test_required_keys_golden():
    assert REQUIRED_KEYS == ("id", "category", "prompt", "expected_text")
    assert type(REQUIRED_KEYS) is tuple


def test_script_values_golden():
    assert SCRIPT_VALUES == ("hans", "hant")
    assert type(SCRIPT_VALUES) is tuple


@pytest.mark.parametrize("name,expected", [
    ("_parse_row", "(obj: 'object', *, lineno: 'int') -> 'T2IEvalPrompt'"),
    ("load_t2i_eval", "(path: 'str | Path') -> 'list[T2IEvalPrompt]'"),
    ("summarize_t2i_eval", "(prompts: 'list[T2IEvalPrompt]') -> 'dict'"),
])
def test_function_signatures_stringized(name, expected):
    # module uses `from __future__ import annotations` → stringized annotations
    assert str(inspect.signature(getattr(ieval, name))) == expected


def test_module_dunder():
    assert ieval.__name__ == "theama.image.eval"
    assert T2IEvalPrompt.__module__ == "theama.image.eval"


def test_parse_row_lineno_is_keyword_only():
    with pytest.raises(TypeError) as excinfo:
        _parse_row(_row(), 2)
    assert str(excinfo.value) == "_parse_row() takes 1 positional argument but 2 were given"


# ---------------------------------------------------------------------------
# T2IEvalPrompt dataclass contract
# ---------------------------------------------------------------------------

def test_dataclass_markers():
    assert dataclasses.is_dataclass(T2IEvalPrompt)
    assert T2IEvalPrompt.__dataclass_params__.frozen is True


def test_field_names_and_order():
    assert [f.name for f in dataclasses.fields(T2IEvalPrompt)] == [
        "id", "category", "prompt", "expected_text", "script",
    ]


def test_field_types_stringized():
    types = [f.type for f in dataclasses.fields(T2IEvalPrompt)]
    assert types == ["str", "str", "str", "str", "str | None"]


def test_field_defaults():
    fs = dataclasses.fields(T2IEvalPrompt)
    assert all(f.default is dataclasses.MISSING for f in fs[:4])
    assert fs[4].default is None
    assert all(f.default_factory is dataclasses.MISSING for f in fs)


def test_repr_golden():
    p = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    assert repr(p) == (
        "T2IEvalPrompt(id='a', category='c', prompt='p', "
        "expected_text='e', script=None)"
    )


def test_repr_golden_with_script():
    p = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e", script="hant")
    assert repr(p) == (
        "T2IEvalPrompt(id='a', category='c', prompt='p', "
        "expected_text='e', script='hant')"
    )


def test_positional_construction_order():
    p = T2IEvalPrompt("i", "c", "p", "e", "hans")
    assert (p.id, p.category, p.prompt, p.expected_text, p.script) == (
        "i", "c", "p", "e", "hans")


def test_script_default_none():
    p = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    assert p.script is None


def test_eq_by_value_and_ne_on_script():
    a = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    assert a == T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    assert a != T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e", script="hans")


def test_frozen_hashable():
    a = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    assert hash(a) == hash(T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e"))
    assert len({a, a}) == 1


def test_frozen_assign_raises_verbatim():
    p = T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")
    with pytest.raises(dataclasses.FrozenInstanceError) as excinfo:
        p.id = "x"
    assert str(excinfo.value) == "cannot assign to field 'id'"


# ---------------------------------------------------------------------------
# _parse_row
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [42, "s", [1], None, 3.5, True])
def test_parse_row_non_dict_verbatim(obj):
    with pytest.raises(ValueError) as excinfo:
        _parse_row(obj, lineno=7)
    assert str(excinfo.value) == "line 7: row must be a JSON object"


def test_parse_row_missing_three_keys_order_verbatim():
    with pytest.raises(ValueError) as excinfo:
        _parse_row({"id": "x"}, lineno=3)
    assert str(excinfo.value) == (
        "line 3: missing required keys: ['category', 'prompt', 'expected_text']")


@pytest.mark.parametrize("key", ["id", "category", "prompt", "expected_text"])
def test_parse_row_missing_single_key_verbatim(key):
    obj = _row()
    del obj[key]
    with pytest.raises(ValueError) as excinfo:
        _parse_row(obj, lineno=3)
    assert str(excinfo.value) == f"line 3: missing required keys: ['{key}']"


@pytest.mark.parametrize("bad", [123, "", "   ", None, ["x"], {"k": 1}, 1.5, True])
def test_parse_row_bad_value_verbatim(bad):
    with pytest.raises(ValueError) as excinfo:
        _parse_row(_row(id=bad), lineno=9)
    assert str(excinfo.value) == "line 9: key 'id' must be a non-empty string"


@pytest.mark.parametrize("key", ["category", "prompt", "expected_text"])
def test_parse_row_bad_value_per_key_verbatim(key):
    with pytest.raises(ValueError) as excinfo:
        _parse_row(_row(**{key: 0}), lineno=9)
    assert str(excinfo.value) == f"line 9: key '{key}' must be a non-empty string"


def test_parse_row_tab_and_newline_count_as_blank():
    with pytest.raises(ValueError) as excinfo:
        _parse_row(_row(id="\t\n"), lineno=9)
    assert str(excinfo.value) == "line 9: key 'id' must be a non-empty string"


def test_parse_row_strips_all_four_values():
    row = _parse_row(
        {"id": "  x  ", "category": " c", "prompt": "p  ", "expected_text": "\te\n"},
        lineno=1,
    )
    assert row == T2IEvalPrompt(id="x", category="c", prompt="p", expected_text="e")


def test_parse_row_unknown_keys_ignored():
    row = _parse_row(_row(future={"k": 1}, other=[1, 2]), lineno=1)
    assert row == T2IEvalPrompt(id="i", category="c", prompt="p", expected_text="e")
    assert not hasattr(row, "future")


def test_parse_row_inner_whitespace_preserved():
    row = _parse_row(_row(prompt="a  b\tc"), lineno=1)
    assert row.prompt == "a  b\tc"


@pytest.mark.parametrize("bad", ["HANS", "hant2", "", "  ", 1, ["hans"], True])
def test_parse_row_bad_script_verbatim(bad):
    with pytest.raises(ValueError) as excinfo:
        _parse_row(_row(script=bad), lineno=5)
    assert str(excinfo.value) == "line 5: key 'script' must be one of ['hans', 'hant']"


def test_parse_row_script_none_passes():
    row = _parse_row(_row(script=None), lineno=5)
    assert row.script is None


def test_parse_row_script_stripped():
    row = _parse_row(_row(script=" hans "), lineno=5)
    assert row.script == "hans"


@pytest.mark.parametrize("script", ["hans", "hant"])
def test_parse_row_script_both_values_accepted(script):
    row = _parse_row(_row(script=script), lineno=5)
    assert row.script == script


# ---------------------------------------------------------------------------
# load_t2i_eval
# ---------------------------------------------------------------------------

def test_load_missing_file_verbatim(tmp_path):
    missing = tmp_path / "nope.jsonl"
    with pytest.raises(FileNotFoundError) as excinfo:
        load_t2i_eval(missing)
    assert str(excinfo.value) == f"T2I eval set not found: {missing}"


def test_load_directory_path_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        load_t2i_eval(tmp_path)
    assert str(excinfo.value) == f"T2I eval set not found: {tmp_path}"


def test_load_accepts_str_path(tmp_path):
    path = _write(tmp_path, "good.jsonl", _line(_row(id="a")))
    rows = load_t2i_eval(str(path))
    assert type(rows) is list
    assert rows == [T2IEvalPrompt(id="a", category="c", prompt="p", expected_text="e")]


def test_load_row_type(tmp_path):
    path = _write(tmp_path, "t.jsonl", _line(_row()))
    assert type(load_t2i_eval(path)[0]) is T2IEvalPrompt


def test_load_blank_and_whitespace_lines_skipped_lineno_verbatim(tmp_path):
    path = _write(
        tmp_path, "blank.jsonl",
        "\n   \n" + _line(_row(id="a")) + "\n{bad json\n",
    )
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value).startswith(
        "line 5: invalid JSON: Expecting property name enclosed in double quotes")


def test_load_invalid_json_verbatim(tmp_path):
    path = _write(tmp_path, "bad.jsonl", "{nope\n")
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value).startswith(
        "line 1: invalid JSON: Expecting property name enclosed in double quotes")


@pytest.mark.parametrize("lit", ["42", '"str"', "[1,2]", "null", "true", "3.5"])
def test_load_json_literal_rows_verbatim(tmp_path, lit):
    path = _write(tmp_path, "lit.jsonl", lit + "\n")
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 1: row must be a JSON object"


def test_load_empty_file_verbatim(tmp_path):
    path = _write(tmp_path, "empty.jsonl", "")
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == f"T2I eval set is empty: {path}"


def test_load_whitespace_only_file_is_empty(tmp_path):
    path = _write(tmp_path, "ws.jsonl", "\n  \n\t\n")
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == f"T2I eval set is empty: {path}"


def test_load_duplicate_id_lineno_verbatim(tmp_path):
    lines = [_line(_row(id=f"i{n}")) for n in range(3)]
    lines.append(_line(_row(id="i1")))
    path = _write(tmp_path, "dup.jsonl", "".join(lines))
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 4: duplicate prompt id: i1"


def test_load_duplicate_after_strip_quirk(tmp_path):
    # ids are stripped before dedup → "x" and " x " collide
    path = _write(
        tmp_path, "dups.jsonl",
        _line(_row(id="x")) + _line(_row(id=" x ")),
    )
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 2: duplicate prompt id: x"


def test_load_order_preserved(tmp_path):
    path = _write(
        tmp_path, "ord.jsonl",
        _line(_row(id="z9", future={"k": 1})) + _line(_row(id="a1")),
    )
    assert [r.id for r in load_t2i_eval(path)] == ["z9", "a1"]


def test_load_cjk_roundtrip(tmp_path):
    path = _write(
        tmp_path, "cjk.jsonl",
        json.dumps({"id": "c1", "category": "海報",
                    "prompt": "海報上寫「測試」", "expected_text": "測試"},
                   ensure_ascii=False) + "\n",
    )
    assert load_t2i_eval(path)[0] == T2IEvalPrompt(
        id="c1", category="海報", prompt="海報上寫「測試」", expected_text="測試")


def test_load_non_utf8_raises_unicode_decode_error(tmp_path):
    path = tmp_path / "badenc.jsonl"
    path.write_bytes(
        b'{"id": "a", "category": "c", "prompt": "p", "expected_text": "\xff\xfe"}\n')
    with pytest.raises(UnicodeDecodeError):
        load_t2i_eval(path)


def test_load_nan_constant_rejected_as_non_string(tmp_path):
    # json.loads accepts the NaN constant by default → value is float → rejected
    path = _write(
        tmp_path, "nan.jsonl",
        '{"id": NaN, "category": "c", "prompt": "p", "expected_text": "e"}\n',
    )
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 1: key 'id' must be a non-empty string"


def test_load_whitespace_only_id_rejected(tmp_path):
    path = _write(tmp_path, "wsid.jsonl", _line(_row(id="  ")))
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 1: key 'id' must be a non-empty string"


def test_load_int_expected_text_rejected(tmp_path):
    path = _write(tmp_path, "int.jsonl", _line(_row(expected_text=5)))
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 1: key 'expected_text' must be a non-empty string"


def test_load_bad_script_tag_via_loader_verbatim(tmp_path):
    path = _write(tmp_path, "badtag.jsonl", _line(_row(script="Hant")))
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 1: key 'script' must be one of ['hans', 'hant']"


def test_load_script_tag_roundtrip(tmp_path):
    path = _write(
        tmp_path, "tag.jsonl",
        _line(_row(id="s1", script="hans")) + _line(_row(id="s2", script="hant")),
    )
    rows = load_t2i_eval(path)
    assert [r.script for r in rows] == ["hans", "hant"]


def test_load_late_error_keeps_no_partial_state(tmp_path):
    # a failure mid-file raises; nothing is returned or cached
    path = _write(
        tmp_path, "late.jsonl",
        _line(_row(id="ok")) + _line(_row(id="bad", category="")),
    )
    with pytest.raises(ValueError) as excinfo:
        load_t2i_eval(path)
    assert str(excinfo.value) == "line 2: key 'category' must be a non-empty string"


# ---------------------------------------------------------------------------
# summarize_t2i_eval
# ---------------------------------------------------------------------------

def test_summarize_empty_golden():
    assert summarize_t2i_eval([]) == {
        "prompts": 0, "categories": {}, "with_expected_text": 0}


def test_summarize_keys_and_order():
    summary = summarize_t2i_eval([])
    assert list(summary.keys()) == ["prompts", "categories", "with_expected_text"]
    assert type(summary["categories"]) is dict


def test_summarize_categories_sorted():
    rows = [
        T2IEvalPrompt(id="1", category="zebra", prompt="p", expected_text="e"),
        T2IEvalPrompt(id="2", category="apple", prompt="p", expected_text="e"),
        T2IEvalPrompt(id="3", category="zebra", prompt="p", expected_text="e"),
    ]
    summary = summarize_t2i_eval(rows)
    assert list(summary["categories"].items()) == [("apple", 1), ("zebra", 2)]
    assert summary["prompts"] == 3


def test_summarize_with_expected_text_counts_truthy():
    # frozen dataclass is constructible with an empty expected_text; the
    # counter uses truthiness, not key presence
    rows = [
        T2IEvalPrompt(id="1", category="c", prompt="p", expected_text="e"),
        T2IEvalPrompt(id="2", category="c", prompt="p", expected_text=""),
    ]
    assert summarize_t2i_eval(rows)["with_expected_text"] == 1


def test_summarize_script_tag_not_counted():
    rows = [
        T2IEvalPrompt(id="1", category="c", prompt="p", expected_text="e", script="hans"),
        T2IEvalPrompt(id="2", category="c", prompt="p", expected_text="e"),
    ]
    summary = summarize_t2i_eval(rows)
    assert summary == {
        "prompts": 2, "categories": {"c": 2}, "with_expected_text": 2}


def test_summarize_does_not_mutate_input():
    rows = [T2IEvalPrompt(id="1", category="c", prompt="p", expected_text="e")]
    summarize_t2i_eval(rows)
    assert rows == [T2IEvalPrompt(id="1", category="c", prompt="p", expected_text="e")]
