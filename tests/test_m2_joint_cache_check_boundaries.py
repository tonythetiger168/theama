# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.data.joint_cache_check (module layer).

Base coverage (test_m2_check_joint_latents, test_m2_joint_gate_stats_consistency)
exercises the happy path through the CLI gate; this file pins the module's
own boundary semantics: public face, classification precedence, edge quirks.
All values were probed against the real module before pinning.
"""
from __future__ import annotations

import inspect
import json

import pytest

from theama.data import joint_cache_check as m
from theama.data.joint_cache_check import (
    JOIN_DROP_REASONS,
    PROFILE_KEYS,
    profile_manifest,
    zero_filled_dropped,
)

ALL_ZEROS = {
    "total_rows": 0,
    "bad_json_lines": 0,
    "error_rows": 0,
    "invalid_index_rows": 0,
    "model_mismatch_rows": 0,
    "kept_rows": 0,
    "skipped_rows": 0,
}


def counts(**over):
    out = dict(ALL_ZEROS)
    out.update(over)
    return out


# ---------------------------------------------------------------- module face

def test_all_golden():
    assert m.__all__ == [
        "PROFILE_KEYS",
        "JOIN_DROP_REASONS",
        "profile_manifest",
        "zero_filled_dropped",
    ]


def test_all_is_list():
    assert type(m.__all__) is list


def test_module_name():
    assert m.__name__ == "theama.data.joint_cache_check"


def test_no_eager_torch_import():
    # unlike the model/* and data/dataset modules, this one is stdlib-only
    assert not hasattr(m, "torch")


def test_json_reexport_identity():
    assert m.json is json


def test_profile_keys_golden():
    assert PROFILE_KEYS == (
        "total_rows",
        "bad_json_lines",
        "error_rows",
        "invalid_index_rows",
        "model_mismatch_rows",
        "kept_rows",
        "skipped_rows",
    )
    assert type(PROFILE_KEYS) is tuple


def test_join_drop_reasons_golden_and_sorted():
    assert JOIN_DROP_REASONS == (
        "caption_mismatch",
        "missing_av_row",
        "missing_keys",
        "missing_text_row",
        "skipped_av_row",
        "skipped_text_row",
    )
    assert type(JOIN_DROP_REASONS) is tuple
    assert list(JOIN_DROP_REASONS) == sorted(JOIN_DROP_REASONS)


@pytest.mark.parametrize(
    "fn",
    [m.profile_manifest, m.zero_filled_dropped],
)
def test_function_module(fn):
    assert fn.__module__ == "theama.data.joint_cache_check"


def test_profile_manifest_signature():
    assert str(inspect.signature(m.profile_manifest)) == (
        "(text: 'str', model: 'str') -> 'dict[str, int]'"
    )


def test_zero_filled_dropped_signature():
    assert str(inspect.signature(m.zero_filled_dropped)) == (
        "(dropped: 'dict[str, int]') -> 'dict[str, int]'"
    )


# ------------------------------------------------------- profile: empty input

def test_empty_text_all_zeros():
    assert profile_manifest("", "enc-v1") == ALL_ZEROS


def test_blank_lines_not_counted():
    assert profile_manifest("\n  \n\t\n", "enc-v1") == ALL_ZEROS


def test_result_key_order_matches_profile_keys():
    assert list(profile_manifest("", "m").keys()) == list(PROFILE_KEYS)


def test_result_values_all_int():
    result = profile_manifest('{"index": 1, "model": "m"}', "m")
    assert {type(v) for v in result.values()} == {int}


def test_fresh_dict_per_call():
    a = profile_manifest("", "m")
    b = profile_manifest("", "m")
    assert a == b and a is not b
    a["total_rows"] = 99
    assert profile_manifest("", "m") == ALL_ZEROS


# ------------------------------------------- profile: single-line classes

@pytest.mark.parametrize(
    "line,expected",
    [
        ('{"index": 3, "model": "enc-v1"}', counts(total_rows=1, kept_rows=1)),
        ("{not json", counts(total_rows=1, bad_json_lines=1)),
        ("[1, 2]", counts(total_rows=1, bad_json_lines=1)),
        ('"hello"', counts(total_rows=1, bad_json_lines=1)),
        ("42", counts(total_rows=1, bad_json_lines=1)),
        ("null", counts(total_rows=1, bad_json_lines=1)),
        ('{"index": 1, "error": "boom"}', counts(total_rows=1, error_rows=1)),
        ('{"index": 1.5, "model": "enc-v1"}', counts(total_rows=1, invalid_index_rows=1)),
        ('{"index": "7", "model": "enc-v1"}', counts(total_rows=1, invalid_index_rows=1)),
        ('{"index": true, "model": "enc-v1"}', counts(total_rows=1, invalid_index_rows=1)),
        ('{"model": "enc-v1"}', counts(total_rows=1, invalid_index_rows=1)),
        ('{"index": null, "model": "enc-v1"}', counts(total_rows=1, invalid_index_rows=1)),
        ('{"index": 2, "model": "enc-v2"}', counts(total_rows=1, model_mismatch_rows=1)),
        ('{"index": 2}', counts(total_rows=1, model_mismatch_rows=1)),
        ('{"index": 1, "model": 42}', counts(total_rows=1, model_mismatch_rows=1)),
        ('{"index": -5, "model": "enc-v1"}', counts(total_rows=1, kept_rows=1)),
        (
            '{"index": 99999999999999999999, "model": "enc-v1"}',
            counts(total_rows=1, kept_rows=1),
        ),
        (
            '{"index": 4, "model": "enc-v1", "skipped": true}',
            counts(total_rows=1, kept_rows=1, skipped_rows=1),
        ),
        (
            '{"index": 5, "model": "enc-v1", "skipped": false}',
            counts(total_rows=1, kept_rows=1),
        ),
        (
            '{"index": 6, "model": "enc-v1", "skipped": "yes"}',
            counts(total_rows=1, kept_rows=1, skipped_rows=1),
        ),
        (
            '{"index": 6, "model": "enc-v1", "skipped": 1}',
            counts(total_rows=1, kept_rows=1, skipped_rows=1),
        ),
    ],
)
def test_single_line_classification(line, expected):
    assert profile_manifest(line, "enc-v1") == expected


# ------------------------------------------------------ profile: precedence

def test_error_beats_invalid_index():
    line = '{"index": "x", "error": "e"}'
    assert profile_manifest(line, "enc-v1") == counts(total_rows=1, error_rows=1)


def test_error_beats_model_mismatch():
    line = '{"index": 1, "model": "enc-v2", "error": "e"}'
    assert profile_manifest(line, "enc-v1") == counts(total_rows=1, error_rows=1)


def test_invalid_index_beats_model_mismatch():
    line = '{"index": 1.5, "model": "enc-v2"}'
    assert profile_manifest(line, "enc-v1") == counts(total_rows=1, invalid_index_rows=1)


def test_skipped_not_counted_on_model_mismatch():
    line = '{"index": 1, "model": "other", "skipped": true}'
    assert profile_manifest(line, "m") == counts(total_rows=1, model_mismatch_rows=1)


def test_bool_zero_and_one_are_valid_indices():
    text = '{"index": 0, "model": "m"}\n{"index": 1, "model": "m"}'
    assert profile_manifest(text, "m") == counts(total_rows=2, kept_rows=2)


# --------------------------------------------------------- profile: quirks

def test_crlf_lines_split():
    text = '{"index": 1, "model": "m"}\r\n{"index": 2, "model": "m"}'
    assert profile_manifest(text, "m")["kept_rows"] == 2


def test_vertical_tab_splits_lines():
    # str.splitlines() splits on \x0b too
    text = '{"index": 1, "model": "m"}\x0b{"index": 2, "model": "m"}'
    assert profile_manifest(text, "m")["total_rows"] == 2


def test_bytes_input_passthrough_quirk():
    # bytes.splitlines + json.loads(bytes) both work — silently accepted
    assert profile_manifest(b'{"index": 1, "model": "m"}', "m") == counts(
        total_rows=1, kept_rows=1
    )


def test_non_string_model_param_compares_unequal():
    assert profile_manifest('{"index": 1, "model": "m"}', 42) == counts(
        total_rows=1, model_mismatch_rows=1
    )


def test_missing_model_arg_typeerror():
    with pytest.raises(TypeError) as exc:
        profile_manifest('{"index": 1, "model": "m"}')
    assert str(exc.value) == (
        "profile_manifest() missing 1 required positional argument: 'model'"
    )


def test_mixed_manifest_golden():
    lines = [
        '{"index": 3, "model": "enc-v1"}',
        "{not json",
        "[1, 2]",
        '"hello"',
        '{"index": 1, "error": "boom"}',
        '{"index": 1.5, "model": "enc-v1"}',
        '{"index": "7", "model": "enc-v1"}',
        '{"index": true, "model": "enc-v1"}',
        '{"model": "enc-v1"}',
        '{"index": null, "model": "enc-v1"}',
        '{"index": 2, "model": "enc-v2"}',
        '{"index": 2}',
        '{"index": 4, "model": "enc-v1", "skipped": true}',
        '{"index": 5, "model": "enc-v1", "skipped": false}',
        '{"index": 6, "model": "enc-v1", "skipped": "yes"}',
        '{"index": "x", "error": "e"}',
        '{"index": 1, "model": "enc-v2", "error": "e"}',
        '{"index": 1.5, "model": "enc-v2"}',
    ]
    assert profile_manifest("\n".join(lines), "enc-v1") == {
        "total_rows": 18,
        "bad_json_lines": 3,
        "error_rows": 3,
        "invalid_index_rows": 6,
        "model_mismatch_rows": 2,
        "kept_rows": 4,
        "skipped_rows": 2,
    }


# ------------------------------------------------------- zero_filled_dropped

def test_zfd_empty_golden():
    assert zero_filled_dropped({}) == {
        "caption_mismatch": 0,
        "missing_av_row": 0,
        "missing_keys": 0,
        "missing_text_row": 0,
        "skipped_av_row": 0,
        "skipped_text_row": 0,
    }


def test_zfd_partial_fill():
    result = zero_filled_dropped({"missing_av_row": 2})
    assert result["missing_av_row"] == 2
    assert result["missing_keys"] == 0
    assert len(result) == 6


def test_zfd_extra_keys_ignored():
    result = zero_filled_dropped({"missing_av_row": 2, "alien": 9})
    assert "alien" not in result
    assert len(result) == 6


def test_zfd_key_order_matches_reasons():
    assert list(zero_filled_dropped({"skipped_text_row": 1}).keys()) == list(
        JOIN_DROP_REASONS
    )


def test_zfd_float_value_truncated():
    assert zero_filled_dropped({"missing_av_row": 2.7})["missing_av_row"] == 2


def test_zfd_str_value_coerced():
    assert zero_filled_dropped({"missing_av_row": "3"})["missing_av_row"] == 3


def test_zfd_bool_value_becomes_int():
    result = zero_filled_dropped({"missing_keys": True})["missing_keys"]
    assert result == 1 and type(result) is int


def test_zfd_negative_value_preserved():
    assert zero_filled_dropped({"caption_mismatch": -3})["caption_mismatch"] == -3


def test_zfd_none_value_typeerror():
    with pytest.raises(TypeError) as exc:
        zero_filled_dropped({"missing_av_row": None})
    assert str(exc.value) == (
        "int() argument must be a string, a bytes-like object "
        "or a real number, not 'NoneType'"
    )


def test_zfd_none_input_attributeerror():
    with pytest.raises(AttributeError) as exc:
        zero_filled_dropped(None)
    assert str(exc.value) == "'NoneType' object has no attribute 'get'"


def test_zfd_input_dict_not_mutated():
    src = {"alien": 5}
    zero_filled_dropped(src)
    assert src == {"alien": 5}


def test_zfd_returns_fresh_dict():
    a = zero_filled_dropped({})
    b = zero_filled_dropped({})
    assert a == b and a is not b
