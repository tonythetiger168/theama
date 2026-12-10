# SPDX-License-Identifier: Apache-2.0
"""CPU boundary tests for scripts/joint_latents_stats.py (P1b cache profiler).

test_m2_joint_latents_stats.py covers the happy paths (row classification,
index gaps, shape mix, join view, CLI contract); this file pins the edges
it leaves unobserved:

* row classification precedence — an ``error`` key counts the row as an
  error row by *key presence* even when its value is None, and beats
  ``skipped`` when both are present; ``skipped`` is read by truthiness
  (``skipped: 0`` stays a success row, ``skipped: 1`` is skipped).
* index coverage — bool indices (True is an int subclass) and non-int
  indices are excluded from coverage instead of poisoning min/max/gaps.
* shape distribution — a bool element passes the int check (isinstance
  quirk pinned as observed), a string element rejects the whole shape,
  an empty list is a valid shape, and a non-list shape is ignored.
* distribution ordering — equal counts fall back to key ascending.
* join view — a duplicate index on either side collapses to one served
  index with the *last* row winning the caption comparison, and a missing
  caption on one side counts as a mismatch.
* seq_len stats — bool and string seq_len values are excluded while zero
  and negative integers remain valid samples.
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "joint_latents_stats", ROOT / "scripts" / "joint_latents_stats.py"
)
jls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jls)


def _jsonl(rows: list[dict]) -> str:
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def test_error_key_presence_and_skipped_truthiness():
    rows = [
        {"index": 0, "error": None},                     # key presence => error
        {"index": 1, "error": "oom", "skipped": True},   # error beats skipped
        {"index": 2, "skipped": 1},                      # truthy skipped
        {"index": 3, "skipped": 0},                      # falsy skipped: success
    ]
    av = jls.profile_caches(_jsonl(rows), "")["av"]
    assert av["rows"] == 4
    assert av["error_rows"] == 2
    assert av["skipped_rows"] == 1
    assert av["success_rows"] == 1


def test_index_coverage_excludes_bool_and_non_int():
    rows = [
        {"index": True},   # bool is an int subclass: must be excluded
        {"index": "5"},    # non-int index: excluded
        {"index": 7},      # the only counted index
        {"index": None},   # missing index: excluded
    ]
    index = jls.profile_caches(_jsonl(rows), "")["av"]["index"]
    assert index == {"rows": 1, "unique": 1, "duplicate_rows": 0,
                     "min": 7, "max": 7, "gaps": 0}


def test_shape_distribution_boundaries():
    rows = [
        {"index": 0, "video_shape": [1, True]},    # bool passes isinstance int
        {"index": 1, "video_shape": []},           # empty list is a valid shape
        {"index": 2, "video_shape": {"a": 1}},     # non-list: ignored
        {"index": 3, "video_shape": [1, "x"]},     # str element: rejected
        {"index": 4},                              # missing key: ignored
    ]
    shapes = jls.profile_caches(_jsonl(rows), "")["av"]["video_shapes"]
    assert shapes == {"[1, true]": 1, "[]": 1}


def test_distribution_equal_counts_fall_back_to_key_ascending():
    dist = jls._distribution(["b", "a", "c", "b", "a", "c", "z"])
    assert dist == {"a": 2, "b": 2, "c": 2, "z": 1}
    assert list(dist.keys()) == ["a", "b", "c", "z"]


def test_seq_len_excludes_bool_and_string_keeps_zero_and_negative():
    rows = [
        {"index": 0, "seq_len": True},    # bool excluded
        {"index": 1, "seq_len": "12"},    # string excluded
        {"index": 2, "seq_len": 0},       # zero is a valid sample
        {"index": 3, "seq_len": -3},      # negative is a valid sample
    ]
    seq_len = jls.profile_caches("", _jsonl(rows))["text"]["seq_len"]
    assert seq_len == {"count": 2, "min": -3.0, "median": -1.5,
                       "mean": -1.5, "max": 0.0}


def test_join_duplicate_index_last_row_wins():
    av = _jsonl([{"index": 0, "caption": "first"},
                 {"index": 0, "caption": "last"}])
    text = _jsonl([{"index": 0, "caption": "last"}])
    join = jls.profile_caches(av, text)["join"]
    assert join["av_indices"] == 1          # duplicate collapses to unique
    assert join["served_indices"] == 1
    assert join["caption_mismatch_rows"] == 0  # last row's caption compared


def test_join_missing_caption_one_side_counts_mismatch():
    av = _jsonl([{"index": 0, "caption": "cat"}])
    text = _jsonl([{"index": 0}])           # no caption key on the text side
    profile = jls.profile_caches(av, text)
    assert profile["join"]["served_indices"] == 1
    assert profile["join"]["caption_mismatch_rows"] == 1
    text_caps = profile["text"]["captions"]
    assert text_caps["rows"] == 0
    assert text_caps["length_chars"] is None


def test_skipped_and_error_rows_excluded_from_join():
    av = _jsonl([{"index": 0, "caption": "cat", "skipped": True},
                 {"index": 1, "caption": "cat"}])
    text = _jsonl([{"index": 0, "caption": "cat"},
                   {"index": 1, "caption": "cat", "error": "cuda"}])
    join = jls.profile_caches(av, text)["join"]
    assert join["av_indices"] == 1       # skipped av row dropped from join
    assert join["text_indices"] == 1     # error text row dropped from join
    assert join["served_indices"] == 0   # opposite sides drop opposite indices
    assert join["av_only_indices"] == 1  # index 1 served by av only
    assert join["text_only_indices"] == 1  # index 0 served by text only
    assert join["caption_mismatch_rows"] == 0
