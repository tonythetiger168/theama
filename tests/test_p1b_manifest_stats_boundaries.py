# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/manifest_stats.py (P1b data-engine profiler).

The base suite (tests/test_m2_manifest_stats.py) pins the happy path and
the 2.0 s duration-bucket edge. This module pins the remaining bucket
edges, values that are counted by the numeric stats but belong to no
bucket, bool values that pass the isinstance(int/float) gate, and the
source/caption filters' non-string corners.

All tests are pure-CPU against the pure profile function or the CLI;
no GPU, torch, diffusers, or network access is required.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "manifest_stats", ROOT / "scripts" / "manifest_stats.py"
)
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def test_duration_bucket_edges_lower_inclusive():
    """5.0/10.0/30.0 land in the *next* bucket (lower bound inclusive).

    Only the 2.0 edge was pinned by the base suite; these three edges
    were never asserted on the winning side before.
    """
    buckets = ms.profile_rows([
        {"duration_s": 5.0},
        {"duration_s": 10.0},
        {"duration_s": 30.0},
    ])["duration_s"]["buckets"]
    assert buckets == {
        "lt_2s": 0,
        "2_to_5s": 0,
        "5_to_10s": 1,
        "10_to_30s": 1,
        "ge_30s": 1,
    }


def test_duration_just_below_edges_fall_back():
    """Values just under each edge stay in the lower bucket."""
    buckets = ms.profile_rows([
        {"duration_s": 1.999},
        {"duration_s": 4.999},
        {"duration_s": 9.999},
        {"duration_s": 29.999},
    ])["duration_s"]["buckets"]
    assert buckets == {
        "lt_2s": 1,
        "2_to_5s": 1,
        "5_to_10s": 1,
        "10_to_30s": 1,
        "ge_30s": 0,
    }


def test_negative_duration_counted_but_bucketless():
    """A negative duration joins the numeric stats but no bucket.

    Pins the divergence ``sum(buckets) != count`` so a future change
    that silently clamps negatives into lt_2s is caught.
    """
    stats = ms.profile_rows([{"duration_s": -1.5}])["duration_s"]
    assert stats["count"] == 1
    assert stats["min"] == stats["max"] == -1.5
    assert sum(stats["buckets"].values()) == 0


def test_bool_duration_counts_as_seconds():
    """bool is an int subclass: True -> 1.0 s, False -> 0.0 s (lt_2s).

    Pins the isinstance quirk; unlike scores_stats dims (which skip
    bools), manifest_stats accepts them.
    """
    stats = ms.profile_rows([
        {"duration_s": True},
        {"duration_s": False},
    ])["duration_s"]
    assert stats["count"] == 2
    assert stats["max"] == 1.0
    assert stats["min"] == 0.0
    assert stats["buckets"]["lt_2s"] == 2


def test_bool_fps_stringified_key():
    """bool fps passes the numeric gate and becomes a 'True'/'False' key."""
    dist = ms.profile_rows([{"fps": True}, {"fps": False}, {"fps": 24.0}])["fps"]
    assert dist == {"True": 1, "False": 1, "24.0": 1}


def test_non_string_caption_is_missing():
    """Non-string captions (int, bool, list) never count as present."""
    profile = ms.profile_rows([
        {"caption": 123},
        {"caption": True},
        {"caption": ["a", "b"]},
        {"caption": 0},      # falsy int: still non-string, not "empty"
    ])
    assert profile["rows"] == 4
    assert profile["with_caption"] == 0
    assert profile["missing_caption"] == 4
    assert profile["caption_chars"] is None


def test_resolution_float_and_bool_corners():
    """Float width/height truncate via int(); bool width becomes 1."""
    res = ms.profile_rows([
        {"width": 432.9, "height": 240.7},
        {"width": True, "height": 240},
    ])["resolutions"]
    assert res == {"432x240": 1, "1x240": 1}


def test_source_none_excluded_and_false_stringified():
    """None is excluded from the mix; False stringifies and is not forbidden."""
    profile = ms.profile_rows([
        {"source": None},
        {"source": False},
        {"source": "pexels:1"},
    ])
    assert profile["rows"] == 3
    assert profile["sources"] == {"False": 1, "pexels:1": 1}
    assert profile["forbidden_sources"] == 0


def test_cli_bucket_edges_in_stdout():
    """CLI end-to-end: edge durations surface in stdout buckets (exit 0)."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        manifest = Path(td) / "av_manifest.jsonl"
        manifest.write_text(
            "\n".join(json.dumps({"duration_s": d})
                      for d in (5.0, 10.0, 30.0)) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "manifest_stats.py"),
             "--manifest", str(manifest)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        buckets = json.loads(proc.stdout)["duration_s"]["buckets"]
        assert buckets == {
            "lt_2s": 0,
            "2_to_5s": 0,
            "5_to_10s": 1,
            "10_to_30s": 1,
            "ge_30s": 1,
        }
