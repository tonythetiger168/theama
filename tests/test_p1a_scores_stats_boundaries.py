# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/scores_stats.py (P1a scores profiler).

Happy paths live in test_p1a_scores_stats.py (prompt coverage, pairable
yield, duplicates double-case, overall/dims stats, error concentration,
deterministic stdout, --out). This file pins the edges that file leaves
open — every value below was first measured against the module (pin
observed quirks as-is, never the intended behaviour):

* an error tag wins over an otherwise complete success shape;
* ``overall=True`` is rejected by the explicit bool guard (observed);
* an int ``overall`` is accepted and float()-cast into the stats;
* a prompt seen only in incomplete rows counts as prompts_all_failed;
* non-string / empty prompt_id rows are incomplete and never enter
  unique_prompts or prompts_all_failed;
* duplicate scan counts every row beyond the first per (prompt_id,
  video) and only looks at success rows;
* dims that are not a dict, bool dims and non-finite dims are skipped,
  int dims are accepted and float()-cast;
* dims and rewards are emitted in sorted-key order;
* error_kinds keeps the five largest entries (count desc, key asc);
* CLI: a directory --scores exits 1, a missing --scores exits 2,
  --out is byte-identical to stdout, whitespace-only lines are skipped
  without counting as bad, and an empty file profiles to zeros.

All CPU: no GPU, network, or real weights.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "scores_stats", ROOT / "scripts" / "scores_stats.py"
)
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "scores_stats.py"), *args],
        capture_output=True, text=True,
    )


def _score(prompt_id: str = "p1", video: str = "v/a.mp4",
           overall: object = 3.0, **extra) -> dict:
    row = {"prompt_id": prompt_id, "prompt": "x", "video": video,
           "overall": overall}
    row.update(extra)
    return row


def test_error_tag_wins_over_complete_success_shape():
    # All four success keys valid, yet "error" present: error wins.
    profile = ss.profile_scores([_score(error="boom")])
    assert profile["success_rows"] == 0
    assert profile["error_rows"] == 1
    assert profile["incomplete_rows"] == 0
    assert profile["overall"] is None
    assert profile["error_kinds"]["distinct"] == 1


def test_bool_overall_rejected_observed():
    # isinstance(True, (int, float)) is True, so the explicit bool guard
    # is what keeps it out — pin the observed outcome.
    profile = ss.profile_scores([_score(overall=True)])
    assert profile["success_rows"] == 0
    assert profile["incomplete_rows"] == 1
    assert profile["overall"] is None


def test_int_overall_accepted_and_float_cast():
    profile = ss.profile_scores([_score(overall=3)])
    assert profile["success_rows"] == 1
    assert profile["overall"] == {
        "count": 1, "min": 3.0, "median": 3.0, "mean": 3.0, "max": 3.0,
    }


def test_incomplete_only_prompt_counts_all_failed():
    # unique_prompts covers any row with a non-empty string prompt_id,
    # so an incomplete-only prompt still surfaces as all_failed.
    profile = ss.profile_scores([
        {"prompt_id": "p9", "prompt": "missing video/overall"},
    ])
    assert profile["incomplete_rows"] == 1
    assert profile["unique_prompts"] == 1
    assert profile["prompts_all_failed"] == 1


def test_non_string_prompt_id_never_counted():
    # int prompt_id fails the success shape and the all_prompts filter,
    # but the row still counts toward rows/errors/rewards.
    profile = ss.profile_scores([
        {"prompt_id": 1, "prompt": "x", "video": "v/a.mp4",
         "overall": 2.0},
        {"prompt_id": 2, "prompt": "x", "video": "v/b.mp4",
         "error": "e"},
    ])
    assert profile["success_rows"] == 0
    assert profile["incomplete_rows"] == 1
    assert profile["error_rows"] == 1
    assert profile["unique_prompts"] == 0
    assert profile["prompts_all_failed"] == 0
    # Untagged rows fall back to the historical default reward.
    assert profile["rewards"] == {"videoreward": 2}


def test_empty_prompt_id_incomplete_and_not_all_failed():
    profile = ss.profile_scores([_score(prompt_id="")])
    assert profile["incomplete_rows"] == 1
    assert profile["unique_prompts"] == 0
    assert profile["prompts_all_failed"] == 0


def test_duplicate_counts_every_row_beyond_first():
    rows = [_score(video="v/d.mp4") for _ in range(3)]
    profile = ss.profile_scores(rows)
    assert profile["success_rows"] == 3
    assert profile["duplicate_scored_rows"] == 2
    # Still one prompt with three candidates.
    assert profile["candidates_per_prompt"] == {"3": 1}


def test_duplicate_scan_ignores_error_rows():
    profile = ss.profile_scores([
        _score(video="v/s.mp4"),
        {"prompt_id": "p1", "prompt": "x", "video": "v/s.mp4",
         "error": "decode failed"},
    ])
    assert profile["duplicate_scored_rows"] == 0
    assert profile["success_rows"] == 1
    assert profile["error_rows"] == 1


def test_dims_edge_mixture():
    profile = ss.profile_scores([
        _score(dims=["not", "a", "dict"]),
        _score(video="v/b.mp4",
               dims={"bool": True, "inf": float("inf"), "keep": 2}),
        _score(video="v/c.mp4", dims={"keep": 3}),
    ])
    # Only the int dims survive, float()-cast; list/bool/inf skipped.
    assert profile["dims"] == {
        "keep": {"count": 2, "mean": 2.5, "min": 2.0, "max": 3.0},
    }
    assert profile["success_rows"] == 3  # bad dims do not fail the row


def test_sorted_order_dims_and_rewards():
    profile = ss.profile_scores([
        _score(dims={"z": 1.0, "a": 2.0}, reward="beta"),
        _score(video="v/b.mp4", reward="alpha"),
    ])
    assert list(profile["dims"].keys()) == ["a", "z"]
    assert list(profile["rewards"].keys()) == ["alpha", "beta"]


def test_error_kinds_top_five_truncation_with_ties():
    rows = [{"prompt_id": "p", "prompt": "x", "video": "v",
             "error": f"e{i}"} for i in range(6)]
    kinds = ss.profile_scores(rows)["error_kinds"]
    assert kinds["distinct"] == 6
    assert len(kinds["top"]) == 5
    assert kinds["max_single_error"] == 1
    # Ties break by key asc after count desc.
    tied = ss.profile_scores(
        [{"prompt_id": "p", "prompt": "x", "video": "v", "error": "bb"}] * 2
        + [{"prompt_id": "p", "prompt": "x", "video": "v",
            "error": "aa"}] * 2
        + [{"prompt_id": "p", "prompt": "x", "video": "v",
            "error": "cc"}]
    )["error_kinds"]
    assert list(tied["top"].items()) == [("aa", 2), ("bb", 2), ("cc", 1)]
    assert tied["max_single_error"] == 2


def test_cli_edges(tmp_path):
    # Directory as --scores: OSError path exits 1 with stderr.
    proc = _run_cli("--scores", str(tmp_path))
    assert proc.returncode == 1
    assert proc.stderr.strip()

    # Missing required --scores: argparse exits 2.
    proc = _run_cli()
    assert proc.returncode == 2
    assert "--scores" in proc.stderr

    # --out is byte-identical to stdout (text + "\n" both ways);
    # whitespace-only lines are skipped, not counted bad.
    scores = tmp_path / "scores.jsonl"
    scores.write_text(
        json.dumps(_score(overall=1.0)) + "\n   \n"
        + json.dumps(_score(video="v/b.mp4", overall=2.0)) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "stats.json"
    proc = _run_cli("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 0
    assert out.read_bytes() == proc.stdout.encode()
    profile = json.loads(proc.stdout)
    assert profile["rows"] == 2
    assert profile["bad_json_lines"] == 0

    # Empty file is a valid profile of zeros.
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    proc = _run_cli("--scores", str(empty))
    assert proc.returncode == 0
    profile = json.loads(proc.stdout)
    assert profile["rows"] == 0
    assert profile["bad_json_lines"] == 0
    assert profile["overall"] is None
