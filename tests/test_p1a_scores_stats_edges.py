# SPDX-License-Identifier: Apache-2.0
"""Edge pins for scripts/scores_stats.py (P1a scores.jsonl profiler).

This file complements tests/test_p1a_scores_stats_boundaries.py (branch
kimi/p1a-scores-stats-boundary-tests, blob 6dd8454b) — the two landed as
near-simultaneous independent drafts of the same idea, so this file was
rebased by pin-by-pin comparison and keeps only the edges that file does
NOT pin. Dropped as duplicates: error-tag-wins, bool overall/dim
rejection, incomplete-only/empty/non-string prompt_id coverage,
duplicate counting (success-only, beyond-first), dims edge mixture,
error_kinds top-five truncation, sorted dims/rewards order, and the CLI
edges (directory/missing --scores, --out byte-identity, whitespace-only
lines, empty file). Also dropped: the all-bad-lines CLI case, which the
base suite (test_p1a_scores_stats.py) already pins.

Pinned here for the first time:

* float("inf") / float("-inf") / str overall values are all rejected
  (the base suite pins NaN; the boundaries file pins bool and int);
* an empty video string fails the success shape while the prompt still
  counts toward unique_prompts and prompts_all_failed;
* a non-string reward tag is ignored by the rewards histogram while
  explicit string tags on other rows are still counted;
* candidates_per_prompt keeps distribution order (count desc, key asc);
* profile_scores returns exactly its 14 documented keys — "scores" and
  "bad_json_lines" exist only in the CLI wrapper's output;
* even-sample overall median and 3-decimal rounding (2.0004 -> 2.0);
* dims on an error row are never collected, even when well-formed.

All tests are CPU-only: no GPU, no network, no real weights.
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


def _write_scores(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _score(prompt_id: str = "p1", video: str | None = None,
           overall: object = 3.0, dims: object = None,
           reward: object = None) -> dict:
    row = {
        "prompt_id": prompt_id,
        "prompt": f"prompt for {prompt_id}",
        "video": video if video is not None else f"v/{prompt_id}_a.mp4",
        "overall": overall,
        "dims": {"visual_quality": 3.0} if dims is None else dims,
    }
    if reward is not None:
        row["reward"] = reward
    return row


def test_inf_and_string_overall_rejected():
    rows = [
        _score("p1", video="v/a.mp4", overall=float("inf")),
        _score("p1", video="v/b.mp4", overall=float("-inf")),
        _score("p1", video="v/c.mp4", overall="3.0"),
        _score("p2", video="v/d.mp4", overall=2.0),
    ]
    profile = ss.profile_scores(rows)
    assert profile["success_rows"] == 1
    assert profile["incomplete_rows"] == 3
    assert profile["overall"] == {
        "count": 1, "min": 2.0, "median": 2.0, "mean": 2.0, "max": 2.0,
    }
    # p1 has no successful candidate: it surfaces as all-failed.
    assert profile["unique_prompts"] == 2
    assert profile["prompts_all_failed"] == 1


def test_empty_video_fails_success_but_prompt_still_counted():
    rows = [
        # Empty video: not a success, but the prompt still exists.
        _score("p1", video=""),
        _score("p2", video="v/ok.mp4"),
    ]
    profile = ss.profile_scores(rows)
    assert profile["success_rows"] == 1
    assert profile["incomplete_rows"] == 1
    assert profile["unique_prompts"] == 2
    assert profile["prompts_all_failed"] == 1  # p1
    assert profile["prompts_single_candidate"] == 1  # p2


def test_non_string_reward_tag_ignored():
    rows = [
        _score("p1", video="v/a.mp4", reward=123),  # non-str ignored
        _score("p1", video="v/b.mp4", reward=None),  # explicit None: default
        _score("p2", video="v/c.mp4", reward="other-rm"),
    ]
    profile = ss.profile_scores(rows)
    # 123 is not a string and is dropped; None falls back to the
    # historical default; the explicit string tag is counted.
    assert profile["rewards"] == {"other-rm": 1, "videoreward": 1}


def test_candidates_per_prompt_order_count_desc_then_key_asc():
    rows = []
    for _ in range(3):  # three prompts with 1 candidate each
        rows.append(_score(f"s{len(rows)}", video=f"v/{len(rows)}.mp4"))
    rows.append(_score("duo", video="v/d1.mp4"))  # one prompt with 2
    rows.append(_score("duo", video="v/d2.mp4"))
    profile = ss.profile_scores(rows)
    # {"1": 3, "2": 1}: count desc first, then key asc on ties.
    assert list(profile["candidates_per_prompt"].items()) == [("1", 3),
                                                              ("2", 1)]


def test_profile_return_shape_has_no_main_only_keys():
    profile = ss.profile_scores([_score("p1")])
    assert set(profile.keys()) == {
        "rows", "success_rows", "error_rows", "incomplete_rows",
        "unique_prompts", "prompts_pairable", "prompts_single_candidate",
        "prompts_all_failed", "candidates_per_prompt",
        "duplicate_scored_rows", "overall", "dims", "rewards",
        "error_kinds",
    }
    # "scores" / "bad_json_lines" are injected by main(), not the pure fn.
    assert "scores" not in profile
    assert "bad_json_lines" not in profile


def test_overall_even_median_and_three_decimal_rounding():
    rows = [
        _score("p1", video="v/a.mp4", overall=1.0),
        _score("p1", video="v/b.mp4", overall=2.0),
        _score("p2", video="v/c.mp4", overall=2.0),
        _score("p2", video="v/d.mp4", overall=2.0004),
    ]
    overall = ss.profile_scores(rows)["overall"]
    assert overall["count"] == 4
    assert overall["median"] == 2.0  # (2.0 + 2.0) / 2
    assert overall["mean"] == 1.75  # 7.0004 / 4 rounded to 3 decimals
    assert overall["max"] == 2.0  # 2.0004 rounds to 2.0
    assert overall["min"] == 1.0


def test_dims_on_error_row_never_collected():
    rows = [
        {"prompt_id": "p1", "prompt": "x", "video": "v/e.mp4",
         "overall": 4.0, "dims": {"visual_quality": 4.0},
         "error": "scorer exploded"},
        _score("p2", video="v/ok.mp4", dims={"visual_quality": 1.5}),
    ]
    profile = ss.profile_scores(rows)
    assert profile["error_rows"] == 1
    assert profile["success_rows"] == 1
    # Only the success row contributes dims.
    assert profile["dims"] == {
        "visual_quality": {"count": 1, "mean": 1.5, "min": 1.5,
                           "max": 1.5},
    }
