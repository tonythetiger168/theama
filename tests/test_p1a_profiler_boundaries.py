# SPDX-License-Identifier: Apache-2.0
"""CPU boundary tests for the P1a profilers (scripts/pairs_stats.py and
scripts/scores_stats.py).

The per-script suites cover the happy paths; this file pins the edges they
leave unobserved:

* pairs_stats margin histogram — all five buckets with positive counts,
  lower-inclusive / upper-exclusive boundaries (0.5 lands in ``0.5_to_1``,
  2.0 lands in ``ge_2``), just-below-edge values, and rows without a
  numeric margin excluded from the stats (``margin`` stays None when no
  row carries one).
* scores_stats — ``error_kinds.top`` truncated to five entries while
  ``distinct`` keeps the true count, non-numeric / non-finite ``dims``
  values skipped, non-string ``reward`` tags ignored, and a bool
  ``overall`` rejected as incomplete instead of poisoning the stats.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = _load("pairs_stats")
ss = _load("scores_stats")


def _pair(prompt_id: str = "p1", win: str = "v/p1_a.mp4",
          lose: str = "v/p1_b.mp4", win_score: float = 3.0,
          lose_score: float = 2.0) -> dict:
    return {
        "prompt_id": prompt_id,
        "prompt": f"prompt for {prompt_id}",
        "win_video": win,
        "lose_video": lose,
        "win_score": win_score,
        "lose_score": lose_score,
        "margin": round(win_score - lose_score, 6),
    }


def test_margin_all_five_buckets_positive():
    rows = [
        _pair("a", win_score=1.2, lose_score=1.0),   # 0.2 -> lt_0.25
        _pair("b", win_score=2.4, lose_score=2.0),   # 0.4 -> 0.25_to_0.5
        _pair("c", win_score=2.7, lose_score=2.0),   # 0.7 -> 0.5_to_1
        _pair("d", win_score=3.5, lose_score=2.0),   # 1.5 -> 1_to_2
        _pair("e", win_score=6.0, lose_score=2.0),   # 4.0 -> ge_2
    ]
    buckets = ps.profile_pairs(rows)["margin"]["buckets"]
    assert buckets == {
        "lt_0.25": 1,
        "0.25_to_0.5": 1,
        "0.5_to_1": 1,
        "1_to_2": 1,
        "ge_2": 1,
    }


def test_margin_bucket_edges_are_lower_inclusive():
    rows = [
        _pair("a", win_score=2.5, lose_score=2.0),   # 0.5 -> 0.5_to_1
        _pair("b", win_score=4.0, lose_score=2.0),   # 2.0 -> ge_2
    ]
    buckets = ps.profile_pairs(rows)["margin"]["buckets"]
    assert buckets["0.5_to_1"] == 1
    assert buckets["0.25_to_0.5"] == 0
    assert buckets["ge_2"] == 1
    assert buckets["1_to_2"] == 0


def test_margin_bucket_just_below_edges():
    rows = [
        _pair("a", win_score=2.249, lose_score=2.0),  # 0.249 -> lt_0.25
        _pair("b", win_score=2.499, lose_score=2.0),  # 0.499 -> 0.25_to_0.5
        _pair("c", win_score=3.999, lose_score=2.0),  # 1.999 -> 1_to_2
    ]
    buckets = ps.profile_pairs(rows)["margin"]["buckets"]
    assert buckets == {
        "lt_0.25": 1,
        "0.25_to_0.5": 1,
        "0.5_to_1": 0,
        "1_to_2": 1,
        "ge_2": 0,
    }


def test_margin_stats_skip_rows_without_numeric_margin():
    rows = [
        _pair("p1"),
        {"prompt_id": "p2", "prompt": "no numeric fields"},
        {"prompt_id": "p3", "prompt": "x", "margin": "not-a-number"},
    ]
    profile = ps.profile_pairs(rows)
    assert profile["rows"] == 3
    assert profile["margin"]["count"] == 1
    # No numeric margin anywhere -> the whole margin block stays None.
    marginless = ps.profile_pairs([rows[1], rows[2]])
    assert marginless["rows"] == 2
    assert marginless["margin"] is None


def _score(prompt_id: str = "p1", video: str | None = None,
           overall: float = 3.0, dims: dict | None = None,
           reward: str | None = None) -> dict:
    row = {
        "prompt_id": prompt_id,
        "prompt": f"prompt for {prompt_id}",
        "video": video or f"v/{prompt_id}_a.mp4",
        "overall": overall,
        "dims": {"visual_quality": overall} if dims is None else dims,
    }
    if reward is not None:
        row["reward"] = reward
    return row


def test_error_kinds_top_truncated_to_five():
    rows = [
        {"prompt_id": f"p{i}", "prompt": "x", "video": f"v/{i}.mp4",
         "error": err}
        for i, err in enumerate(
            ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
        )
    ]
    kinds = ss.profile_scores(rows)["error_kinds"]
    assert kinds["distinct"] == 6
    assert kinds["max_single_error"] == 1
    # count desc then key asc: the five alphabetically first errors.
    assert list(kinds["top"].items()) == [
        ("alpha", 1), ("bravo", 1), ("charlie", 1), ("delta", 1),
        ("echo", 1),
    ]


def test_dims_skip_non_numeric_and_non_finite_values():
    rows = [
        _score("p1", dims={"visual_quality": 2.0, "motion": True}),
        _score("p1", video="v/p1_b.mp4",
               dims={"visual_quality": 4.0, "motion": "high"}),
        _score("p2", dims={"visual_quality": float("nan"),
                           "motion": float("inf")}),
    ]
    dims = ss.profile_scores(rows)["dims"]
    assert dims["visual_quality"] == {
        "count": 2, "mean": 3.0, "min": 2.0, "max": 4.0,
    }
    # Every motion value was a bool, str or non-finite: dim absent.
    assert "motion" not in dims


def test_non_string_reward_tag_ignored():
    rows = [
        _score("p1", reward="videoreward"),
        _score("p1", video="v/p1_b.mp4", reward=123),
        _score("p1", video="v/p1_c.mp4", reward=4.5),
        _score("p2"),  # untagged -> historical default
    ]
    rewards = ss.profile_scores(rows)["rewards"]
    # Non-string tags are ignored; the untagged row falls back to the
    # historical default — both land on "videoreward".
    assert rewards == {"videoreward": 2}


def test_bool_overall_is_incomplete_not_success():
    rows = [
        _score("p1", overall=3.0),
        {"prompt_id": "p2", "prompt": "x", "video": "v/bool.mp4",
         "overall": True},
    ]
    profile = ss.profile_scores(rows)
    assert profile["success_rows"] == 1
    assert profile["incomplete_rows"] == 1
    # The bool row must not poison the overall stats.
    assert profile["overall"]["count"] == 1
    assert profile["overall"]["mean"] == 3.0
