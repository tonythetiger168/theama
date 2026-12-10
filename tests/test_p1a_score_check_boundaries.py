# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for P1a scores preflight (reward/score_check.py +
scripts/check_scores.py) — edges the base suite (test_p1a_score_check.py)
does not cover.

Base covers: happy path + order, error-row precedence over missing_keys,
missing/mistyped keys (no overall, str/bool overall, empty video, non-dict
row), NaN/±Inf, reward_mismatch with a foreign *string* tag, bad-JSON
counting, determinism, CLI clean/reject/missing-file/--reward, and the
make_pref_pairs fail-fast wiring.

Pinned here for the first time (all values probed against the module
before writing — 先實測後落稿):

  1. error beats reward_mismatch — a foreign-tagged *failure* row under
     an active --reward filter still classifies score_failed (root-cause
     precedence covers the fourth reason too).
  2. rewards histogram counts dropped rows — an error row's tag stays
     visible in the histogram (visibility into mixed-scorer files even
     when the row itself is unusable).
  3. non-string reward tag — excluded from the histogram (only str tags
     count), yet still enforces --reward mismatch with detail
     "reward=123".
  4. untagged row vs a non-default --reward — counts as the historical
     default "videoreward", so it mismatches with detail
     "reward=videoreward".
  5. prompt of the wrong type — "prompt is not a string".
  6. multiple missing keys — detail joins in REQUIRED_KEYS order:
     "missing: prompt,overall".
  7. int overall accepted — isinstance(int) passes, row stays usable.
  8. CLI: a file whose only content is a bad JSON line exits 1 with the
     "1 unusable row(s) + 1 bad JSON line(s)" message shape — pinned as
     observed: rejected = rows - usable counts the bad-JSON line too (it
     is a non-blank line), so the "unusable" figure double-counts it.
  9. dropped_rows line numbers survive bad JSON lines (line 3 after a
     bad line 2).
 10. summarize() exact key shape — five keys, no row lists.
 11. CLI without --show-errors prints no per-row JSON to stderr, only the
     one-line rejection summary.
 12. CLI --scores pointing at a directory → OSError, exit 1, stderr set.
 13. blank-lines-only file → rows=0, exit 0, all-zero summary.

Pure CPU: no GPU, torch, diffusers, network, or real weights.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.reward.score_check import (  # noqa: E402
    DROP_REASONS,
    summarize,
    validate_scores,
)

_spec = importlib.util.spec_from_file_location(
    "check_scores", ROOT / "scripts" / "check_scores.py"
)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

OK_ROW = {
    "prompt_id": "p0",
    "prompt": "x",
    "video": "a.mp4",
    "reward": "videoreward",
    "overall": 1.0,
}


def _to_text(rows: list) -> str:
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_scores.py"), *cli_args],
        capture_output=True,
        text=True,
    )


# ---- pure validator boundaries ----------------------------------------------


def test_error_beats_reward_mismatch_under_filter():
    # Foreign-tagged failure row with the reward filter on: root cause is
    # the recorded error, not the tag — precedence covers reason #4 too.
    row = {**OK_ROW, "reward": "va-judger", "error": "boom"}
    report = validate_scores(_to_text([row]), reward="videoreward")
    assert report["dropped"]["score_failed"] == 1
    assert report["dropped"]["reward_mismatch"] == 0
    assert report["dropped_rows"][0]["reason"] == "score_failed"
    assert report["dropped_rows"][0]["detail"] == "boom"


def test_rewards_histogram_counts_dropped_rows():
    # The histogram is visibility into the whole file: an error row's tag
    # is counted even though the row itself is unusable.
    report = validate_scores(
        _to_text([{"prompt_id": "p0", "error": "x", "reward": "va-judger"}])
    )
    assert report["usable"] == 0
    assert report["rewards"] == {"va-judger": 1}


def test_non_string_reward_tag_excluded_from_histogram_but_mismatches():
    row = {**OK_ROW, "reward": 123}
    # Filter off: usable, but the non-string tag never enters the histogram.
    report = validate_scores(_to_text([row]))
    assert report["usable"] == 1
    assert report["rewards"] == {}
    # Filter on: the tag is not the required model — mismatch, detail
    # stringifies the raw value.
    gated = validate_scores(_to_text([row]), reward="videoreward")
    assert gated["dropped"]["reward_mismatch"] == 1
    assert gated["dropped_rows"][0]["detail"] == "reward=123"
    assert gated["rewards"] == {}


def test_untagged_row_mismatches_non_default_reward_filter():
    # Untagged rows count as the historical default "videoreward", so under
    # --reward va-judger they drop with detail naming that default.
    untagged = {k: v for k, v in OK_ROW.items() if k != "reward"}
    report = validate_scores(_to_text([untagged]), reward="va-judger")
    assert report["usable"] == 0
    assert report["dropped"]["reward_mismatch"] == 1
    assert report["dropped_rows"][0]["detail"] == "reward=videoreward"


def test_prompt_wrong_type_rejected():
    report = validate_scores(_to_text([{**OK_ROW, "prompt": 123}]))
    assert report["dropped"]["missing_keys"] == 1
    assert report["dropped_rows"][0]["detail"] == "prompt is not a string"


def test_multiple_missing_keys_detail_order():
    # Detail joins missing keys in REQUIRED_KEYS order, not dict order.
    report = validate_scores(_to_text([{"prompt_id": "p0", "video": "a.mp4"}]))
    assert report["dropped_rows"][0]["detail"] == "missing: prompt,overall"


def test_int_overall_accepted():
    report = validate_scores(_to_text([{**OK_ROW, "overall": 3}]))
    assert report["usable"] == 1
    assert report["usable_rows"][0]["overall"] == 3


def test_dropped_row_lineno_survives_bad_json():
    text = (
        json.dumps(OK_ROW)
        + "\n{bad json\n"
        + json.dumps({"prompt_id": "p2", "error": "e"})
        + "\n"
    )
    report = validate_scores(text)
    assert report["rows"] == 3
    assert report["bad_json_lines"] == 1
    assert report["dropped_rows"][0]["line"] == 3
    assert report["dropped_rows"][0]["prompt_id"] == "p2"


def test_summarize_exact_key_shape():
    report = validate_scores(_to_text([OK_ROW]))
    summary = summarize(report)
    assert sorted(summary.keys()) == [
        "bad_json_lines",
        "dropped",
        "rewards",
        "rows",
        "usable",
    ]
    assert list(summary["dropped"].keys()) == list(DROP_REASONS)


# ---- gate CLI boundaries -----------------------------------------------------


def test_cli_only_bad_json_line_exit_1_message_shape(tmp_path):
    scores = tmp_path / "scores.jsonl"
    scores.write_text("{bad json\n")
    proc = _run_cli("--scores", str(scores))
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)
    assert summary["rows"] == 1
    assert summary["usable"] == 0
    assert summary["bad_json_lines"] == 1
    # rejected = rows - usable counts the bad-JSON line itself (it is a
    # non-blank line) — pinned as observed, not "0 unusable".
    assert "1 unusable row(s) + 1 bad JSON line(s)" in proc.stderr


def test_cli_without_show_errors_prints_no_row_json(tmp_path):
    scores = tmp_path / "scores.jsonl"
    scores.write_text(_to_text([{"prompt_id": "p0", "error": "boom"}]))
    proc = _run_cli("--scores", str(scores))
    assert proc.returncode == 1
    # Only the one-line rejection summary — no per-row JSON objects.
    assert not any(ln.startswith("{") for ln in proc.stderr.splitlines())
    assert "scores rejected 1 unusable row(s)" in proc.stderr


def test_cli_scores_pointing_at_directory_exit_1(tmp_path):
    proc = _run_cli("--scores", str(tmp_path))
    assert proc.returncode == 1
    assert proc.stderr.strip()


def test_cli_blank_lines_only_exit_0(tmp_path):
    scores = tmp_path / "scores.jsonl"
    scores.write_text("\n  \n\n")
    proc = _run_cli("--scores", str(scores))
    assert proc.returncode == 0
    summary = json.loads(proc.stdout)
    assert summary["rows"] == 0
    assert summary["usable"] == 0
    assert summary["bad_json_lines"] == 0
    assert summary["dropped"] == dict.fromkeys(DROP_REASONS, 0)
    assert summary["rewards"] == {}
