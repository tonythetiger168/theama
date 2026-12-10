# SPDX-License-Identifier: Apache-2.0
"""Edge pins for P1a scores preflight (reward/score_check.py +
scripts/check_scores.py) — the second, non-overlapping half of the
boundary layer.

Dedup record (同題鄰近撞車裁重): this file was drafted independently as
``test_p1a_score_check_boundaries.py`` (12 pins), but the sibling branch
``kimi/p1a-score-check-boundary-tests`` (blob 05045cc6) landed first
with 13 pins. Overlapping pins were dropped here: error-beats-
reward_mismatch (their #1), tagged dropped rows in the histogram (#2),
non-string reward tag (#3), prompt wrong type (#5), int overall (#7),
pure-bad-JSON CLI message (#8), lineno surviving a bad JSON line (#9),
summarize key shape (#10), no-show-errors stderr (#11), directory
--scores (#12). What remains below is unique to this file; the two files
share zero pins.

Pinned here for the first time (every value probed against the
module/CLI before writing — 先實測後落稿):

  1. non_finite_score beats reward_mismatch — a foreign-tagged NaN row
     under an active filter drops as non_finite (their #1 covers
     score_failed; this covers the other precedence arm).
  2. falsy float overall accepted — 0.0 and -0.0 are finite non-bool
     numbers, so both rows stay usable (their #7 pins int 3).
  3. explicit null reward is NOT the historical default — the key is
     present, so row.get(..., DEFAULT) returns None: mismatch with
     detail "reward=None" under the filter, and the histogram skips it
     (None is not a str). Untagged rows (key absent) counting as
     "videoreward" are pinned by the base suite.
  4. error detail shapes — "" stays "", null renders "None", 123 renders
     "123"; untagged error rows still enter the histogram as
     "videoreward" (their #2 pins a *tagged* dropped row).
  5. empty prompt accepted (observed: isinstance(str)-only check) while
     non-str / empty prompt_id drop as "not a non-empty string".
  6. ±Inf detail strings — "overall=inf" / "overall=-inf" (base pins
     only "overall=nan").
  7. blank lines consume physical line numbers — dropped rows report
     lines 2 and 4 with no bad-JSON line involved (their #9 covers the
     bad-JSON case).
  8. histogram skips non-dict rows — JSON list/string lines drop as
     missing_keys and contribute nothing to rewards.
  9. CLI: missing --scores → argparse exit 2 naming the flag.
 10. CLI: clean file exits 0 with an empty stderr; an untagged row
     passes --reward videoreward at the CLI layer (their #4 pins the
     module-level non-default direction).
 11. CLI --show-errors row shape — exactly the five contract keys, with
     prompt_id/video null for a non-dict row.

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
    validate_scores,
)

_spec = importlib.util.spec_from_file_location(
    "check_scores", ROOT / "scripts" / "check_scores.py"
)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def _ok_row(index: int = 0, **overrides) -> dict:
    row = {
        "prompt_id": f"p{index}",
        "prompt": "x",
        "video": "v.mp4",
        "reward": "videoreward",
        "overall": 1.0,
    }
    row.update(overrides)
    return row


def _to_text(rows: list) -> str:
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_scores.py"), *cli_args],
        capture_output=True,
        text=True,
    )


# ---- pure validator edges ----------------------------------------------------


def test_non_finite_beats_reward_mismatch():
    # Precedence arm not covered by the sibling file: a foreign-tagged
    # NaN row under an active filter is non_finite_score, not a mismatch.
    row = _ok_row(0, reward="va-judger", overall=float("nan"))
    report = validate_scores(_to_text([row]), reward="videoreward")
    assert report["usable"] == 0
    assert report["dropped"]["non_finite_score"] == 1
    assert report["dropped"]["reward_mismatch"] == 0
    assert report["dropped_rows"][0]["detail"] == "overall=nan"
    # The dropped row's tag still shows in the histogram.
    assert report["rewards"] == {"va-judger": 1}


def test_falsy_float_overall_accepted():
    # 0.0 and -0.0 are finite non-bool numbers: usable, no drops.
    report = validate_scores(
        _to_text([_ok_row(0, overall=0.0), _ok_row(1, overall=-0.0)])
    )
    assert report["rows"] == 2
    assert report["usable"] == 2
    assert report["dropped"] == dict.fromkeys(DROP_REASONS, 0)


def test_explicit_null_reward_is_not_default():
    # Key present with value None → NOT the historical default: mismatch
    # under the filter with detail "reward=None", and the histogram
    # skips it (None is not a str). Filter off: the row is usable.
    row = _ok_row(0, reward=None)
    off = validate_scores(_to_text([row]))
    assert off["usable"] == 1
    assert off["rewards"] == {}
    on = validate_scores(_to_text([row]), reward="videoreward")
    assert on["usable"] == 0
    assert on["dropped"]["reward_mismatch"] == 1
    assert on["dropped_rows"][0]["detail"] == "reward=None"
    assert on["rewards"] == {}


def test_error_detail_shapes():
    # detail is str(row.get("error", "")): "" stays "", null → "None",
    # 123 → "123". Untagged error rows enter the histogram as the
    # historical default "videoreward".
    rows = [
        {"prompt_id": "p0", "error": ""},
        {"prompt_id": "p1", "error": None},
        {"prompt_id": "p2", "error": 123},
    ]
    report = validate_scores(_to_text(rows))
    assert report["dropped"]["score_failed"] == 3
    assert [r["detail"] for r in report["dropped_rows"]] == ["", "None", "123"]
    assert report["rewards"] == {"videoreward": 3}


def test_empty_prompt_accepted_and_prompt_id_type_edges():
    # prompt passes on isinstance(str) alone — "" is usable (observed).
    # prompt_id must be a non-empty str: 123 and "" both drop.
    rows = [
        _ok_row(0, prompt=""),
        _ok_row(1, prompt_id=123),
        _ok_row(2, prompt_id=""),
    ]
    report = validate_scores(_to_text(rows))
    assert report["usable"] == 1
    assert report["usable_rows"][0]["prompt"] == ""
    assert report["dropped"]["missing_keys"] == 2
    assert [r["detail"] for r in report["dropped_rows"]] == [
        "prompt_id is not a non-empty string",
        "prompt_id is not a non-empty string",
    ]


def test_infinite_detail_strings():
    # Base suite pins "overall=nan"; ±Inf render as inf / -inf.
    rows = [_ok_row(0, overall=float("inf")), _ok_row(1, overall=float("-inf"))]
    report = validate_scores(_to_text(rows))
    assert report["dropped"]["non_finite_score"] == 2
    assert [r["detail"] for r in report["dropped_rows"]] == [
        "overall=inf",
        "overall=-inf",
    ]


def test_blank_lines_consume_physical_line_numbers():
    # lineno enumerates every physical line: leading/interleaved blank
    # lines shift the reported line numbers without counting as rows.
    text = (
        "\n"
        + json.dumps(_ok_row(0, error="e"))
        + "\n\n"
        + json.dumps(_ok_row(1, overall=float("nan")))
        + "\n"
    )
    report = validate_scores(text)
    assert report["rows"] == 2  # non-blank lines only
    assert report["bad_json_lines"] == 0
    assert [(r["line"], r["reason"]) for r in report["dropped_rows"]] == [
        (2, "score_failed"),
        (4, "non_finite_score"),
    ]


def test_histogram_skips_non_dict_rows():
    # JSON list/string lines parse fine but are not dicts: missing_keys,
    # and they contribute nothing to the rewards histogram.
    report = validate_scores(_to_text([[1, 2], "just-a-string"]))
    assert report["rows"] == 2
    assert report["usable"] == 0
    assert report["dropped"]["missing_keys"] == 2
    assert report["rewards"] == {}


# ---- gate CLI edges ----------------------------------------------------------


def test_cli_missing_scores_argparse_exit_2():
    # No arguments: argparse rejects before any file work, naming --scores.
    proc = _run_cli()
    assert proc.returncode == 2
    assert "--scores" in proc.stderr


def test_cli_clean_exit0_stderr_empty_and_untagged_reward_flag(tmp_path):
    # Clean untagged file: exit 0 with an empty stderr, the histogram
    # shows the historical default, and --reward videoreward passes.
    clean = tmp_path / "clean.jsonl"
    row = _ok_row(0)
    del row["reward"]
    clean.write_text(json.dumps(row) + "\n")
    proc = _run_cli("--scores", str(clean))
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert json.loads(proc.stdout)["rewards"] == {"videoreward": 1}
    proc = _run_cli("--scores", str(clean), "--reward", "videoreward")
    assert proc.returncode == 0


def test_cli_show_errors_row_key_shape(tmp_path):
    # Each rejected row is one stderr JSON object with exactly the five
    # contract keys; a non-dict row reports null prompt_id/video.
    scores = tmp_path / "scores.jsonl"
    scores.write_text(
        json.dumps([1, 2])
        + "\n"
        + json.dumps({"prompt_id": "p0", "error": "e"})
        + "\n"
    )
    proc = _run_cli("--scores", str(scores), "--show-errors")
    assert proc.returncode == 1
    err_rows = [
        json.loads(ln) for ln in proc.stderr.splitlines() if ln.startswith("{")
    ]
    assert len(err_rows) == 2
    for err in err_rows:
        assert set(err.keys()) == {"line", "prompt_id", "video", "reason", "detail"}
    assert err_rows[0]["reason"] == "missing_keys"
    assert err_rows[0]["prompt_id"] is None
    assert err_rows[0]["video"] is None
    assert err_rows[1]["reason"] == "score_failed"
    assert err_rows[1]["prompt_id"] == "p0"
