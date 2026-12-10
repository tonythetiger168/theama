# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for P1a pairs preflight (reward/pairs_check.py +
scripts/check_pairs.py) — complements test_p1a_pairs_check.py, which
covers the happy-path contracts (passthrough order, drop-reason
precedence, injected exists, deterministic report, gate exit codes,
encode_pairs fail-fast wiring).

Every expectation here was first probed against the real module and CLI
(先實測後落稿); observation pins are marked as such where the behaviour
is a tolerated quirk rather than an error. Pure CPU: no torch, no GPU,
no network, no real weights.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.reward.pairs_check import (  # noqa: E402
    DROP_REASONS,
    validate_pairs,
)

_spec = importlib.util.spec_from_file_location(
    "check_pairs", ROOT / "scripts" / "check_pairs.py"
)
_cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cp)


def _row(**kw) -> dict:
    row = {
        "prompt_id": "p0",
        "prompt": "x",
        "win_video": "c/w.mp4",
        "lose_video": "c/l.mp4",
        "win_score": 4.5,
        "lose_score": 2.0,
        "margin": 2.5,
    }
    row.update(kw)
    return row


def _to_text(rows: list) -> str:
    return (
        "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows)
        + "\n"
    )


ALL = lambda p: True  # noqa: E731


# ---- pure validator boundaries ----------------------------------------------


def test_non_object_rows_classified_missing_keys_with_null_prompt_id():
    report = validate_pairs(_to_text(["[1,2]", '"str"', "123"]), exists=ALL)
    assert report["rows"] == 3
    assert report["usable"] == 0
    assert report["bad_json_lines"] == 0  # valid JSON, wrong shape
    assert report["dropped"]["missing_keys"] == 3
    for dropped in report["dropped_rows"]:
        assert dropped["prompt_id"] is None
        assert dropped["detail"] == "row is not a JSON object"


def test_dropped_row_carries_raw_non_string_prompt_id():
    row = {"prompt_id": 123, "prompt": "x", "win_video": "c/w.mp4"}
    report = validate_pairs(_to_text([row]), exists=ALL)
    assert report["dropped"]["missing_keys"] == 1
    dropped = report["dropped_rows"][0]
    assert dropped["prompt_id"] == 123  # raw value, not coerced
    assert dropped["detail"] == "missing: lose_video,win_score,lose_score"


def test_multiple_missing_keys_detail_follows_required_keys_order():
    row = {"prompt": "x", "win_video": "c/w.mp4", "lose_video": "c/l.mp4"}
    report = validate_pairs(_to_text([row]), exists=ALL)
    # REQUIRED_KEYS order, not dict/insertion order.
    assert (
        report["dropped_rows"][0]["detail"]
        == "missing: prompt_id,win_score,lose_score"
    )


def test_empty_prompt_string_accepted_observation():
    # Only prompt_id/win_video/lose_video require non-empty strings;
    # prompt is checked with isinstance only.
    report = validate_pairs(_to_text([_row(prompt="")]), exists=ALL)
    assert report["usable"] == 1
    assert report["usable_rows"][0]["prompt"] == ""


def test_margin_bool_and_string_classified_non_finite_not_missing():
    # Asymmetry with win/lose scores: a bool win_score is missing_keys,
    # but the optional margin lumps type and finiteness failures into
    # non_finite_score.
    report = validate_pairs(
        _to_text([_row(margin=True), _row(margin="x")]), exists=ALL
    )
    assert report["usable"] == 0
    assert report["dropped"]["non_finite_score"] == 2
    assert report["dropped"]["missing_keys"] == 0
    assert [r["detail"] for r in report["dropped_rows"]] == [
        "margin=True",
        "margin=x",
    ]


def test_margin_optional_and_value_never_cross_checked_observation():
    no_margin = {k: v for k, v in _row().items() if k != "margin"}
    report = validate_pairs(
        _to_text([no_margin, _row(margin=99.0), _row(margin=-5.0)]),
        exists=ALL,
    )
    # margin absent is fine; a margin contradicting the scores (99.0 vs
    # gap 2.5) or negative is accepted — only finiteness is validated.
    assert report["usable"] == 3
    assert report["usable_rows"][2]["margin"] == -5.0


def test_int_scores_accepted_and_preserved_as_int():
    report = validate_pairs(
        _to_text([_row(win_score=5, lose_score=2, margin=3)]), exists=ALL
    )
    assert report["usable"] == 1
    row = report["usable_rows"][0]
    assert row["win_score"] == 5 and isinstance(row["win_score"], int)
    assert row["margin"] == 3 and isinstance(row["margin"], int)


def test_lose_side_missing_file_detail_exact():
    report = validate_pairs(
        _to_text([_row()]), exists=lambda p: "w" in p
    )
    assert report["usable"] == 0
    assert report["dropped"]["missing_video_file"] == 1
    assert report["dropped_rows"][0]["detail"] == "lose_video: c/l.mp4"


def test_extra_keys_pass_through_usable_rows():
    report = validate_pairs(
        _to_text([_row(tag="hello", extra=[1, 2])]), exists=ALL
    )
    assert report["usable"] == 1
    row = report["usable_rows"][0]
    assert row["tag"] == "hello"
    assert row["extra"] == [1, 2]


def test_physical_line_numbering_counts_blanks_but_rows_do_not():
    text = _to_text(["", _row(win_score=1.0, lose_score=3.0), "   ", "{bad"])
    report = validate_pairs(text, exists=ALL)
    assert report["rows"] == 2  # non-blank lines only
    assert report["usable"] == 0
    assert report["bad_json_lines"] == 1
    dropped = report["dropped_rows"][0]
    assert dropped["line"] == 2  # physical lineno includes the blank line
    assert dropped["reason"] == "non_positive_margin"


def test_drop_detail_spellings_exact():
    report = validate_pairs(
        _to_text(
            [
                _row(win_score=float("nan")),
                _row(lose_score=float("-inf")),
                _row(win_score=1.0, lose_score=3.0),
            ]
        ),
        exists=ALL,
    )
    details = [r["detail"] for r in report["dropped_rows"]]
    assert details == [
        "win_score=nan",
        "lose_score=-inf",
        "win=1.0 lose=3.0",
    ]


# ---- gate CLI boundaries -----------------------------------------------------


def _run_cli(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_pairs.py"), *argv],
        capture_output=True,
        text=True,
    )


_REJECT_TAIL = (
    " — regenerate with make_pref_pairs (rows must not be dropped in "
    "place: pair indices key the latent cache)"
)


def test_cli_bad_json_only_counts_bad_line_as_unusable_observation(tmp_path):
    # Quirk mirror of score_check: rejected = rows - usable, so the bad
    # JSON line itself is double-counted in "unusable".
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(_row()) + "\n{not json\n")
    proc = _run_cli("--pairs", str(pairs), "--no-files")
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)
    assert summary["rows"] == 2
    assert summary["usable"] == 1
    assert summary["bad_json_lines"] == 1
    assert proc.stderr == (
        "pairs.jsonl rejected 1 unusable row(s) + 1 bad JSON line(s)"
        + _REJECT_TAIL
        + "\n"
    )


def test_cli_empty_and_whitespace_only_files_exit_0_zero_summary(tmp_path):
    expected = {
        "rows": 0,
        "usable": 0,
        "dropped": dict.fromkeys(DROP_REASONS, 0),
        "bad_json_lines": 0,
    }
    for name, content in (("empty.jsonl", ""), ("ws.jsonl", "   \n\n  \n")):
        pairs = tmp_path / name
        pairs.write_text(content)
        proc = _run_cli("--pairs", str(pairs))
        assert proc.returncode == 0
        assert json.loads(proc.stdout) == expected
        assert proc.stderr == ""


def test_cli_argparse_missing_pairs_exit_2_and_directory_exit_1(tmp_path):
    proc = _run_cli()
    assert proc.returncode == 2
    assert "--pairs" in proc.stderr
    proc = _run_cli("--pairs", str(tmp_path))
    assert proc.returncode == 1
    assert proc.stderr != ""  # IsADirectoryError text


def test_cli_no_files_still_catches_schema_violations(tmp_path):
    self_pair = _row(lose_video="c/w.mp4")
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(self_pair) + "\n")
    proc = _run_cli("--pairs", str(pairs), "--no-files")
    assert proc.returncode == 1
    # Without --show-errors the reason never reaches stderr.
    assert "self_pair" not in proc.stderr
    assert proc.stderr == (
        "pairs.jsonl rejected 1 unusable row(s)" + _REJECT_TAIL + "\n"
    )


def test_cli_show_errors_row_json_precedes_rejection_message(tmp_path):
    inverted = _row(win_score=1.0, lose_score=3.0)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(json.dumps(inverted) + "\n" + json.dumps(_row()) + "\n")
    proc = _run_cli("--pairs", str(pairs), "--no-files", "--show-errors")
    assert proc.returncode == 1
    lines = proc.stderr.splitlines()
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert list(row) == ["line", "prompt_id", "reason", "detail"]
    assert row == {
        "line": 1,
        "prompt_id": "p0",
        "reason": "non_positive_margin",
        "detail": "win=1.0 lose=3.0",
    }
    assert lines[1] == (
        "pairs.jsonl rejected 1 unusable row(s)" + _REJECT_TAIL
    )
