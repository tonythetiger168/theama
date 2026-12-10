# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for P1a pair-latent preflight (data/pair_latent_check.py,
scripts/check_pair_latents.py) beyond the base suite test_p1a_pair_latent_check.py.

Base covers the happy paths (all-usable passthrough, drop-reason precedence
for encode_failed / skipped / missing_keys / missing_latent_file, injected
exists, determinism, CLI clean/reject/missing-manifest/no-files, and the
train_dpo fail-fast wiring). This file pins the boundary behaviours base
leaves unpinned. Every value below was probed against the real module and
the real CLI before being written down (probe-then-write discipline).

All CPU: no GPU, no torch, no network, no real weights.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.data.pair_latent_check import (  # noqa: E402
    DROP_REASONS,
    classify_row,
    summarize,
    validate_pair_latents,
)

SCRIPT = ROOT / "scripts" / "check_pair_latents.py"

ALL = lambda p: True  # noqa: E731
NONE = lambda p: False  # noqa: E731


def _ok_row(**kw) -> dict:
    row = {
        "index": 0,
        "prompt_id": "p0",
        "prompt": "x",
        "model": "ti2v-5b",
        "win_latent": "c/w.pt",
        "lose_latent": "c/l.pt",
        "reused": False,
    }
    row.update(kw)
    return row


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *cli_args],
        capture_output=True,
        text=True,
    )


# ---- validator boundaries ----------------------------------------------------


def test_error_key_presence_wins_over_falsy_value():
    # `if "error" in row` is key-presence, not truthiness: error=None and
    # error="" both classify as encode_failed (observed values pinned).
    assert classify_row(_ok_row(error=None), ALL) == ("encode_failed", "None")
    assert classify_row(_ok_row(error=""), ALL) == ("encode_failed", "")


def test_error_beats_skipped_when_both_present():
    # Root-cause-first order: a row carrying both error and skipped is
    # encode_failed, never skipped_budget_exhausted.
    reason, detail = classify_row(
        _ok_row(error="boom", skipped=True, last_error="z"), ALL
    )
    assert (reason, detail) == ("encode_failed", "boom")


def test_skipped_truthy_non_bool_observed():
    # `row.get("skipped")` is a truthiness gate (observed): "yes" and 1 both
    # classify as skipped_budget_exhausted; missing last_error -> "" detail.
    assert classify_row(_ok_row(skipped="yes"), ALL) == (
        "skipped_budget_exhausted",
        "",
    )
    assert classify_row(_ok_row(skipped=1, last_error="z"), ALL) == (
        "skipped_budget_exhausted",
        "z",
    )
    assert classify_row({"skipped": True}, ALL) == (
        "skipped_budget_exhausted",
        "",
    )


def test_skipped_falsy_passes_through():
    # skipped=False / 0 are not treated as skipped; a full row stays usable.
    assert classify_row(_ok_row(skipped=False), ALL) == (None, "")
    assert classify_row(_ok_row(skipped=0), ALL) == (None, "")


def test_empty_string_latent_is_missing_keys():
    # Base pins win_latent=None; an empty string fails the same
    # "is not a path string" arm via `not row[key]`.
    assert classify_row(_ok_row(win_latent=""), ALL) == (
        "missing_keys",
        "win_latent is not a path string",
    )
    assert classify_row(_ok_row(lose_latent=""), ALL) == (
        "missing_keys",
        "lose_latent is not a path string",
    )


def test_non_string_latent_types_per_arm():
    assert classify_row(_ok_row(win_latent=123), ALL) == (
        "missing_keys",
        "win_latent is not a path string",
    )
    assert classify_row(_ok_row(win_latent=["x"]), ALL) == (
        "missing_keys",
        "win_latent is not a path string",
    )
    # bool is not str: True lands in the same arm (observed).
    assert classify_row(_ok_row(lose_latent=True), ALL) == (
        "missing_keys",
        "lose_latent is not a path string",
    )


def test_extra_keys_pass_through_to_usable_rows_verbatim():
    row = _ok_row(extra="k", nested={"a": 1})
    report = validate_pair_latents(json.dumps(row) + "\n", exists=ALL)
    assert report["usable"] == 1
    assert report["usable_rows"][0]["extra"] == "k"
    assert report["usable_rows"][0]["nested"] == {"a": 1}


def test_dropped_rows_index_preserved_raw():
    # row.get("index") is not coerced: a string index stays a string.
    report = validate_pair_latents(
        json.dumps({"index": "7", "error": "x"}) + "\n", exists=ALL
    )
    assert report["dropped_rows"][0]["index"] == "7"


def test_both_latents_missing_names_win_arm_first():
    # The exists loop checks win_latent before lose_latent.
    report = validate_pair_latents(json.dumps(_ok_row()) + "\n", exists=NONE)
    assert report["dropped"]["missing_latent_file"] == 1
    assert report["dropped_rows"][0]["reason"] == "missing_latent_file"
    assert report["dropped_rows"][0]["detail"] == "win_latent: c/w.pt"


def test_physical_line_numbers_survive_blank_lines():
    # Blank lines are skipped for counting but the 1-based physical line
    # number is preserved on the dropped row.
    text = json.dumps(_ok_row()) + "\n\n" + json.dumps({"error": "x"}) + "\n"
    report = validate_pair_latents(text, exists=ALL)
    assert report["rows"] == 2
    assert report["dropped_rows"][0]["line"] == 3


def test_whitespace_only_lines_skipped_uncounted():
    text = "   \n" + json.dumps(_ok_row()) + "\n\t\n"
    report = validate_pair_latents(text, exists=ALL)
    assert report["rows"] == 1
    assert report["usable"] == 1
    assert report["bad_json_lines"] == 0


def test_empty_and_blank_only_text_all_zero():
    for text in ("", "\n\n  \n"):
        report = validate_pair_latents(text, exists=ALL)
        assert report["rows"] == 0
        assert report["usable"] == 0
        assert report["bad_json_lines"] == 0
        assert report["dropped"] == dict.fromkeys(DROP_REASONS, 0)
        assert report["usable_rows"] == []
        assert report["dropped_rows"] == []


def test_summarize_drops_row_lists_key_set_exact():
    report = validate_pair_latents(json.dumps(_ok_row()) + "\n", exists=ALL)
    summary = summarize(report)
    assert list(summary.keys()) == ["rows", "usable", "dropped", "bad_json_lines"]
    assert "usable_rows" not in summary
    assert "dropped_rows" not in summary


# ---- CLI boundaries -----------------------------------------------------------


def test_cli_empty_file_exit_0_zero_summary(tmp_path):
    manifest = tmp_path / "pairs_latents.jsonl"
    manifest.write_text("")
    proc = _run_cli("--manifest", str(manifest), "--no-files")
    assert proc.returncode == 0
    assert proc.stderr == ""
    summary = json.loads(proc.stdout)
    assert summary["rows"] == 0
    assert summary["usable"] == 0
    assert summary["dropped"] == dict.fromkeys(DROP_REASONS, 0)
    assert summary["bad_json_lines"] == 0
    # stdout is json.dumps(summary, indent=2) with the exact key order.
    assert proc.stdout.startswith('{\n  "rows": 0,\n  "usable": 0,\n  "dropped": {\n')
    assert list(summary["dropped"].keys()) == list(DROP_REASONS)


def test_cli_bad_json_only_file_double_counted_observed(tmp_path):
    # Observed quirk (same family as the check_pairs/score_check CLIs): the
    # bad JSON line counts towards `rows`, so rejected = rows - usable = 1
    # and bad_json_lines = 1 — the line is reported in both counters.
    manifest = tmp_path / "pairs_latents.jsonl"
    manifest.write_text("{bad json\n")
    proc = _run_cli("--manifest", str(manifest), "--no-files")
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)
    assert summary["rows"] == 1
    assert summary["usable"] == 0
    assert summary["bad_json_lines"] == 1
    assert proc.stderr == (
        "pairs_latents rejected 1 unusable row(s) + 1 bad JSON line(s)"
        " — rerun encode_pairs to retry failures"
        " (--reset-failures clears exhausted budgets)\n"
    )


def test_cli_rejection_message_exact_shape(tmp_path):
    rows = [
        {"index": 0, "prompt_id": "p0", "prompt": "x", "error": "boom"},
        {"index": 1, "prompt_id": "p1", "prompt": "y", "skipped": True,
         "retries": 2, "last_error": "z"},
    ]
    text = "\n".join(json.dumps(r) for r in rows) + "\n{bad\n"
    manifest = tmp_path / "pairs_latents.jsonl"
    manifest.write_text(text)
    proc = _run_cli("--manifest", str(manifest), "--no-files")
    assert proc.returncode == 1
    assert proc.stderr == (
        "pairs_latents rejected 3 unusable row(s) + 1 bad JSON line(s)"
        " — rerun encode_pairs to retry failures"
        " (--reset-failures clears exhausted budgets)\n"
    )


def test_cli_rejection_message_without_bad_json(tmp_path):
    manifest = tmp_path / "pairs_latents.jsonl"
    manifest.write_text(
        json.dumps({"index": 0, "prompt_id": "p0", "prompt": "x",
                    "error": "boom"})
        + "\n"
    )
    proc = _run_cli("--manifest", str(manifest), "--no-files")
    assert proc.returncode == 1
    assert proc.stderr == (
        "pairs_latents rejected 1 unusable row(s)"
        " — rerun encode_pairs to retry failures"
        " (--reset-failures clears exhausted budgets)\n"
    )


def test_cli_reject_without_show_errors_prints_no_per_row_lines(tmp_path):
    manifest = tmp_path / "pairs_latents.jsonl"
    manifest.write_text(
        json.dumps({"index": 0, "prompt_id": "p0", "prompt": "x",
                    "error": "boom"})
        + "\n"
    )
    proc = _run_cli("--manifest", str(manifest), "--no-files")
    assert proc.returncode == 1
    # Without --show-errors stderr carries only the rejection line.
    assert len(proc.stderr.splitlines()) == 1
    assert not proc.stderr.lstrip().startswith("{")


def test_cli_argparse_missing_manifest_exit_2():
    proc = _run_cli()
    assert proc.returncode == 2
    assert "--manifest" in proc.stderr
    assert proc.stdout == ""


def test_cli_manifest_is_directory_exit_1(tmp_path):
    proc = _run_cli("--manifest", str(tmp_path))
    assert proc.returncode == 1
    assert "Is a directory" in proc.stderr
    assert str(tmp_path) in proc.stderr
    assert proc.stdout == ""
