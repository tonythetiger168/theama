# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/encode_pairs.py (P1a DPO pair-latent pre-encode CLI).

Base suite tests/test_p1a_encode_pairs.py pins the happy-path CLI contract
(pipeline load gating, encode_fn wiring, smoke/limit truncation, pass-through
flags, failed-pairs exit-0 hints, model flag). This file pins the *edges* the
base suite leaves unpinned — the shapes a tired operator actually hits at
3am:

- truncation order: --smoke slices [:2] BEFORE --limit slices [:N], so
  ``--smoke --limit 1`` encodes exactly one pair;
- Python slice quirks surfaced verbatim (observed behaviour, not bugs):
  ``--limit -1`` silently drops the LAST pair (pairs[:-1]), a negative
  --max-retries passes straight through the CLI layer (the real guard is
  latent_cache._check_max_retries, pinned in test_m2_av_latent_cache.py);
- --limit 0 exits 1 with "no pairs to encode" BEFORE the out directory is
  created (mkdir happens after the emptiness check);
- argparse edges: missing --pairs / --out exit 2 naming the flag,
  non-integer --max-retries exit 2;
- preflight rejection: per-row JSON reason lines then the exact summary
  line (zero-filled reason counters in sort_keys order, optional
  "+ N bad JSON line(s)" suffix, refusing-to-start tail), exit 1, and the
  out directory is NOT created (preflight precedes mkdir);
- blank lines are skipped by BOTH the validator (original line numbers
  survive) and the script's own parser;
- stdout trilogy order: counts line -> "wrote manifest ->" -> exact
  "summary: {json} -> pairs_latents.summary.json" line;
- failed-pair stderr hint: exact full lines for both arms (uncapped and
  budget-capped), and silence when failed == 0.

No GPU, torch, diffusers, or network required — heavy deps are injected
fakes mirroring the base suite harness; the pairs preflight runs the *real*
theama.reward.pairs_check. All expected values in this file were probed
against the real script before being pinned (先實測後落稿).
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "encode_pairs", ROOT / "scripts" / "encode_pairs.py"
)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


# ---------------------------------------------------------------- fakes


def _install_fakes(monkeypatch, *, ledger_cleared=False, run_summary=None):
    """Inject a recording fake theama.data.latent_cache.

    The fake plan always reports zero reusable / zero todo / zero skipped
    (boundary pins here are about CLI slicing and message shapes, not the
    encode loop, which the base suite covers). Returns the recorder dict.
    """
    rec = {"plan": None, "run": None, "reset": None}

    latent_cache = types.ModuleType("theama.data.latent_cache")

    def plan_encoding(pairs, out_dir, model, resume=True, max_retries=None):
        rec["plan"] = {
            "pairs": list(pairs),
            "ids": [p["prompt_id"] for p in pairs],
            "out": Path(out_dir),
            "model": model,
            "resume": resume,
            "max_retries": max_retries,
        }
        out = Path(out_dir)
        return types.SimpleNamespace(
            pairs=list(pairs),
            model=model,
            reusable={},
            todo=[],
            skipped={},
            cache_invalidated=False,
            manifest_path=out / "pairs_latents.jsonl",
            summary_path=out / "pairs_latents.summary.json",
        )

    def run_encoding(plan, encode_fn, strict=False, progress=None,
                     max_retries=None):
        rec["run"] = {
            "encode_fn": encode_fn,
            "strict": strict,
            "max_retries": max_retries,
        }
        if run_summary is not None:
            return run_summary
        return {"model": plan.model, "encoded": 0, "reused": 0, "failed": 0}

    def reset_failure_ledger(out):
        rec["reset"] = Path(out)
        return ledger_cleared

    def save_latent_atomic(tensor, dest):  # pragma: no cover - unused here
        raise AssertionError("no encode work expected in boundary tests")

    latent_cache.plan_encoding = plan_encoding
    latent_cache.run_encoding = run_encoding
    latent_cache.reset_failure_ledger = reset_failure_ledger
    latent_cache.save_latent_atomic = save_latent_atomic
    monkeypatch.setitem(sys.modules, "theama.data.latent_cache", latent_cache)
    return rec


def _make_pairs(tmp_path, n=3, *, blank_line=False):
    """Write a pairs.jsonl that passes the real preflight (clips exist)."""
    clips = tmp_path / "clips"
    clips.mkdir(exist_ok=True)
    lines = []
    for i in range(n):
        win = clips / f"p{i}_w.mp4"
        lose = clips / f"p{i}_l.mp4"
        win.write_bytes(b"")
        lose.write_bytes(b"")
        lines.append(json.dumps({
            "prompt_id": f"p{i}",
            "prompt": f"prompt {i}",
            "win_video": str(win),
            "lose_video": str(lose),
            "win_score": 4.5,
            "lose_score": 2.0,
            "margin": 2.5,
        }))
    if blank_line and len(lines) > 1:
        lines.insert(1, "")
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return pairs


def _run(monkeypatch, tmp_path, extra=(), n_pairs=3, blank_line=False,
         **fakes_kw):
    pairs_path = _make_pairs(tmp_path, n_pairs, blank_line=blank_line)
    rec = _install_fakes(monkeypatch, **fakes_kw)
    out = tmp_path / "latents"
    monkeypatch.setattr(sys, "argv", [
        "encode_pairs.py", "--pairs", str(pairs_path),
        "--out", str(out), *extra,
    ])
    code = ep.main()
    return code, rec, out


# ------------------------------------------------------------------ tests


def test_smoke_slices_before_limit(monkeypatch, tmp_path, capsys):
    """--smoke takes pairs[:2] first, then --limit takes [:1] of that."""
    code, rec, _ = _run(monkeypatch, tmp_path,
                        extra=["--smoke", "--limit", "1"])
    assert code == 0
    assert rec["plan"]["ids"] == ["p0"]
    assert capsys.readouterr().out.startswith("1 pairs: 0 cached, 0 to encode")


def test_negative_limit_drops_last_pair_observation(monkeypatch, tmp_path,
                                                    capsys):
    """Observed: --limit -1 is pairs[:-1] — silently drops the last pair."""
    code, rec, _ = _run(monkeypatch, tmp_path, extra=["--limit", "-1"])
    assert code == 0
    assert rec["plan"]["ids"] == ["p0", "p1"]
    assert capsys.readouterr().out.startswith("2 pairs: ")


def test_limit_beyond_count_keeps_all(monkeypatch, tmp_path, capsys):
    code, rec, _ = _run(monkeypatch, tmp_path, extra=["--limit", "99"])
    assert code == 0
    assert rec["plan"]["ids"] == ["p0", "p1", "p2"]
    assert capsys.readouterr().out.startswith("3 pairs: ")


def test_limit_zero_exits_before_out_dir_created(monkeypatch, tmp_path,
                                                 capsys):
    """--limit 0 -> empty plan rejected before mkdir: no out dir appears."""
    code, rec, out = _run(monkeypatch, tmp_path, extra=["--limit", "0"])
    assert code == 1
    assert capsys.readouterr().err == "no pairs to encode\n"
    assert rec["plan"] is None
    assert not out.exists()


def test_reset_failures_without_ledger_prints_nothing(monkeypatch, tmp_path,
                                                      capsys):
    """--reset-failures with no ledger: reset attempted, no 'cleared' line."""
    code, rec, _ = _run(monkeypatch, tmp_path,
                        extra=["--reset-failures"], ledger_cleared=False)
    assert code == 0
    assert rec["reset"] == tmp_path / "latents"
    assert "cleared failure ledger" not in capsys.readouterr().out


def test_max_retries_zero_passthrough_observation(monkeypatch, tmp_path):
    """Observed: CLI does not validate --max-retries 0; plan and run see 0."""
    code, rec, _ = _run(monkeypatch, tmp_path, extra=["--max-retries", "0"])
    assert code == 0
    assert rec["plan"]["max_retries"] == 0
    assert rec["run"]["max_retries"] == 0


def test_max_retries_negative_passthrough_observation(monkeypatch, tmp_path):
    """Observed: --max-retries -1 passes the CLI layer untouched."""
    code, rec, _ = _run(monkeypatch, tmp_path, extra=["--max-retries", "-1"])
    assert code == 0
    assert rec["plan"]["max_retries"] == -1
    assert rec["run"]["max_retries"] == -1


def test_missing_pairs_flag_argparse_exit_2(monkeypatch, tmp_path, capsys):
    _install_fakes(monkeypatch)
    monkeypatch.setattr(sys, "argv",
                        ["encode_pairs.py", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit) as excinfo:
        ep.main()
    assert excinfo.value.code == 2
    assert "--pairs" in capsys.readouterr().err


def test_missing_out_flag_argparse_exit_2(monkeypatch, tmp_path, capsys):
    _install_fakes(monkeypatch)
    monkeypatch.setattr(sys, "argv",
                        ["encode_pairs.py", "--pairs", str(tmp_path / "x")])
    with pytest.raises(SystemExit) as excinfo:
        ep.main()
    assert excinfo.value.code == 2
    assert "--out" in capsys.readouterr().err


def test_max_retries_non_integer_argparse_exit_2(monkeypatch, tmp_path,
                                                 capsys):
    _install_fakes(monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "encode_pairs.py", "--pairs", str(tmp_path / "x"),
        "--out", str(tmp_path / "y"), "--max-retries", "abc",
    ])
    with pytest.raises(SystemExit) as excinfo:
        ep.main()
    assert excinfo.value.code == 2
    assert "invalid int value: 'abc'" in capsys.readouterr().err


def test_preflight_rejection_exact_stderr_and_no_out_dir(
        monkeypatch, tmp_path, capsys):
    """Unusable row + bad JSON line: exact two-part stderr, exit 1, no mkdir."""
    clips = tmp_path / "clips"
    clips.mkdir()
    good_win = clips / "g_w.mp4"
    good_win.write_bytes(b"")
    good = json.dumps({
        "prompt_id": "g0", "prompt": "ok",
        "win_video": str(good_win), "lose_video": str(clips / "g_l.mp4"),
        "win_score": 4.5, "lose_score": 2.0, "margin": 2.5,
    })
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(good + "\nnot json\n", encoding="utf-8")
    _install_fakes(monkeypatch)
    out = tmp_path / "latents"
    monkeypatch.setattr(sys, "argv", [
        "encode_pairs.py", "--pairs", str(pairs), "--out", str(out),
    ])
    code = ep.main()
    assert code == 1
    err = capsys.readouterr().err
    row_line, summary_line = err.splitlines()
    assert json.loads(row_line) == {
        "line": 1,
        "prompt_id": "g0",
        "reason": "missing_video_file",
        "detail": f"lose_video: {clips / 'g_l.mp4'}",
    }
    assert summary_line == (
        'pairs.jsonl rejected: 2 unusable row(s) dropped '
        '{"missing_keys": 0, "missing_video_file": 1, '
        '"non_finite_score": 0, "non_positive_margin": 0, "self_pair": 0}'
        " + 1 bad JSON line(s)"
        " — refusing to start; regenerate with make_pref_pairs"
    )
    assert not out.exists()


def test_blank_line_skipped_by_validator_and_parser(monkeypatch, tmp_path,
                                                    capsys):
    """A blank line mid-file is ignored entirely: 3 pairs reach the plan."""
    code, rec, _ = _run(monkeypatch, tmp_path, blank_line=True)
    assert code == 0
    assert rec["plan"]["ids"] == ["p0", "p1", "p2"]
    assert capsys.readouterr().err == ""


def test_empty_pairs_file_exit_1_exact_stderr(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("", encoding="utf-8")
    _install_fakes(monkeypatch)
    out = tmp_path / "latents"
    monkeypatch.setattr(sys, "argv", [
        "encode_pairs.py", "--pairs", str(pairs), "--out", str(out),
    ])
    code = ep.main()
    assert code == 1
    assert capsys.readouterr().err == "no pairs to encode\n"
    assert not out.exists()


def test_stdout_trilogy_order_and_exact_summary_line(monkeypatch, tmp_path,
                                                     capsys):
    code, rec, out = _run(monkeypatch, tmp_path)
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "3 pairs: 0 cached, 0 to encode",
        f"wrote manifest -> {out / 'pairs_latents.jsonl'}",
        'summary: {"model": "ti2v-5b", "encoded": 0, "reused": 0, '
        f'"failed": 0}} -> {out / "pairs_latents.summary.json"}',
    ]


def test_failed_hint_exact_lines_both_arms_and_silent_when_zero(
        monkeypatch, tmp_path, capsys):
    # failed == 0: stderr stays silent (base pins the failed arms' presence;
    # here the exact full-line shapes plus the silent arm).
    code, _, _ = _run(monkeypatch, tmp_path)
    assert code == 0
    assert capsys.readouterr().err == ""

    failed = {"model": "ti2v-5b", "encoded": 1, "reused": 0, "failed": 2}
    code, _, _ = _run(monkeypatch, tmp_path, run_summary=failed)
    assert code == 0
    assert (capsys.readouterr().err
            == "2 pair(s) failed to encode (rerun to retry)\n")

    code, _, _ = _run(monkeypatch, tmp_path, extra=["--max-retries", "3"],
                      run_summary=failed)
    assert code == 0
    assert capsys.readouterr().err == (
        "2 pair(s) failed to encode (rerun to retry — pairs that exhaust "
        "the budget are skipped until --reset-failures)\n"
    )
