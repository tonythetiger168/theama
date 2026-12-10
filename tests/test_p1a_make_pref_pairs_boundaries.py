# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/make_pref_pairs.py (CLI + pairing edges).

The base suite test_p1a_make_pref_pairs.py covers the happy paths (clean
run contract, margin/max-per-prompt/reward pass-through, missing scores
file, bad-JSON suffix, rerun determinism). This file pins the boundary
surface that remained unpinned — measured against the real script first,
then written down:

- margin flag extremes: 0.0 emits equal-score pairs, negative accepts
  them too, nan disables the margin filter entirely (``gap < nan`` is
  always False), inf rejects everything (pinned as observed quirks).
- --max-per-prompt slicing quirks: 0 slices ``cands[-0:]`` == the whole
  candidate list (best-vs-all), negative counts from the second entry.
- Empty / fully-filtered scores files refuse before any output file is
  created; a prompt with a single candidate writes an empty pairs file
  and exits 1 with pair_rate 0.0.
- The dropped-rows stderr summary orders reason keys alphabetically
  (sort_keys=True) and appends the bad-JSON suffix after a comma.
- --out parent directories are created; --scores pointing at a
  directory exits 1 with the OSError text; a missing --out is argparse
  exit 2.
- Pair rows are serialized with json.dumps defaults (key order from
  PrefPair.as_dict, ", " / ": " separators); the winner's prompt string
  is the one recorded; equal scores tie-break on ascending video path.

All scores use binary-exact values (multiples of 0.125) so float
equality is exact. CPU-only, no GPU / network / real weights; the real
script runs via subprocess with no injection. No overlap with the
in-registry boundary branches (score_check / scores_stats /
manifest_filter / check_av_manifest / down_weight / annotation /
joint_stats / manifest_stats / profiler / smoke_decode domains).
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_pref_pairs.py"


def _row(prompt_id, video, overall, prompt="p", reward=None):
    row = {
        "prompt_id": prompt_id,
        "prompt": prompt,
        "video": video,
        "overall": overall,
    }
    if reward is not None:
        row["reward"] = reward
    return row


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
    )


def _pairs(out):
    return [json.loads(ln) for ln in out.read_text().splitlines()]


def _coverage(stdout):
    """Coverage JSON (indent-2) precedes the "wrote ..." line."""
    lines = stdout.splitlines()
    idx = next(i for i, ln in enumerate(lines) if ln.startswith("wrote "))
    return json.loads("\n".join(lines[:idx]))


def test_margin_zero_emits_equal_score_pair(tmp_path):
    # Pinned as observed: gap 0.0 is not `< 0.0`, so equal-score
    # candidates pair at --margin 0.0.
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "b.mp4", 1.5), _row("p0", "a.mp4", 1.5)],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out), "--margin", "0.0")
    assert proc.returncode == 0
    (pair,) = _pairs(out)
    assert pair["win_score"] == pair["lose_score"] == 1.5
    assert pair["margin"] == 0.0


def test_negative_margin_accepts_equal_scores(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "a.mp4", 1.5), _row("p0", "b.mp4", 1.5)],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out), "--margin", "-0.5")
    assert proc.returncode == 0
    (pair,) = _pairs(out)
    assert pair["margin"] == 0.0


def test_nan_margin_disables_filter_observed(tmp_path):
    # Pinned as observed quirk: `gap < nan` is always False, so a nan
    # margin lets a below-default gap (0.125 < 0.5) through.
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "a.mp4", 2.0), _row("p0", "b.mp4", 1.875)],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out), "--margin", "nan")
    assert proc.returncode == 0
    (pair,) = _pairs(out)
    assert pair["margin"] == 0.125
    # Sanity: the same gap at the default margin is filtered out.
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 1
    assert "no pairs cleared the margin" in proc.stderr


def test_inf_margin_rejects_everything(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "a.mp4", 2.0), _row("p0", "b.mp4", 1.0)],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out), "--margin", "inf")
    assert proc.returncode == 1
    assert "no pairs cleared the margin" in proc.stderr
    assert out.read_text() == ""


def test_max_per_prompt_zero_means_all_others_observed(tmp_path):
    # Pinned as observed slice quirk: cands[-0:] == cands[0:], so
    # --max-per-prompt 0 pairs the best against every other candidate.
    scores = _write(
        tmp_path / "scores.jsonl",
        [
            _row("p0", "a.mp4", 3.0),
            _row("p0", "b.mp4", 2.0),
            _row("p0", "c.mp4", 1.0),
        ],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run(
        "--scores", str(scores), "--out", str(out), "--max-per-prompt", "0"
    )
    assert proc.returncode == 0
    pairs = _pairs(out)
    assert len(pairs) == 2
    assert {p["lose_video"] for p in pairs} == {"b.mp4", "c.mp4"}
    assert all(p["win_video"] == "a.mp4" for p in pairs)


def test_max_per_prompt_negative_slices_from_second_observed(tmp_path):
    # Pinned as observed slice quirk: cands[-(-1):] == cands[1:] pairs
    # the best against every non-best candidate.
    scores = _write(
        tmp_path / "scores.jsonl",
        [
            _row("p0", "a.mp4", 3.0),
            _row("p0", "b.mp4", 2.0),
            _row("p0", "c.mp4", 1.0),
        ],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run(
        "--scores", str(scores), "--out", str(out), "--max-per-prompt", "-1"
    )
    assert proc.returncode == 0
    pairs = _pairs(out)
    assert len(pairs) == 2
    assert {p["lose_score"] for p in pairs} == {1.0, 2.0}


def test_empty_file_refuses_before_output(tmp_path):
    scores = _write(tmp_path / "scores.jsonl", [])
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 1
    assert proc.stderr == "no usable score rows\n"
    assert not out.exists()


def test_reward_filter_matching_nothing_refuses_before_output(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [
            _row("p0", "a.mp4", 2.0, reward="other-rm"),
            _row("p0", "b.mp4", 1.0, reward="other-rm"),
        ],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run(
        "--scores", str(scores), "--out", str(out), "--reward", "videoreward"
    )
    assert proc.returncode == 1
    assert proc.stderr == (
        'scores: 0/2 rows usable; dropped {"missing_keys": 0, '
        '"non_finite_score": 0, "reward_mismatch": 2, "score_failed": 0}\n'
        "no usable score rows\n"
    )
    assert not out.exists()


def test_single_candidate_prompt_writes_empty_pairs_exit_1(tmp_path):
    scores = _write(tmp_path / "scores.jsonl", [_row("p0", "a.mp4", 2.0)])
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 1
    assert proc.stderr == (
        "no pairs cleared the margin; add candidates or lower --margin\n"
    )
    assert out.read_text() == ""
    assert _coverage(proc.stdout) == {
        "prompts_total": 1,
        "prompts_paired": 0,
        "pairs": 0,
        "pair_rate": 0.0,
    }


def test_dropped_summary_sorted_keys_then_bad_json_suffix(tmp_path):
    bad_line = "{bad\n"
    nan_row = json.dumps(_row("p0", "v.mp4", float("nan"))) + "\n"
    good = "".join(
        json.dumps(r) + "\n"
        for r in [_row("p1", "a.mp4", 2.0), _row("p1", "b.mp4", 1.0)]
    )
    missing_prompt = json.dumps({"prompt_id": "p2", "video": "c.mp4", "overall": 1.0}) + "\n"
    scores = tmp_path / "scores.jsonl"
    scores.write_text(bad_line + nan_row + good + missing_prompt, encoding="utf-8")
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 0
    assert proc.stderr == (
        'scores: 2/5 rows usable; dropped {"missing_keys": 1, '
        '"non_finite_score": 1, "reward_mismatch": 0, "score_failed": 0}, '
        "1 bad JSON line(s)\n"
    )


def test_nested_out_directory_created(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "a.mp4", 2.0), _row("p0", "b.mp4", 1.0)],
    )
    out = tmp_path / "deep" / "deeper" / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 0
    assert out.exists()
    assert proc.stdout.splitlines()[-1] == f"wrote 1 pairs -> {out}"


def test_scores_path_is_directory_exit_1(tmp_path):
    proc = _run("--scores", str(tmp_path), "--out", str(tmp_path / "o.jsonl"))
    assert proc.returncode == 1
    assert "Is a directory" in proc.stderr
    assert not (tmp_path / "o.jsonl").exists()


def test_missing_out_argparse_exit_2(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "a.mp4", 2.0), _row("p0", "b.mp4", 1.0)],
    )
    proc = _run("--scores", str(scores))
    assert proc.returncode == 2
    assert "--out" in proc.stderr.splitlines()[-1]


def test_pair_line_serialization_byte_exact(tmp_path):
    scores = _write(
        tmp_path / "scores.jsonl",
        [
            _row("p0", "a.mp4", 2.0, prompt="winner prompt"),
            _row("p0", "b.mp4", 1.0, prompt="loser prompt"),
        ],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out))
    assert proc.returncode == 0
    # Key order from PrefPair.as_dict + json.dumps default separators;
    # the recorded prompt is the winner row's string.
    assert out.read_text() == (
        '{"prompt_id": "p0", "prompt": "winner prompt", '
        '"win_video": "a.mp4", "lose_video": "b.mp4", '
        '"win_score": 2.0, "lose_score": 1.0, "margin": 1.0}\n'
    )


def test_equal_scores_tie_break_video_path_ascending(tmp_path):
    # File order puts b.mp4 first; the tie still makes the
    # lexicographically smaller video the winner.
    scores = _write(
        tmp_path / "scores.jsonl",
        [_row("p0", "b.mp4", 1.5), _row("p0", "a.mp4", 1.5)],
    )
    out = tmp_path / "pairs.jsonl"
    proc = _run("--scores", str(scores), "--out", str(out), "--margin", "0.0")
    assert proc.returncode == 0
    (pair,) = _pairs(out)
    assert pair["win_video"] == "a.mp4"
    assert pair["lose_video"] == "b.mp4"
