# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/pairs_stats.py (P1a preference-pair profiler).

Base suite ``test_p1a_pairs_stats.py`` pins the happy paths (prompt
coverage, pairs-per-prompt, margin stats with the 0.25 / 1.0 bucket edges,
winner/loser concentration, self-pair + incomplete rows, deterministic key
order, CLI bad-JSON tolerance, missing-file exit 1, deterministic stdout
and ``--out``). This file pins the boundaries the base suite leaves open:

* bucket upper edges 0.5 / 2.0 (lo-inclusive, hi-exclusive);
* negative margin lands in *no* bucket but still counts (observation);
* bool / string / NaN margin handling (isinstance-chain quirks pinned as
  observations, not bug reports);
* non-string prompt_id excluded from coverage but kept in row count;
* unknown extra keys ignored, row still complete;
* non-string self-pair not counted (observation);
* win/lose score stats independent of margin presence;
* winner ``top`` truncated at five entries while ``distinct`` stays exact;
* distribution tie-break is key-ascending;
* even-count median averages the two middle values (fmean mean);
* CLI: empty file exits 0 with an all-zero profile; ``--out`` bytes equal
  stdout exactly; argparse exit 2 without ``--pairs``; ``--out`` pointing
  at a directory exits 1 with IsADirectoryError (observation); non-ASCII
  surfaced values stay unescaped (``ensure_ascii=False``); NaN margins
  emit non-strict ``NaN`` JSON tokens on stdout (observation).

All values were probed against the real module / CLI before writing
(probe-then-pin discipline). Pure CPU: no GPU, no torch, no diffusers, no
network, no real weights — the script only ever reads the pairs text.
Zero overlap with the base suite and with every boundary branch on record
(score_check / scores_stats / encode_pairs / pairs_check / make_pref_pairs
/ encode_av_latents / manifest_stats / manifest_filter / annotation-* /
joint-stats / check-av-manifest / down-weight / profiler / smoke-decode /
dit-arch-flags) — the pairs_stats profiler domain is unpinned until now.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "pairs_stats", ROOT / "scripts" / "pairs_stats.py"
)
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def _pair(**kw) -> dict:
    row = {
        "prompt_id": "p1",
        "prompt": "prompt",
        "win_video": "v/w.mp4",
        "lose_video": "v/l.mp4",
        "win_score": 3.0,
        "lose_score": 2.0,
        "margin": 1.0,
    }
    row.update(kw)
    return row


def _write(tmp_path: Path, rows: list[dict], name: str = "pairs.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "pairs_stats.py"), *args],
        capture_output=True, text=True,
    )


# ---------------------------------------------------------------- module layer


def test_bucket_upper_edges_lo_inclusive_hi_exclusive():
    # Base pins 0.25 and 1.0; pin the remaining two edges exactly.
    profile = ps.profile_pairs([_pair(margin=0.5), _pair(margin=2.0)])
    assert profile["margin"]["buckets"] == {
        "lt_0.25": 0,
        "0.25_to_0.5": 0,
        "0.5_to_1": 1,   # 0.5 is lo-inclusive here, not in 0.25_to_0.5
        "1_to_2": 0,
        "ge_2": 1,       # 2.0 is lo-inclusive here, not in 1_to_2
    }


def test_negative_margin_zero_buckets_observation():
    # Observation: a stale/hand-edited file with win < lose still counts in
    # the stats but lands in *no* histogram bucket (all lo bounds >= 0.0).
    margin = ps.profile_pairs([_pair(margin=-1.0)])["margin"]
    assert margin["count"] == 1
    assert margin["min"] == -1.0
    assert margin["max"] == -1.0
    assert sum(margin["buckets"].values()) == 0


def test_bool_margin_counted_as_float_observation():
    # Observation: isinstance(True, (int, float)) is True, so a bool margin
    # is silently counted as 1.0 and lands in 1_to_2 (same family of quirk
    # as the pairs_check bool handling; pinned as-is, not a bug report).
    margin = ps.profile_pairs([_pair(margin=True)])["margin"]
    assert margin["count"] == 1
    assert margin["min"] == 1.0
    assert margin["max"] == 1.0
    assert margin["buckets"]["1_to_2"] == 1


def test_string_margin_ignored_margin_none():
    # A string margin fails the isinstance gate; with no numeric margins
    # the whole margin block stays None.
    profile = ps.profile_pairs([_pair(margin="0.5")])
    assert profile["margin"] is None
    # ...while the numeric score blocks are still profiled.
    assert profile["win_score"]["count"] == 1


def test_nan_margin_stats_nan_buckets_zero_observation():
    # Observation: float('nan') passes the isinstance gate, poisons every
    # stat to nan, and matches no bucket (all nan comparisons are False).
    margin = ps.profile_pairs([_pair(margin=float("nan"))])["margin"]
    assert margin["count"] == 1
    assert margin["min"] != margin["min"]  # nan
    assert margin["median"] != margin["median"]
    assert margin["mean"] != margin["mean"]
    assert margin["max"] != margin["max"]
    assert sum(margin["buckets"].values()) == 0


def test_non_string_prompt_id_excluded_from_coverage():
    # prompt_id=123 keeps the row (and the row stays complete) but is
    # excluded from prompt coverage entirely.
    profile = ps.profile_pairs([_pair(prompt_id=123)])
    assert profile["rows"] == 1
    assert profile["complete_rows"] == 1
    assert profile["unique_prompts"] == 0
    assert profile["pairs_per_prompt"] == {}


def test_unknown_extra_keys_ignored_row_still_complete():
    profile = ps.profile_pairs([_pair(extra="zz", another=1)])
    assert profile["complete_rows"] == 1
    assert profile["incomplete_rows"] == 0


def test_non_string_self_pair_not_counted_observation():
    # Observation: self-pair detection requires win_video to be a str, so
    # an int win/lose pair with equal values is not counted.
    profile = ps.profile_pairs([_pair(win_video=7, lose_video=7)])
    assert profile["self_pairs"] == 0
    # ...and non-string clips never enter concentration either.
    assert profile["winners"]["distinct"] == 0
    assert profile["losers"]["distinct"] == 0


def test_scores_profiled_without_margin():
    # Margin is optional for the score blocks: a row without it still
    # feeds win/lose stats, leaves margin None, and is *incomplete*
    # (margin is one of the seven required keys).
    row = _pair()
    del row["margin"]
    profile = ps.profile_pairs([row])
    assert profile["margin"] is None
    assert profile["win_score"]["count"] == 1
    assert profile["lose_score"]["count"] == 1
    assert profile["complete_rows"] == 0
    assert profile["incomplete_rows"] == 1


def test_winner_top_truncated_at_five():
    rows = [_pair(prompt_id=f"p{i}", win_video=f"v/w{i}.mp4")
            for i in range(6)]
    winners = ps.profile_pairs(rows)["winners"]
    assert winners["distinct"] == 6
    assert winners["max_single_clip"] == 1
    assert len(winners["top"]) == 5  # hard truncation at five entries


def test_distribution_tie_breaks_key_ascending():
    rows = [_pair(win_video="v/b.mp4"), _pair(win_video="v/a.mp4")]
    top = ps.profile_pairs(rows)["winners"]["top"]
    assert list(top.items()) == [("v/a.mp4", 1), ("v/b.mp4", 1)]


def test_even_count_median_averages_middle_two():
    margin = ps.profile_pairs([_pair(margin=1.0), _pair(margin=2.0)])["margin"]
    assert margin["count"] == 2
    assert margin["median"] == 1.5
    assert margin["mean"] == 1.5


# ----------------------------------------------------------------- CLI layer


def test_cli_empty_file_exit_0_zero_profile(tmp_path):
    pairs = _write(tmp_path, [])
    proc = _run_cli("--pairs", str(pairs))
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    profile = json.loads(proc.stdout)
    assert profile["rows"] == 0
    assert profile["bad_json_lines"] == 0
    assert profile["margin"] is None
    assert profile["winners"] == {"distinct": 0, "max_single_clip": 0,
                                  "top": {}}


def test_cli_out_file_bytes_equal_stdout(tmp_path):
    pairs = _write(tmp_path, [_pair()])
    out = tmp_path / "stats.json"
    proc = _run_cli("--pairs", str(pairs), "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    # stdout is print(text) and the file is write_text(text + "\n") —
    # byte-identical, trailing newline included.
    assert out.read_bytes() == proc.stdout.encode("utf-8")


def test_cli_missing_pairs_argparse_exit_2():
    proc = _run_cli()
    assert proc.returncode == 2
    assert "--pairs" in proc.stderr
    assert "required" in proc.stderr


def test_cli_out_directory_exit_1_observation(tmp_path):
    # Observation: an unwritable --out target is not guarded — the
    # IsADirectoryError traceback escapes and the exit code is 1.
    pairs = _write(tmp_path, [_pair()])
    proc = _run_cli("--pairs", str(pairs), "--out", str(tmp_path))
    assert proc.returncode == 1
    assert "IsADirectoryError" in proc.stderr


def test_cli_non_ascii_values_unescaped(tmp_path):
    # ensure_ascii=False: surfaced non-ASCII values (winner clip names)
    # stay as UTF-8 text, with no \uXXXX escapes anywhere on stdout.
    pairs = _write(tmp_path, [_pair(prompt_id="提示一",
                                    win_video="v/貓.mp4")])
    proc = _run_cli("--pairs", str(pairs))
    assert proc.returncode == 0, proc.stderr
    assert "v/貓.mp4" in proc.stdout
    assert "\\u" not in proc.stdout
    profile = json.loads(proc.stdout)
    assert profile["winners"]["top"] == {"v/貓.mp4": 1}


def test_cli_nan_margin_emits_nonstrict_json_observation(tmp_path):
    # Observation: a NaN margin (tolerant json.loads accepts the NaN
    # token) reaches stdout as non-strict "NaN" literals on exactly the
    # four stat lines (max / mean / median / min — sorted-key order, so
    # min is last and carries no trailing comma).
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        '{"prompt_id": "p1", "prompt": "x", "win_video": "v/w.mp4", '
        '"lose_video": "v/l.mp4", "win_score": 3.0, "lose_score": 2.0, '
        '"margin": NaN}\n',
        encoding="utf-8",
    )
    proc = _run_cli("--pairs", str(path))
    assert proc.returncode == 0, proc.stderr
    nan_lines = [ln.strip() for ln in proc.stdout.splitlines()
                 if "NaN" in ln]
    assert nan_lines == [
        '"max": NaN,',
        '"mean": NaN,',
        '"median": NaN,',
        '"min": NaN'
    ]
