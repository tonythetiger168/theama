# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/score_eval_set.py + reward.score helpers (P1a).

tests/test_p1a_score_eval_set.py owns the happy path: fresh-run exactness,
numeric-dims aggregation, --out override, the resume contract (keep successes
for the same reward, retry error rows, fully-cached rerun never constructs
the scorer), --no-resume truncation, failure-keeps-exit-0, strict reraise on
the FIRST clip, and smoke/limit/limit-0 truncation. This file pins the edges
around that contract, measured against the real script and the real pure
stdlib helpers (load_successful_scores / summarize_scores) before writing:

- truncation order and slice quirks (--smoke before --limit, --limit -1
  silently drops the last clip, --limit beyond count, --smoke with 1 clip)
- prompts-file failures all crash BEFORE the scorer is constructed (bad JSON
  line, missing file, missing id/prompt keys) and duplicate ids resolve
  last-wins
- --videos pointing at a missing dir or a plain file is a clean exit 1
- --out into a missing parent crashes AFTER the match line is already printed
- --strict mid-loop leaves the earlier rows on disk and writes no summary
- an all-fail run exits 0 with mean_overall null in the summary
- non-ASCII prompts are ASCII-escaped in scores.jsonl (json.dumps default),
  unlike build_av_manifest's ensure_ascii=False manifests — observation pin
- a NaN overall is written as a bare NaN token, and resume then treats the
  row as successful forever (isinstance(nan, float)) — observation pin
- resume keeps rows for clips that no longer exist, so the output can hold
  more rows than clips matched — observation pin
- helper edges: non-dict JSON line raises AttributeError (only
  JSONDecodeError is caught), bool overall/dims count as numeric, string
  overall and empty video paths are dropped, duplicate videos resolve
  last-wins, rows without a reward key are treated as the historical
  default "videoreward", non-dict truthy dims raise AttributeError.

No GPU, torch, transformers, network, or real weights: the reward module is
faked via sys.modules exactly like the base suite; the helpers under test
are the production ones.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "score_eval_set_cli", ROOT / "scripts" / "score_eval_set.py"
)
se = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(se)  # inserts ROOT/src into sys.path itself

from theama.reward.score import load_successful_scores, summarize_scores

PROMPTS = [
    {"id": "p01", "prompt": "a calm lake at dawn"},
    {"id": "p02", "prompt": "busy street timelapse"},
    {"id": "p03", "prompt": "night market crowd"},
]
DEFAULT_SCORE = (0.75, {"flicker": 0.5})


def _write_prompts(path: Path, rows=PROMPTS) -> None:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _touch_clip(videos: Path, pid: str, k: int = 1) -> Path:
    d = videos / pid
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"cand_{k}.mp4"
    p.write_bytes(b"\x00fake")
    return p


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _fake_reward_module(monkeypatch, score_map=None, fail=()) -> dict:
    """Install a fake theama.reward.score into sys.modules; return call log."""
    calls = {"constructed": [], "load": 0, "score": []}
    score_map = score_map or {}
    fail = set(fail)

    class FakeScorer:
        def __init__(self, spec_name, device="cuda"):
            calls["constructed"].append((spec_name, device))

        def load(self):
            calls["load"] += 1

        def score(self, video, prompt):
            calls["score"].append((video, prompt))
            if video in fail:
                raise RuntimeError("boom")
            overall, dims = score_map.get(video, DEFAULT_SCORE)
            return types.SimpleNamespace(overall=overall, dims=dims)

    mod = types.ModuleType("theama.reward.score")
    mod.VideoRewardScorer = FakeScorer
    mod.load_successful_scores = load_successful_scores
    mod.summarize_scores = summarize_scores
    monkeypatch.setitem(sys.modules, "theama.reward.score", mod)
    return calls


def _run(monkeypatch, tmp_path, clips, extra_args=(), score_map=None, fail=(),
         prompts_rows=PROMPTS, prompts_raw=None):
    """Run se.main() with a fake reward module; return (calls, videos)."""
    calls = _fake_reward_module(monkeypatch, score_map=score_map, fail=fail)
    videos = tmp_path / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for pid, k in clips:
        _touch_clip(videos, pid, k)
    prompts = tmp_path / "prompts.jsonl"
    if prompts_raw is not None:
        prompts.write_text(prompts_raw, encoding="utf-8")
    else:
        _write_prompts(prompts, rows=prompts_rows)
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", str(videos),
        "--prompts", str(prompts), *extra_args,
    ])
    return calls, videos


# ------------------------------------------------------------- truncation


def test_limit_negative_silently_drops_last_clip_observation(
    monkeypatch, tmp_path
):
    """--limit -1 slices items[:-1]: p03 is dropped with no warning and the
    run still exits 0. Python slice quirk pinned as an observation, matching
    the same flag's quirk in encode_av_latents."""
    calls, videos = _run(
        monkeypatch, tmp_path, [("p01", 1), ("p02", 1), ("p03", 1)],
        extra_args=["--limit", "-1"],
    )
    code = se.main()
    assert code == 0
    assert [Path(v).parent.name for v, _ in calls["score"]] == ["p01", "p02"]
    assert len(_rows(videos / "scores.jsonl")) == 2


def test_smoke_slices_before_limit(monkeypatch, tmp_path):
    """items[:2] (--smoke) runs before items[:limit]: --smoke --limit 1 scores
    exactly one clip, while --limit 5 --smoke still scores two."""
    calls, _ = _run(
        monkeypatch, tmp_path / "a", [("p01", 1), ("p02", 1), ("p03", 1)],
        extra_args=["--smoke", "--limit", "1"],
    )
    assert se.main() == 0
    assert len(calls["score"]) == 1

    calls2, _ = _run(
        monkeypatch, tmp_path / "b", [("p01", 1), ("p02", 1), ("p03", 1)],
        extra_args=["--limit", "5", "--smoke"],
    )
    assert se.main() == 0
    assert len(calls2["score"]) == 2


def test_smoke_with_fewer_than_two_clips(monkeypatch, tmp_path):
    calls, videos = _run(monkeypatch, tmp_path, [("p01", 1)],
                         extra_args=["--smoke"])
    assert se.main() == 0
    assert len(calls["score"]) == 1
    assert len(_rows(videos / "scores.jsonl")) == 1


def test_limit_beyond_clip_count_scores_everything(monkeypatch, tmp_path):
    calls, videos = _run(
        monkeypatch, tmp_path, [("p01", 1), ("p02", 1)],
        extra_args=["--limit", "99"],
    )
    assert se.main() == 0
    assert len(calls["score"]) == 2
    assert len(_rows(videos / "scores.jsonl")) == 2


# ------------------------------------------------------------ prompts file


def test_prompts_bad_json_line_crashes_before_scorer(monkeypatch, tmp_path):
    calls, _ = _run(
        monkeypatch, tmp_path, [("p01", 1)],
        prompts_raw='{"id": "p01", "prompt": "x"}\nNOT-JSON\n',
    )
    with pytest.raises(json.JSONDecodeError, match="Expecting value"):
        se.main()
    assert calls["constructed"] == []  # scorer never touched


def test_prompts_missing_file_crashes_before_scorer(monkeypatch, tmp_path):
    calls = _fake_reward_module(monkeypatch)
    videos = tmp_path / "videos"
    _touch_clip(videos, "p01")
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", str(videos),
        "--prompts", str(tmp_path / "nope.jsonl"),
    ])
    with pytest.raises(FileNotFoundError):
        se.main()
    assert calls["constructed"] == []


def test_prompts_duplicate_id_later_row_wins(monkeypatch, tmp_path):
    calls, _ = _run(
        monkeypatch, tmp_path, [("p01", 1)],
        prompts_rows=[{"id": "p01", "prompt": "first"},
                      {"id": "p01", "prompt": "second"}],
    )
    assert se.main() == 0
    assert calls["score"] == [
        (str(tmp_path / "videos" / "p01" / "cand_1.mp4"), "second")
    ]


def test_prompts_row_missing_keys_raise_keyerror(monkeypatch, tmp_path):
    _, _ = _run(monkeypatch, tmp_path, [("p01", 1)],
                prompts_rows=[{"id": "p01"}])
    with pytest.raises(KeyError, match="'prompt'"):
        se.main()
    _, _ = _run(monkeypatch, tmp_path, [("p01", 1)],
                prompts_rows=[{"prompt": "x"}])
    with pytest.raises(KeyError, match="'id'"):
        se.main()


# ------------------------------------------------------------- videos path


def test_videos_missing_dir_or_plain_file_is_clean_exit_1(
    monkeypatch, tmp_path, capsys
):
    for videos in (tmp_path / "missing", tmp_path / "afile"):
        if videos.name == "afile":
            videos.write_text("x")
        calls = _fake_reward_module(monkeypatch)
        prompts = tmp_path / "prompts.jsonl"
        _write_prompts(prompts)
        monkeypatch.setattr(sys, "argv", [
            "score_eval_set.py", "--videos", str(videos),
            "--prompts", str(prompts),
        ])
        assert se.main() == 1
        assert capsys.readouterr().err == "no MP4s matched to eval prompts\n"
        assert calls["constructed"] == []


def test_out_nested_missing_parent_crashes_after_match_line(
    monkeypatch, tmp_path, capsys
):
    """The 'N clips matched' line is already on stdout when open('a') fails;
    no scores file and no summary are written. Observation pin."""
    deep_out = tmp_path / "deep" / "dir" / "scores.jsonl"
    _run(monkeypatch, tmp_path, [("p01", 1)],
         extra_args=["--out", str(deep_out)])
    with pytest.raises(FileNotFoundError):
        se.main()
    assert capsys.readouterr().out == (
        "1 clips matched: 0 already scored, 1 to score\n"
    )
    assert not deep_out.exists()
    assert not (tmp_path / "deep" / "dir" / "scores.summary.json").exists()


# ------------------------------------------------------- failures / strict


def test_strict_midloop_keeps_prior_rows_and_writes_no_summary(
    monkeypatch, tmp_path
):
    """Base pins strict failing on the FIRST clip (empty output). Mid-loop the
    append-mode file already holds the earlier success rows; the reraise
    leaves them on disk and the summary sidecar is never written."""
    vb = str(tmp_path / "videos" / "p02" / "cand_1.mp4")
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1), ("p02", 1)],
                     extra_args=["--strict"], fail={vb})
    with pytest.raises(RuntimeError, match="boom"):
        se.main()
    rows = _rows(videos / "scores.jsonl")
    assert len(rows) == 1
    assert rows[0]["prompt_id"] == "p01" and rows[0]["overall"] == 0.75
    assert not (videos / "scores.summary.json").exists()


def test_all_clips_fail_exit_zero_with_null_mean_summary(
    monkeypatch, tmp_path, capsys
):
    va = str(tmp_path / "videos" / "p01" / "cand_1.mp4")
    vb = str(tmp_path / "videos" / "p02" / "cand_1.mp4")
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1), ("p02", 1)],
                     fail={va, vb})
    assert se.main() == 0  # documented: rerun retries failed rows
    assert capsys.readouterr().err.splitlines()[-1] == (
        "2 clip(s) failed to score (rerun to retry)"
    )
    summary = json.loads((videos / "scores.summary.json").read_text())
    assert summary == {
        "reward": "videoreward", "scored": 0, "failed": 2,
        "mean_overall": None, "dims": {},
    }
    assert '"mean_overall": null' in (videos / "scores.summary.json").read_text()


# ------------------------------------------------------------- output shape


def test_unicode_prompt_ascii_escaped_in_scores_file_observation(
    monkeypatch, tmp_path
):
    """json.dumps default ensure_ascii=True escapes the prompt in the file
    (unlike build_av_manifest's ensure_ascii=False manifests); the value
    still round-trips. Observation pin."""
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1)],
                     prompts_rows=[{"id": "p01", "prompt": "夜市的燈籠"}])
    assert se.main() == 0
    raw = (videos / "scores.jsonl").read_text()
    assert "夜市的燈籠" not in raw
    assert "\\u591c\\u5e02\\u7684\\u71c8\\u7c60" in raw
    assert json.loads(raw)["prompt"] == "夜市的燈籠"


def test_custom_reward_name_propagates_to_scorer_rows_and_summary(
    monkeypatch, tmp_path
):
    calls, videos = _run(monkeypatch, tmp_path, [("p01", 1)],
                         extra_args=["--reward", "my-rm"])
    assert se.main() == 0
    assert calls["constructed"] == [("my-rm", "cuda")]
    assert _rows(videos / "scores.jsonl")[0]["reward"] == "my-rm"
    summary = json.loads((videos / "scores.summary.json").read_text())
    assert summary["reward"] == "my-rm"


def test_stdout_exact_four_line_shape(monkeypatch, tmp_path, capsys):
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1)])
    assert se.main() == 0
    assert capsys.readouterr().out == (
        "1 clips matched: 0 already scored, 1 to score\n"
        "p01 cand_1.mp4: 0.7500\n"
        f"wrote 1 rows -> {videos / 'scores.jsonl'}\n"
        'summary: {"reward": "videoreward", "scored": 1, "failed": 0, '
        '"mean_overall": 0.75, "dims": {"flicker": 0.5}} -> '
        f"{videos / 'scores.summary.json'}\n"
    )


def test_failed_stderr_and_error_row_exact_shapes(
    monkeypatch, tmp_path, capsys
):
    va = str(tmp_path / "videos" / "p01" / "cand_1.mp4")
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1)], fail={va})
    assert se.main() == 0
    assert capsys.readouterr().err == (
        "p01 cand_1.mp4: FAILED (RuntimeError: boom)\n"
        "1 clip(s) failed to score (rerun to retry)\n"
    )
    assert (videos / "scores.jsonl").read_text() == (
        '{"prompt_id": "p01", "prompt": "a calm lake at dawn", '
        f'"video": "{va}", '
        '"reward": "videoreward", "error": "RuntimeError: boom"}\n'
    )


def test_int_overall_renders_as_fixed_point_and_stays_int_in_json(
    monkeypatch, tmp_path, capsys
):
    va = str(tmp_path / "videos" / "p01" / "cand_1.mp4")
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1)],
                     score_map={va: (1, {"f": 1})})
    assert se.main() == 0
    assert "p01 cand_1.mp4: 1.0000\n" in capsys.readouterr().out
    row = _rows(videos / "scores.jsonl")[0]
    assert row["overall"] == 1 and isinstance(row["overall"], int)
    assert '"overall": 1,' in (videos / "scores.jsonl").read_text()


def test_nan_overall_written_and_never_rescored_observation(
    monkeypatch, tmp_path, capsys
):
    """A NaN overall serializes as a bare NaN token (non-standard JSON) and
    poisons mean_overall; because isinstance(nan, float) is True, resume
    treats the row as successful and never re-scores it. Observation pin."""
    va = str(tmp_path / "videos" / "p01" / "cand_1.mp4")
    _, videos = _run(monkeypatch, tmp_path, [("p01", 1)],
                     score_map={va: (float("nan"), {"f": 0.5})})
    assert se.main() == 0
    assert '"overall": NaN' in (videos / "scores.jsonl").read_text()
    assert '"mean_overall": NaN' in (
        videos / "scores.summary.json"
    ).read_text()
    capsys.readouterr()
    # resume: the NaN row is "successful", so nothing is scored again
    calls = _fake_reward_module(monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", str(videos),
        "--prompts", str(tmp_path / "prompts.jsonl"),
    ])
    assert se.main() == 0
    assert calls["constructed"] == [] and calls["score"] == []
    assert capsys.readouterr().out.startswith(
        "1 clips matched: 1 already scored, 0 to score\n"
    )


# ------------------------------------------------------------------- resume


def test_resume_keeps_rows_for_deleted_clips_observation(
    monkeypatch, tmp_path, capsys
):
    """kept rows are rewritten unconditionally: a row whose clip no longer
    exists survives, so the output holds MORE rows than clips matched and the
    summary counts it (scored 2 over 1 clip). Observation pin."""
    calls = _fake_reward_module(monkeypatch)
    videos = tmp_path / "videos"
    _touch_clip(videos, "p01")
    prompts = tmp_path / "prompts.jsonl"
    _write_prompts(prompts)
    out = videos / "scores.jsonl"
    stale = {
        "prompt_id": "p99", "prompt": "gone",
        "video": str(videos / "p99" / "cand_1.mp4"),
        "reward": "videoreward", "overall": 0.3, "dims": {},
    }
    out.write_text(json.dumps(stale) + "\n")
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", str(videos),
        "--prompts", str(prompts),
    ])
    assert se.main() == 0
    assert "1 clips matched: 0 already scored, 1 to score\n" in (
        capsys.readouterr().out
    )
    assert [r["prompt_id"] for r in _rows(out)] == ["p99", "p01"]
    summary = json.loads((videos / "scores.summary.json").read_text())
    assert summary["scored"] == 2
    assert summary["mean_overall"] == pytest.approx((0.3 + 0.75) / 2)


def test_resume_compacts_corrupt_lines_away(monkeypatch, tmp_path):
    """A malformed line inside an existing scores.jsonl is skipped by
    load_successful_scores and the compaction rewrite drops it for good."""
    calls = _fake_reward_module(monkeypatch)
    videos = tmp_path / "videos"
    _touch_clip(videos, "p01")
    prompts = tmp_path / "prompts.jsonl"
    _write_prompts(prompts)
    out = videos / "scores.jsonl"
    good = {
        "prompt_id": "p01", "prompt": "a calm lake at dawn",
        "video": str(videos / "p01" / "cand_1.mp4"),
        "reward": "videoreward", "overall": 0.111, "dims": {},
    }
    out.write_text(json.dumps(good) + "\nCORRUPT-LINE\n")
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", str(videos),
        "--prompts", str(prompts),
    ])
    assert se.main() == 0
    assert calls["score"] == []  # good row resumed, nothing re-scored
    assert out.read_text() == json.dumps(good) + "\n"


# ------------------------------------------------------------ CLI argparse


def test_argparse_errors_exit_2(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["score_eval_set.py"])
    with pytest.raises(SystemExit) as exc:
        se.main()
    assert exc.value.code == 2
    assert "the following arguments are required: --videos" in (
        capsys.readouterr().err
    )
    monkeypatch.setattr(sys, "argv", [
        "score_eval_set.py", "--videos", "v", "--limit", "abc",
    ])
    with pytest.raises(SystemExit) as exc:
        se.main()
    assert exc.value.code == 2
    assert "argument --limit: invalid int value: 'abc'" in (
        capsys.readouterr().err
    )


# ------------------------------------- load_successful_scores helper edges


def test_load_non_dict_json_line_raises_attributeerror_observation(tmp_path):
    """Only JSONDecodeError is caught: a well-formed JSON list row reaches
    row.get and raises. Docstring says 'malformed lines are skipped' — the
    pin records the actual contract for non-dict JSON. Observation pin."""
    f = tmp_path / "scores.jsonl"
    f.write_text("[1, 2]\n")
    with pytest.raises(AttributeError):
        load_successful_scores(f, reward="videoreward")


def test_load_keeps_bool_overall_observation(tmp_path):
    f = tmp_path / "scores.jsonl"
    row = {"video": "v.mp4", "overall": True, "reward": "videoreward"}
    f.write_text(json.dumps(row) + "\n")
    assert load_successful_scores(f, reward="videoreward") == {"v.mp4": row}


def test_load_drops_string_overall_and_empty_or_missing_video(tmp_path):
    f = tmp_path / "scores.jsonl"
    f.write_text(
        json.dumps({"video": "v.mp4", "overall": "0.9",
                    "reward": "videoreward"}) + "\n"
        + json.dumps({"overall": 0.5, "reward": "videoreward"}) + "\n"
        + json.dumps({"video": "", "overall": 0.5,
                      "reward": "videoreward"}) + "\n"
    )
    assert load_successful_scores(f, reward="videoreward") == {}


def test_load_duplicate_video_later_row_wins(tmp_path):
    f = tmp_path / "scores.jsonl"
    first = {"video": "v.mp4", "overall": 0.1, "reward": "videoreward"}
    second = {"video": "v.mp4", "overall": 0.9, "reward": "videoreward"}
    f.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    assert load_successful_scores(f, reward="videoreward") == {
        "v.mp4": second
    }


def test_load_row_without_reward_key_is_historical_videoreward(tmp_path):
    f = tmp_path / "scores.jsonl"
    row = {"video": "v.mp4", "overall": 0.5}
    f.write_text(json.dumps(row) + "\n")
    assert load_successful_scores(f, reward="videoreward") == {"v.mp4": row}
    assert load_successful_scores(f, reward="other") == {}
    assert load_successful_scores(f, reward=None) == {"v.mp4": row}


def test_load_missing_file_returns_empty_dict(tmp_path):
    assert load_successful_scores(tmp_path / "nope.jsonl",
                                  reward="videoreward") == {}


# ------------------------------------------- summarize_scores helper edges


def test_summarize_all_failed_rows_yields_null_mean():
    assert summarize_scores([{"error": "x"}, {"overall": "bad"}]) == {
        "scored": 0, "failed": 2, "mean_overall": None, "dims": {},
    }


def test_summarize_non_dict_truthy_dims_raise_observation():
    """dims passes through `r.get('dims') or {}`: a truthy non-dict (str,
    list) reaches .items() and raises; a falsy non-dict collapses to {}.
    Observation pin."""
    with pytest.raises(AttributeError):
        summarize_scores([{"overall": 0.5, "dims": "x"}])
    with pytest.raises(AttributeError):
        summarize_scores([{"overall": 0.5, "dims": [1]}])
    assert summarize_scores([{"overall": 0.5, "dims": ""}])["dims"] == {}


def test_summarize_bool_dims_count_as_numeric_observation():
    out = summarize_scores([
        {"overall": 0.5, "dims": {"a": True}},
        {"overall": 0.5, "dims": {"a": False}},
    ])
    assert out["dims"] == {"a": 0.5}  # (1.0 + 0.0) / 2


def test_summarize_string_dim_values_are_skipped():
    out = summarize_scores([{"overall": 0.5, "dims": {"a": "hi", "b": 1.0}}])
    assert out["dims"] == {"b": 1.0}
