# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/gen_candidates.py (P1a DPO candidate mining).

The base suite tests/test_p1a_gen_candidates.py covers the happy paths:
probe_ok accept/reject (codec, silence, inclusive fps/duration bounds,
probe exception), fresh run + seed recording, full resume with lazy
pipeline load, single-candidate regeneration, regen-still-invalid and
generation-exception exit codes, --limit truncation, --seed-base
override. These tests pin the boundaries it does not cover, mirroring
the harness of tests/test_p1a_pairs_stats_boundaries.py. Every value
below was probed against the real module + CLI before being written
down. No GPU, torch, ffmpeg, network, or real pipeline required.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "gen_candidates", ROOT / "scripts" / "gen_candidates.py"
)
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)

SPEC = gc.MODELS["ti2v-5b"]  # fps=24, native_seconds=5 → min duration 4.5

GOOD_INFO = {
    "video_codec": "h264",
    "fps": 24.0,
    "duration": 5.0,
    "has_audio": True,
    "audio_codec": "aac",
}

ROWS = [
    {"id": "p01", "prompt": "a calm lake at dawn"},
    {"id": "p02", "prompt": "busy street timelapse"},
]


def _rows_text(rows=ROWS) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _run_main(monkeypatch, tmp_path, probe_map=None, extra_args=(),
              gen_fail=(), regen_map=None, rows_text=None, out_name="candidates"):
    """Run gc.main() with fake probe/mux/pipeline (mirrors the base harness).

    probe_map is caller-owned and mutated in place (fake_mux leaves a
    probe-valid entry behind), so a second call against the same
    tmp_path sees the first run's clips as resume-valid.
    """
    if probe_map is None:
        probe_map = {}
    regen_map = regen_map or {}
    calls = {"load": 0, "gen": [], "mux": []}

    def _key(path):
        p = Path(path)
        return f"{p.parent.name}/{p.name}"

    def fake_probe(path):
        info = probe_map[_key(path)]
        if isinstance(info, Exception):
            raise info
        return info

    def fake_mux(frames_dir, target, fps):
        key = _key(target)
        calls["mux"].append(key)
        Path(target).write_bytes(b"\x00fake")
        probe_map[key] = regen_map.get(key, dict(GOOD_INFO))

    t2v = types.ModuleType("theama.inference.t2v")

    def load_pipeline(model):
        calls["load"] += 1
        return object(), None

    def generate_frames(pipe, spec, prompt, seed=None, num_frames=None):
        calls["gen"].append((prompt, seed))
        if (prompt, seed) in gen_fail:
            raise RuntimeError("boom")
        return ["frame"]

    def save_frames(frames, out_dir):
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "000.png").write_bytes(b"\x00png")

    t2v.load_pipeline = load_pipeline
    t2v.generate_frames = generate_frames
    t2v.save_frames = save_frames

    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)
    monkeypatch.setattr(gc, "probe_mp4", fake_probe)
    # mux_mp4 is imported inside main() from the already-loaded real module.
    monkeypatch.setattr(sys.modules["theama.inference.mux"], "mux_mp4", fake_mux)

    argv = ["gen_candidates.py", "--model", "ti2v-5b", "--out",
            str(tmp_path / out_name), *extra_args]
    if rows_text is not None:
        prompts = tmp_path / "prompts.jsonl"
        prompts.write_text(rows_text, encoding="utf-8")
        argv += ["--prompts", str(prompts)]
    monkeypatch.setattr(sys, "argv", argv)
    code = gc.main()
    return code, calls, tmp_path / out_name, probe_map


# ------------------------------------------------------------------ probe_ok


def test_probe_ok_missing_key_raises_keyerror(monkeypatch):
    # Only probe_mp4 *raising* is swallowed; a probe dict missing a
    # required key propagates KeyError out of probe_ok (observed value —
    # it is NOT treated as "invalid clip").
    for missing in ("has_audio", "duration", "video_codec", "fps"):
        info = {k: v for k, v in GOOD_INFO.items() if k != missing}
        monkeypatch.setattr(gc, "probe_mp4", lambda p, i=info: dict(i))
        with pytest.raises(KeyError) as exc:
            gc.probe_ok(Path("cand_0.mp4"), SPEC)
        assert exc.value.args[0] == missing


def test_probe_ok_extra_keys_ignored(monkeypatch):
    monkeypatch.setattr(
        gc, "probe_mp4",
        lambda p: {**GOOD_INFO, "junk": 1, "streams": [], "format_name": "mp4"},
    )
    assert gc.probe_ok(Path("cand_0.mp4"), SPEC) is True


def test_probe_ok_has_audio_truthy_passthrough(monkeypatch):
    # The final `and info["has_audio"]` returns the raw value, not a
    # coerced bool: truthy string passes through as-is, falsy 0 as 0
    # (observed values — callers only use truthiness).
    monkeypatch.setattr(gc, "probe_mp4", lambda p: {**GOOD_INFO, "has_audio": "yes"})
    assert gc.probe_ok(Path("cand_0.mp4"), SPEC) == "yes"
    monkeypatch.setattr(gc, "probe_mp4", lambda p: {**GOOD_INFO, "has_audio": 0})
    assert gc.probe_ok(Path("cand_0.mp4"), SPEC) == 0


def test_probe_ok_scalar_edges(monkeypatch):
    # No upper bound on duration: a wildly long clip is still "valid".
    monkeypatch.setattr(gc, "probe_mp4", lambda p: {**GOOD_INFO, "duration": 99.0})
    assert gc.probe_ok(Path("cand_0.mp4"), SPEC) is True
    # bool fps: abs(True - 24) = 23 > 0.5 → rejected (isinstance quirk
    # family: bool flows through the arithmetic and lands outside the
    # tolerance window).
    monkeypatch.setattr(gc, "probe_mp4", lambda p: {**GOOD_INFO, "fps": True})
    assert gc.probe_ok(Path("cand_0.mp4"), SPEC) is False


# ------------------------------------------------------------------ argparse


def test_cli_missing_out_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gen_candidates.py", "--prompts", "x.jsonl"])
    with pytest.raises(SystemExit) as exc:
        gc.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "the following arguments are required: --out" in err


def test_cli_invalid_int_and_choice_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["gen_candidates.py", "--out", "o", "--candidates", "abc"],
    )
    with pytest.raises(SystemExit) as exc:
        gc.main()
    assert exc.value.code == 2
    assert "invalid int value: 'abc'" in capsys.readouterr().err

    monkeypatch.setattr(
        sys, "argv",
        ["gen_candidates.py", "--out", "o", "--model", "bogus"],
    )
    with pytest.raises(SystemExit) as exc:
        gc.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice: 'bogus'" in err
    assert "ti2v-5b" in err  # choices list surfaced


# ----------------------------------------------------------- prompts parsing


def test_blank_and_whitespace_lines_skipped(monkeypatch, tmp_path):
    rows_text = (
        '{"id": "p01", "prompt": "a calm lake at dawn"}\n'
        "\n"
        "   \n"
        '{"id": "p02", "prompt": "busy street timelapse"}\n'
    )
    code, calls, _, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2"],
        rows_text=rows_text,
    )
    assert code == 0
    assert calls["gen"] == [
        ("a calm lake at dawn", 1000), ("a calm lake at dawn", 1001),
        ("busy street timelapse", 1000), ("busy street timelapse", 1001),
    ]


def test_bad_json_line_crashes_before_any_output(monkeypatch, tmp_path):
    # json.loads happens at prompts-load time, before the loop and
    # before out_root.mkdir: the run dies with JSONDecodeError and
    # leaves no out dir / no summary (observed value — no tolerance).
    with pytest.raises(json.JSONDecodeError):
        _run_main(
            monkeypatch, tmp_path, extra_args=["--candidates", "2"],
            rows_text='{"id": "p01", "prompt": "a"}\n{broken\n',
        )
    assert not (tmp_path / "candidates").exists()


def test_missing_prompt_key_crashes_before_summary(monkeypatch, tmp_path):
    with pytest.raises(KeyError) as exc:
        _run_main(
            monkeypatch, tmp_path, extra_args=["--candidates", "1"],
            rows_text='{"id": "p01"}\n',
        )
    assert exc.value.args[0] == "prompt"
    assert not (tmp_path / "candidates").exists()


def test_missing_prompts_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv",
        ["gen_candidates.py", "--model", "ti2v-5b",
         "--out", str(tmp_path / "candidates"),
         "--prompts", str(tmp_path / "nope.jsonl")],
    )
    with pytest.raises(FileNotFoundError):
        gc.main()
    assert not (tmp_path / "candidates").exists()


# -------------------------------------------------------------------- limit


def test_limit_zero_is_falsy_keeps_all(monkeypatch, tmp_path):
    # `if args.limit:` treats 0 as "no limit" — the whole list is mined
    # (observed value; deliberate divergence from encode_pairs, where
    # --limit 0 truncates to zero and the run refuses to start).
    code, calls, _, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2", "--limit", "0"],
        rows_text=_rows_text(),
    )
    assert code == 0
    assert len(calls["gen"]) == 4  # 2 prompts × 2 candidates, nothing sliced


def test_limit_negative_and_overshoot_slice_quirks(monkeypatch, tmp_path):
    # Python slice quirk (observed, not a bug report): --limit -1
    # silently drops the last row; --limit 99 keeps everything.
    code, calls, _, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2", "--limit", "-1"],
        rows_text=_rows_text(),
    )
    assert code == 0
    assert calls["gen"] == [
        ("a calm lake at dawn", 1000), ("a calm lake at dawn", 1001),
    ]

    code, calls, _, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2", "--limit", "99"],
        rows_text=_rows_text(),
    )
    assert code == 0
    assert len(calls["gen"]) == 4


# -------------------------------------------------------------- candidates=0


def test_zero_and_negative_candidates_lazy_noop(monkeypatch, tmp_path):
    # range(0) / range(-1) are empty: no generation, the pipeline is
    # never loaded (lazy), exit 0 — but the per-prompt directory is
    # still created (mkdir happens before the k loop), and the summary
    # echoes the raw --candidates value.
    for n, echoed in (("0", 0), ("-1", -1)):
        code, calls, out_root, _ = _run_main(
            monkeypatch, tmp_path, extra_args=["--candidates", n],
            rows_text=_rows_text(), out_name=f"cand_{n}",
        )
        assert code == 0
        assert calls["load"] == 0
        assert calls["gen"] == []
        assert (out_root / "p01").is_dir()
        assert (out_root / "p02").is_dir()
        summary = json.loads((out_root / "candidates_summary.json").read_text())
        assert summary == {
            "model": "ti2v-5b",
            "candidates_per_prompt": echoed,
            "prompts": 2,
            "clips_made_this_run": 0,
            "failures": [],
        }


def test_empty_prompts_file_writes_zero_summary(monkeypatch, tmp_path):
    code, calls, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2"], rows_text="",
    )
    assert code == 0
    assert calls["load"] == 0
    assert out_root.is_dir()  # mkdir at the end still runs
    summary = json.loads((out_root / "candidates_summary.json").read_text())
    assert summary == {
        "model": "ti2v-5b",
        "candidates_per_prompt": 2,
        "prompts": 0,
        "clips_made_this_run": 0,
        "failures": [],
    }


# ------------------------------------------------------------ run semantics


def test_rerun_appends_manifest_rows(monkeypatch, tmp_path):
    # manifest.jsonl is opened in append mode: a follow-up run adds the
    # newly mined candidates without truncating the first run's rows.
    probe_map = {}
    code1, _, out_root, _ = _run_main(
        monkeypatch, tmp_path, probe_map, extra_args=["--candidates", "1"],
        rows_text=_rows_text(),
    )
    assert code1 == 0
    code2, calls2, _, _ = _run_main(
        monkeypatch, tmp_path, probe_map, extra_args=["--candidates", "2"],
        rows_text=_rows_text(),
    )
    assert code2 == 0
    # Run 2 resumes cand_0 everywhere and only mines cand_1.
    assert calls2["gen"] == [
        ("a calm lake at dawn", 1001), ("busy street timelapse", 1001),
    ]
    rows = [
        json.loads(line)
        for line in (out_root / "p01" / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [(r["id"], r["candidate"], r["seed"]) for r in rows] == [
        ("p01", 0, 1000), ("p01", 1, 1001),
    ]
    assert all(set(r) == {"id", "candidate", "seed", "seconds"} for r in rows)


def test_summary_stdout_file_shape_and_fail_line(monkeypatch, tmp_path, capsys):
    code, _, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2"],
        gen_fail={("busy street timelapse", 1001)},
        rows_text=_rows_text(),
    )
    assert code == 1
    out = capsys.readouterr().out
    file_text = (out_root / "candidates_summary.json").read_text()
    # stdout = per-failure lines + the exact summary text + newline;
    # the file holds the same summary text without the trailing newline.
    assert out == "[FAIL] p02 cand 1: boom\n" + file_text + "\n"
    summary = json.loads(file_text)
    assert sorted(summary) == [
        "candidates_per_prompt", "clips_made_this_run", "failures",
        "model", "prompts",
    ]
    assert summary["failures"] == [
        {"id": "p02", "candidate": 1, "error": "boom"},
    ]


def test_non_ascii_id_escaped_in_manifest(monkeypatch, tmp_path):
    # json.dumps default ensure_ascii=True: the prompt id is \u-escaped
    # in manifest.jsonl (observed value), while the directory name on
    # disk keeps the raw unicode.
    code, _, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "1"],
        rows_text='{"id": "場景一", "prompt": "夜市"}\n',
    )
    assert code == 0
    raw = (out_root / "場景一" / "manifest.jsonl").read_text()
    assert "\\u5834\\u666f\\u4e00" in raw
    assert "場景一" not in raw


def test_duplicate_prompt_ids_resume_skip(monkeypatch, tmp_path):
    # Two rows sharing one id share one directory: the second row finds
    # its candidates already probe-valid and generates nothing.
    code, calls, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "2"],
        rows_text=(
            '{"id": "p01", "prompt": "a"}\n'
            '{"id": "p01", "prompt": "a2"}\n'
        ),
    )
    assert code == 0
    assert calls["gen"] == [("a", 1000), ("a", 1001)]
    rows = [
        json.loads(line)
        for line in (out_root / "p01" / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 2  # first row's two candidates only


def test_regen_invalid_message_and_frames_cleanup(monkeypatch, tmp_path):
    # After mux, a still-invalid clip raises "probe failed after mux";
    # the frames dir is already removed by then (cleanup happens before
    # the probe re-check), so only the bad mp4 and no frames remain.
    code, _, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "1"],
        regen_map={"p01/cand_0.mp4": {**GOOD_INFO, "video_codec": "vp9"}},
        rows_text=_rows_text(),
    )
    assert code == 1
    summary = json.loads((out_root / "candidates_summary.json").read_text())
    assert summary["failures"] == [
        {"id": "p01", "candidate": 0, "error": "probe failed after mux"},
    ]
    assert not (out_root / "p01" / "frames_0").exists()
    assert (out_root / "p01" / "cand_0.mp4").exists()  # mux output left behind


def test_frames_dir_removed_after_success(monkeypatch, tmp_path):
    code, _, out_root, _ = _run_main(
        monkeypatch, tmp_path, extra_args=["--candidates", "1"],
        rows_text=_rows_text(),
    )
    assert code == 0
    assert sorted(p.name for p in (out_root / "p01").iterdir()) == [
        "cand_0.mp4", "manifest.jsonl",
    ]
