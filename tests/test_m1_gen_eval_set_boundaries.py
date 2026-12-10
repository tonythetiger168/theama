# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/gen_eval_set.py (M1 eval-set MP4 generation).

The base suite tests/test_m1_gen_eval_set.py pins the resume contract happy
paths (probe_ok accept/reject incl. fps/duration boundaries, full-resume
lazy load, invalid/corrupt regen, final gate failure, fresh run, --limit
truncation, i2v abort message substring). This file pins the boundaries the
base suite leaves open, all probed against the real script + real CLI
first (先實測後落稿):

- load_eval_set raw-loader edges: blank/whitespace lines skipped, missing
  file raises a RAW FileNotFoundError (no friendly wrapper — contrast with
  the gen_cjk_images loader), bad JSON lines propagate JSONDecodeError,
  and non-dict rows are ACCEPTED by the loader (observed) then crash the
  CLI with TypeError at row['id'].
- Missing-row-key crash points: 'id' is read during the resume scan
  (BEFORE any pipeline load); 'category' is read at the "[gen ]" print
  (AFTER load) — two distinct failure windows.
- Empty eval file exits 0 with a zero-row summary and never loads the
  pipeline (contrast: gen_cjk_images loader rejects empty).
- --limit slicing quirks: 0 is falsy → no slicing; -1 drops the last row
  (same-flag quirk family as encode_av_latents / score_eval_set /
  gen_cjk_images); the slice happens BEFORE the resume scan and the final
  gate, so junk MP4s outside the slice are never probed.
- argparse exit-2 tails: invalid --model choice lists sorted(MODELS) =
  i2v-a14b, t2v-a14b, ti2v-5b; missing --out; bad --limit/--seed ints.
- i2v abort sequence: the pipeline IS loaded first, one "[gen ]" line is
  printed, then SystemExit carries the full guidance message as its code;
  summary/manifest are never written.
- Pass-throughs: --seed reaches generate_frames per row, --model-path and
  --no-offload reach load_pipeline verbatim.
- Cross-model probe gate: a 16 fps MP4 is valid for t2v-a14b (spec fps 16)
  but is deleted and regenerated under ti2v-5b (spec fps 24) — resume
  validity is model-relative.
- Output byte forms: summary.json indent=2 four-key order with NO
  trailing newline vs the compact stdout line; manifest records carry
  five keys (id/model/seed/seconds_wall/probe) with the probe dict
  embedded; "[ ok ]" lines render wall time and probe duration (:.2f);
  "[gen ]" truncates the prompt at 60 chars.
- Final-gate probe-exception arm: a file that probes fine right after mux
  but raises at the gate lands in failed (distinct from the base suite's
  regen-still-invalid arm).
- Resume retains a pre-existing manifest.jsonl byte-exact and appends;
  --out nested parents are created; the default --eval-set path resolves
  to the repo's 50-row t2v_v1.jsonl seed (first id T2V-001).

No GPU, torch, ffmpeg, or real pipeline: probe/mux/pipeline hooks are
faked, mirroring the base harness. Zero overlap with
tests/test_m1_gen_eval_set.py or any in-flight boundary branch.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "gen_eval_set", ROOT / "scripts" / "gen_eval_set.py"
)
ge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ge)

# ti2v-5b spec: fps=24, native_seconds=5 → expected_fps 24, min_seconds 4.5.
GOOD_INFO = {
    "video_codec": "h264",
    "fps": 24.0,
    "duration": 5.0,
    "has_audio": True,
    "audio_codec": "aac",
}

ROWS = [
    {"id": "p01", "category": "nature", "prompt": "a calm lake at dawn"},
    {"id": "p02", "category": "urban", "prompt": "busy street timelapse"},
]

I2V_ABORT_MESSAGE = (
    "I2V eval needs conditioning frames; T2V eval set is text-only. "
    "Use --model ti2v-5b (its TI2V weights run text-only) for now."
)


def _run_main(monkeypatch, capsys, tmp_path, rows=ROWS, extra_args=(),
              model="ti2v-5b", pre=(), probe_map=None, regen_map=None,
              gate_raise=(), raw_eval=None, write_eval=True,
              manifest_pre=None):
    """Run ge.main() with fake probe/mux/pipeline hooks.

    probe_map: filename → info dict or Exception (scan-time state).
    regen_map: filename → info the fake mux leaves probe-able behind.
    gate_raise: filenames whose post-rec (gate) probe raises; implemented
    with a per-file call counter (scan → rec → gate).
    """
    calls = {"load": [], "gen": [], "mux": [], "probe": []}
    probe_map = dict(probe_map or {})
    regen_map = regen_map or {}
    stage = {}

    def fake_probe(path):
        name = Path(path).name
        calls["probe"].append(name)
        stage[name] = stage.get(name, 0) + 1
        if name in gate_raise and stage[name] >= 3:
            raise RuntimeError("gate boom")
        info = probe_map.get(name, dict(GOOD_INFO))
        if isinstance(info, Exception):
            raise info
        return info

    def fake_mux(frames_dir, target, fps):
        name = Path(target).name
        calls["mux"].append(name)
        Path(target).write_bytes(b"\x00fake")
        probe_map[name] = regen_map.get(name, dict(GOOD_INFO))

    t2v = types.ModuleType("theama.inference.t2v")

    def load_pipeline(model, offload=True, model_path=None):
        calls["load"].append((model, offload, model_path))
        return object(), None

    def generate_frames(pipe, spec, prompt, seed):
        calls["gen"].append((prompt, seed))
        return ["frame"]

    t2v.load_pipeline = load_pipeline
    t2v.generate_frames = generate_frames
    t2v.save_frames = lambda frames, out_dir: None

    i2v = types.ModuleType("theama.inference.i2v")

    def load_i2v_pipeline(model, offload=True):
        calls["load"].append(("i2v", model, offload))
        return object(), None

    i2v.load_i2v_pipeline = load_i2v_pipeline
    i2v.generate_frames_i2v = lambda *a, **k: pytest.fail("i2v gen not expected")

    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)
    monkeypatch.setitem(sys.modules, "theama.inference.i2v", i2v)
    monkeypatch.setattr(ge, "probe_mp4", fake_probe)
    monkeypatch.setattr(ge, "mux_mp4", fake_mux)

    eval_path = tmp_path / "eval.jsonl"
    if raw_eval is not None:
        eval_path.write_text(raw_eval, encoding="utf-8")
    elif write_eval:
        eval_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in pre:
        (out_dir / name).write_bytes(b"\x00old")
    if manifest_pre is not None:
        (out_dir / "manifest.jsonl").write_text(manifest_pre,
                                                encoding="utf-8")
    argv = ["gen_eval_set.py", "--model", model, "--out", str(out_dir),
            "--eval-set", str(eval_path), *extra_args]
    monkeypatch.setattr(sys, "argv", argv)

    err = None
    try:
        code = ge.main()
    except SystemExit as exc:
        code = exc.code
    except Exception as exc:  # unhandled guard failures are pinned verbatim
        code = "EXC"
        err = exc
    captured = capsys.readouterr()
    return code, calls, out_dir, captured.out, captured.err, err


def _jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------ load_eval_set


def test_load_eval_set_skips_blank_and_whitespace_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"id": "a"}\n\n  \n{"id": "b"}\n', encoding="utf-8")
    assert ge.load_eval_set(p) == [{"id": "a"}, {"id": "b"}]


def test_load_eval_set_missing_file_raises_raw_filenotfound(tmp_path):
    # No friendly wrapper (contrast: gen_cjk_images' loader rewrites this
    # to "T2I eval set not found: ...").
    missing = tmp_path / "nope.jsonl"
    with pytest.raises(FileNotFoundError) as excinfo:
        ge.load_eval_set(missing)
    assert str(excinfo.value) == (
        f"[Errno 2] No such file or directory: '{missing}'")


def test_load_eval_set_bad_json_line_propagates_jsondecodeerror(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text("not json\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError) as excinfo:
        ge.load_eval_set(p)
    assert str(excinfo.value) == "Expecting value: line 1 column 1 (char 0)"


def test_load_eval_set_accepts_non_dict_row_observed(tmp_path):
    # The loader appends whatever json.loads returns; the crash comes later.
    # Observed value.
    p = tmp_path / "e.jsonl"
    p.write_text("[1, 2]\n", encoding="utf-8")
    assert ge.load_eval_set(p) == [[1, 2]]


def test_cli_non_dict_row_crashes_typeerror_observed(monkeypatch, capsys,
                                                     tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, raw_eval="[1, 2]\n")
    assert code == "EXC"
    assert isinstance(err, TypeError)
    assert str(err) == "list indices must be integers or slices, not str"


def test_missing_id_key_raises_before_pipeline_load(monkeypatch, capsys,
                                                    tmp_path):
    # row['id'] is first read by the resume scan, before the lazy import.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path,
        rows=[{"category": "c", "prompt": "p"}])
    assert code == "EXC"
    assert isinstance(err, KeyError) and err.args[0] == "id"
    assert calls["load"] == [] and calls["gen"] == []


def test_missing_category_key_raises_after_pipeline_load(monkeypatch, capsys,
                                                         tmp_path):
    # row['category'] is first read at the "[gen ]" print — the pipeline
    # has already been loaded by then. Two distinct crash windows.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, rows=[{"id": "p01", "prompt": "p"}])
    assert code == "EXC"
    assert isinstance(err, KeyError) and err.args[0] == "category"
    assert calls["load"] == [("ti2v-5b", True, None)]
    assert calls["gen"] == []


# -------------------------------------------------------------- empty set


def test_empty_eval_set_exits_zero_without_loading_pipeline(
        monkeypatch, capsys, tmp_path):
    # Contrast: gen_cjk_images' loader REJECTS an empty set; this script
    # accepts it and gates zero rows.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, rows=[])
    assert code == 0
    assert calls["load"] == [] and calls["gen"] == []
    assert out == '{"model": "ti2v-5b", "total": 0, "ok": 0, "failed": []}\n'
    assert err_s == ""
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary == {"model": "ti2v-5b", "total": 0, "ok": 0,
                       "failed": []}


# ----------------------------------------------------------------- --limit


def test_limit_zero_is_falsy_no_slicing_observed(monkeypatch, capsys,
                                                 tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, extra_args=["--limit", "0"])
    assert code == 0
    assert [p for p, _ in calls["gen"]] == [r["prompt"] for r in ROWS]


def test_limit_minus_one_drops_last_row_observed(monkeypatch, capsys,
                                                 tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, extra_args=["--limit", "-1"])
    assert code == 0
    assert [p for p, _ in calls["gen"]] == [ROWS[0]["prompt"]]
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["total"] == 1


def test_limit_beyond_row_count_keeps_all(monkeypatch, capsys, tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, extra_args=["--limit", "99"])
    assert code == 0
    assert len(calls["gen"]) == 2


def test_limit_slices_before_resume_scan_and_gate(monkeypatch, capsys,
                                                  tmp_path):
    # p02 sits outside the --limit 1 slice: its junk MP4 is never probed,
    # never deleted, and the gate never counts it.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, extra_args=["--limit", "1"],
        pre=("p02.mp4",), probe_map={"p02.mp4": RuntimeError("junk")})
    assert code == 0
    assert calls["mux"] == ["p01.mp4"]
    assert (out_dir / "p02.mp4").read_bytes() == b"\x00old"  # untouched
    assert out.splitlines()[-1] == (
        '{"model": "ti2v-5b", "total": 1, "ok": 1, "failed": []}')


# ----------------------------------------------------------------- argparse


def test_argparse_invalid_model_choice_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv",
                        ["gen_eval_set.py", "--model", "nope",
                         "--out", "/tmp/x"])
    with pytest.raises(SystemExit) as excinfo:
        ge.main()
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "gen_eval_set.py: error: argument --model: invalid choice: 'nope' "
        "(choose from i2v-a14b, t2v-a14b, ti2v-5b)")


def test_argparse_missing_out_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gen_eval_set.py"])
    with pytest.raises(SystemExit) as excinfo:
        ge.main()
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "gen_eval_set.py: error: the following arguments are required: --out")


@pytest.mark.parametrize("flag", ["--limit", "--seed"])
def test_argparse_bad_int_flags_exit_2(monkeypatch, capsys, flag):
    monkeypatch.setattr(sys, "argv",
                        ["gen_eval_set.py", "--out", "/tmp/x", flag, "abc"])
    with pytest.raises(SystemExit) as excinfo:
        ge.main()
    assert excinfo.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"gen_eval_set.py: error: argument {flag}: invalid int value: 'abc'")


# ------------------------------------------------------------------ i2v arm


def test_i2v_loads_pipeline_then_aborts_after_first_gen_line(
        monkeypatch, capsys, tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, model="i2v-a14b")
    # SystemExit carries the full guidance message as its code (a string,
    # hence nonzero); the pipeline was already loaded, one "[gen ]" line
    # was printed, and neither summary nor manifest exists.
    assert code == I2V_ABORT_MESSAGE
    assert calls["load"] == [("i2v", "i2v-a14b", True)]
    assert out == "[gen ] p01 (nature): a calm lake at dawn...\n"
    assert not (out_dir / "summary.json").exists()
    assert not (out_dir / "manifest.jsonl").exists()


# ------------------------------------------------------------- pass-throughs


def test_seed_model_path_and_no_offload_pass_through(monkeypatch, capsys,
                                                     tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path,
        extra_args=["--seed", "7", "--model-path", "/tmp/x", "--no-offload"])
    assert code == 0
    assert calls["load"] == [("ti2v-5b", False, "/tmp/x")]
    assert [seed for _, seed in calls["gen"]] == [7, 7]


# ------------------------------------------------------- cross-model probe


def test_16fps_file_regenerated_under_ti2v_5b(monkeypatch, capsys, tmp_path):
    # spec fps 24: a 16 fps MP4 is probe-invalid → deleted and regenerated.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, pre=("p01.mp4", "p02.mp4"),
        probe_map={"p01.mp4": dict(GOOD_INFO, fps=16.0),
                   "p02.mp4": dict(GOOD_INFO)})
    assert code == 0
    assert calls["mux"] == ["p01.mp4"]


def test_16fps_files_skipped_under_t2v_a14b(monkeypatch, capsys, tmp_path):
    # spec fps 16: the same files are probe-valid → full resume, no load.
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, model="t2v-a14b",
        pre=("p01.mp4", "p02.mp4"),
        probe_map={"p01.mp4": dict(GOOD_INFO, fps=16.0),
                   "p02.mp4": dict(GOOD_INFO, fps=16.0)})
    assert code == 0
    assert calls["load"] == [] and calls["mux"] == []
    assert out.splitlines()[0] == "[skip] p01 already OK"


# ------------------------------------------------------------- output forms


def test_summary_json_exact_bytes_no_trailing_newline(monkeypatch, capsys,
                                                      tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path)
    assert code == 0
    raw = (out_dir / "summary.json").read_bytes()
    assert raw == (b'{\n  "model": "ti2v-5b",\n  "total": 2,\n'
                   b'  "ok": 2,\n  "failed": []\n}')


def test_stdout_gen_ok_summary_lines_exact(monkeypatch, capsys, tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path)
    assert code == 0
    assert out == (
        "[gen ] p01 (nature): a calm lake at dawn...\n"
        "[ ok ] p01 -> p01.mp4 (0.0s, 5.00s)\n"
        "[gen ] p02 (urban): busy street timelapse...\n"
        "[ ok ] p02 -> p02.mp4 (0.0s, 5.00s)\n"
        '{"model": "ti2v-5b", "total": 2, "ok": 2, "failed": []}\n')


def test_manifest_record_five_keys_with_embedded_probe(monkeypatch, capsys,
                                                       tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path)
    assert code == 0
    rows = _jsonl(out_dir / "manifest.jsonl")
    assert [list(m.keys()) for m in rows] == [
        ["id", "model", "seed", "seconds_wall", "probe"]] * 2
    assert rows[0]["probe"] == GOOD_INFO
    assert rows[0]["model"] == "ti2v-5b" and rows[0]["seed"] == 42


def test_gen_line_truncates_prompt_at_sixty_chars(monkeypatch, capsys,
                                                  tmp_path):
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path,
        rows=[{"id": "p01", "category": "c", "prompt": "b" * 70}])
    assert code == 0
    assert out.splitlines()[0] == "[gen ] p01 (c): " + "b" * 60 + "..."


# ------------------------------------------------------------- final gate


def test_final_gate_probe_exception_marks_failed(monkeypatch, capsys,
                                                 tmp_path):
    # p02: corrupt at scan (raises) → regenerated; probes fine for the
    # manifest rec; raises again AT THE GATE → failed. Distinct from the
    # base suite's regen-still-invalid arm (probe returns a bad dict).
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, pre=("p02.mp4",),
        probe_map={"p02.mp4": RuntimeError("ffprobe: moov atom not found")},
        gate_raise=("p02.mp4",))
    assert code == 1
    assert calls["mux"] == ["p01.mp4", "p02.mp4"]  # p01 fresh + p02 regen
    assert [m["id"] for m in _jsonl(out_dir / "manifest.jsonl")] == [
        "p01", "p02"]
    assert out.splitlines()[-1] == (
        '{"model": "ti2v-5b", "total": 2, "ok": 1, "failed": ["p02"]}')


# --------------------------------------------------------- resume / paths


def test_resume_retains_existing_manifest_byte_exact_and_appends(
        monkeypatch, capsys, tmp_path):
    old = ('{"id": "p01", "model": "ti2v-5b", "seed": 42, '
           '"seconds_wall": 3.1, "probe": {}}\n')
    code, calls, out_dir, out, err_s, err = _run_main(
        monkeypatch, capsys, tmp_path, pre=("p01.mp4",), manifest_pre=old)
    assert code == 0
    text = (out_dir / "manifest.jsonl").read_text(encoding="utf-8")
    assert text.splitlines()[0] + "\n" == old  # untouched, byte-exact
    assert [json.loads(l)["id"] for l in text.splitlines()] == ["p01", "p02"]


def test_nested_out_parents_are_created(monkeypatch, capsys, tmp_path):
    calls = {"load": [], "gen": [], "mux": [], "probe": []}
    t2v = types.ModuleType("theama.inference.t2v")
    t2v.load_pipeline = lambda *a, **k: (object(), None)
    t2v.generate_frames = lambda *a, **k: ["frame"]
    t2v.save_frames = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)
    monkeypatch.setattr(ge, "probe_mp4", lambda p: dict(GOOD_INFO))

    def fake_mux(frames_dir, target, fps):
        Path(target).write_bytes(b"\x00fake")

    monkeypatch.setattr(ge, "mux_mp4", fake_mux)
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps(ROWS[0]) + "\n", encoding="utf-8")
    nested = tmp_path / "a" / "b" / "out"
    monkeypatch.setattr(sys, "argv", ["gen_eval_set.py",
                                      "--eval-set", str(eval_path),
                                      "--out", str(nested)])
    assert ge.main() == 0
    assert (nested / "summary.json").exists()
    assert (nested / "p01.mp4").exists()


def test_default_eval_set_loads_repo_50_row_seed(monkeypatch, capsys,
                                                 tmp_path):
    # Without --eval-set the script resolves eval/t2v_v1.jsonl relative to
    # the repo root: 50 rows, first id T2V-001.
    calls = {"load": [], "gen": [], "mux": [], "probe": []}
    t2v = types.ModuleType("theama.inference.t2v")
    t2v.load_pipeline = lambda *a, **k: (object(), None)

    def generate_frames(pipe, spec, prompt, seed):
        calls["gen"].append(prompt)
        return ["frame"]

    t2v.generate_frames = generate_frames
    t2v.save_frames = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "theama.inference.t2v", t2v)
    monkeypatch.setattr(ge, "probe_mp4", lambda p: dict(GOOD_INFO))

    def fake_mux(frames_dir, target, fps):
        Path(target).write_bytes(b"\x00fake")

    monkeypatch.setattr(ge, "mux_mp4", fake_mux)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv",
                        ["gen_eval_set.py", "--out", str(out_dir)])
    assert ge.main() == 0
    assert len(calls["gen"]) == 50
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["total"] == 50 and summary["ok"] == 50
    manifest = _jsonl(out_dir / "manifest.jsonl")
    assert manifest[0]["id"] == "T2V-001"
