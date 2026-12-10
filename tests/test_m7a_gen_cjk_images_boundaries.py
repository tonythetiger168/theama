# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for scripts/gen_cjk_images.py (M7a CJK T2I generation).

Base suite tests/test_m7a_gen_cjk_images.py covers the happy-path contract:
png_ok accept/reject, pipe_signature guidance introspection, fresh run
(manifest + summary + card defaults), full resume (lazy pipeline), corrupt
PNG regen, keep-mining on generation failure, guidance passed only when
accepted, per-prompt generator seed+id, --limit truncation, --steps /
--guidance overrides, and per-model card defaults. This file pins the
boundary behaviors the base suite does not:

- --limit edge semantics: 0 is falsy and silently ignored (quirk), -1
  slices rows[:-1] and silently drops the last row (same-flag quirk family
  as encode_av_latents / score_eval_set), >len takes all rows.
- --steps 0 / --guidance 0.0 are respected via explicit ``is not None``
  checks (contrast with the --limit falsy quirk).
- Resolution-bucket snapping: tie (1536) prefers the lower bucket,
  1500 -> 1024, 1600 -> 2048, non-bucket / unknown models pass through;
  the ming CLI prints the snap note before the experimental note.
- Offload arms: --no-offload calls pipe.to("cuda") exactly once and never
  enable_model_cpu_offload; the default calls offload and never .to().
- Loader guardrails fire before the script creates --out: empty eval set
  (ValueError), missing eval file (FileNotFoundError), duplicate prompt id
  (ValueError with line number) — zero pipeline load, zero generation.
- A pre-existing manifest.jsonl is retained byte-exact; new rows append.
- The final-gate ``failed`` list and stderr ``[fail]`` lines follow eval
  row order, not failure-discovery order; the stdout summary line is the
  json.dumps default-separator form.
- summary.json is indent=2 with key order model/repo_id/total/ok/failed
  and NO trailing newline; manifest rows carry exactly nine keys in
  insertion order id/model/repo_id/seed/steps/guidance/width/height/
  seconds_wall with width/height passed through for non-bucket models.
- png_ok(a directory) is False.
- The except arm ``if target.exists(): target.unlink()``: a failed save
  that leaves a partial file behind gets it deleted.
- from_pretrained failure propagates: --out IS created (mkdir precedes
  pipeline load) but summary/manifest are never written and stdout is
  empty.
- --seed -5 passes through to the per-prompt generator (observational).
- argparse exit 2 pins: missing --out (full stderr bytes), invalid
  --model choice, invalid int (--steps/--limit/--seed), invalid float
  (--guidance). COLUMNS=80 pins usage wrapping deterministically.

Every expectation was probed against the real module + real CLI first
(先實測後落稿). No GPU, torch, diffusers, network, or real weights — heavy
deps are fake modules mirroring tests/test_m7a_gen_cjk_images.py. Zero
overlap with the base suite or any in-flight boundary branch by
construction.
"""

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "gen_cjk_images", ROOT / "scripts" / "gen_cjk_images.py"
)
gci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gci)

ROWS = [
    {"id": "cjk01", "category": "signage", "prompt": "夜市招牌，寫著「牛肉麵」",
     "expected_text": "牛肉麵"},
    {"id": "cjk02", "category": "poster", "prompt": "電影海報，標題「山之巔」",
     "expected_text": "山之巔"},
    {"id": "cjk03", "category": "menu", "prompt": "菜單一角，列著「珍珠奶茶」",
     "expected_text": "珍珠奶茶"},
]


def _write_eval(path: Path, rows=ROWS) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _valid_png(path: Path) -> None:
    Image.new("RGB", (8, 8), (7, 7, 7)).save(path)


def _jsonl_rows(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fake_diffusers(calls, fail_prompts=(), accept_guidance=True,
                    load_exc=None, partial_save_prompts=()):
    """diffusers stub mirroring the base harness, extended to record the
    .to()/enable_model_cpu_offload arms and to support a failed save that
    leaves a partial file behind."""
    mod = types.ModuleType("diffusers")

    def make_image(prompt):
        class FakeImage:
            def save(self, path):
                if prompt in partial_save_prompts:
                    Path(path).write_text("PARTIAL", encoding="utf-8")
                    raise RuntimeError("save boom")
                Image.new("RGB", (8, 8), (2, 4, 6)).save(path)
        return FakeImage()

    def record(prompt, kwargs):
        calls["gen"].append((prompt, kwargs))
        if prompt in fail_prompts:
            raise RuntimeError("diffusion boom")
        return types.SimpleNamespace(images=[make_image(prompt)])

    if accept_guidance:
        class FakePipe:
            def __call__(self, prompt, height, width, num_inference_steps,
                         generator, guidance_scale):
                return record(prompt, {
                    "height": height, "width": width,
                    "num_inference_steps": num_inference_steps,
                    "generator": generator, "guidance_scale": guidance_scale,
                })
    else:
        class FakePipe:
            def __call__(self, prompt, height, width, num_inference_steps,
                         generator):
                return record(prompt, {
                    "height": height, "width": width,
                    "num_inference_steps": num_inference_steps,
                    "generator": generator,
                })

    def _to(self, device):
        calls.setdefault("to", []).append(device)
        return self

    def _offload(self):
        calls.setdefault("offload", []).append(True)

    FakePipe.to = _to
    FakePipe.enable_model_cpu_offload = _offload

    class AutoPipelineForText2Image:
        @staticmethod
        def from_pretrained(repo_id, torch_dtype=None):
            if load_exc is not None:
                raise load_exc
            calls["load"] += 1
            calls["repo_id"] = repo_id
            return FakePipe()

    mod.AutoPipelineForText2Image = AutoPipelineForText2Image
    return mod


def _run_main(monkeypatch, tmp_path, rows=ROWS, extra_args=(),
              model="qwen-image-2512", fail_prompts=(), accept_guidance=True,
              pre_valid=(), pre_manifest=None, load_exc=None,
              partial_save_prompts=(), write_eval=True):
    """Run gci.main() with fake diffusers/torch and a sentinel _generator.

    Unlike the base harness, --out is NOT pre-created: loader guardrails
    are asserted against the script's own mkdir timing, and the fixture
    only pre-creates --out when pre-seeded PNGs / a manifest need it.
    """
    calls = {"load": 0, "gen": []}
    monkeypatch.setitem(
        sys.modules, "diffusers",
        _fake_diffusers(calls, fail_prompts, accept_guidance, load_exc,
                        partial_save_prompts),
    )
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(gci, "_generator", lambda seed, pid: ("gen", seed, pid))

    eval_path = tmp_path / "eval.jsonl"
    if write_eval:
        _write_eval(eval_path, rows)
    out_dir = tmp_path / "out"
    if pre_valid or pre_manifest is not None:
        out_dir.mkdir()
    for pid in pre_valid:
        _valid_png(out_dir / f"{pid}.png")
    if pre_manifest is not None:
        (out_dir / "manifest.jsonl").write_text(pre_manifest,
                                                encoding="utf-8")
    argv = [
        "gen_cjk_images.py", "--model", model,
        "--eval-set", str(eval_path), "--out", str(out_dir),
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return calls, out_dir


# ---------------------------------------------------------------- --limit


def test_limit_zero_is_falsy_and_silently_ignored_quirk(
        monkeypatch, tmp_path, capsys):
    # `if args.limit:` treats 0 as falsy — the slice never happens and the
    # whole eval set is generated. Observational pin (quirk, not a bug):
    # contrast with --steps 0, which IS respected (is not None check).
    calls, out_dir = _run_main(monkeypatch, tmp_path,
                               extra_args=["--limit", "0"])
    code = gci.main()
    assert code == 0
    assert [p for p, _ in calls["gen"]] == [r["prompt"] for r in ROWS]
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["total"] == 3
    assert summary["ok"] == 3
    assert summary["failed"] == []


def test_limit_minus_one_silently_drops_last_row_quirk(
        monkeypatch, tmp_path):
    # rows[:-1] — same-flag slice quirk family as encode_av_latents and
    # score_eval_set. Observational pin.
    calls, out_dir = _run_main(monkeypatch, tmp_path,
                               extra_args=["--limit", "-1"])
    code = gci.main()
    assert code == 0
    assert [p for p, _ in calls["gen"]] == [r["prompt"] for r in ROWS[:2]]
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["total"] == 2
    assert [m["id"] for m in _jsonl_rows(out_dir / "manifest.jsonl")] == [
        "cjk01", "cjk02"]


def test_limit_beyond_row_count_takes_all_rows(monkeypatch, tmp_path):
    calls, out_dir = _run_main(monkeypatch, tmp_path,
                               extra_args=["--limit", "99"])
    code = gci.main()
    assert code == 0
    assert [p for p, _ in calls["gen"]] == [r["prompt"] for r in ROWS]
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["total"] == 3


# -------------------------------------------------- explicit-zero overrides


def test_steps_zero_explicit_is_respected(monkeypatch, tmp_path):
    # `args.steps if args.steps is not None` — 0 passes through, unlike the
    # --limit falsy quirk.
    calls, out_dir = _run_main(monkeypatch, tmp_path,
                               extra_args=["--steps", "0"])
    code = gci.main()
    assert code == 0
    assert all(kw["num_inference_steps"] == 0 for _, kw in calls["gen"])
    for m in _jsonl_rows(out_dir / "manifest.jsonl"):
        assert m["steps"] == 0


def test_guidance_zero_explicit_overrides_card_default(
        monkeypatch, tmp_path):
    # qwen-image-2512 default CFG is 3.5; an explicit 0.0 must win because
    # the override is an `is not None` check.
    calls, out_dir = _run_main(monkeypatch, tmp_path,
                               extra_args=["--guidance", "0.0"])
    code = gci.main()
    assert code == 0
    assert all(kw["guidance_scale"] == 0.0 for _, kw in calls["gen"])
    for m in _jsonl_rows(out_dir / "manifest.jsonl"):
        assert m["guidance"] == 0.0


def test_negative_seed_passes_through_to_generator_observational(
        monkeypatch, tmp_path):
    # argparse accepts a negative int; the script forwards it verbatim.
    # Observational pin.
    calls, _ = _run_main(monkeypatch, tmp_path, extra_args=["--seed", "-5"])
    code = gci.main()
    assert code == 0
    assert [kw["generator"] for _, kw in calls["gen"]] == [
        ("gen", -5, "cjk01"), ("gen", -5, "cjk02"), ("gen", -5, "cjk03"),
    ]


# ------------------------------------------------------- resolution buckets


def test_snap_resolution_tie_prefers_lower_bucket():
    # min(buckets, key=lambda b: (abs(b - width), b)): at 1536 both buckets
    # are 512 away, so the (diff, b) tuple picks the smaller b = 1024.
    assert gci.snap_resolution("ming-image-design", 1536, 1536) == (1024, 1024)
    assert gci.snap_resolution("ming-image-design", 1500, 1500) == (1024, 1024)
    assert gci.snap_resolution("ming-image-design", 1600, 1600) == (2048, 2048)


def test_snap_resolution_passthrough_without_buckets():
    # Models with no bucket entry (and unknown model names) pass through.
    assert gci.snap_resolution("qwen-image-2512", 768, 512) == (768, 512)
    assert gci.snap_resolution("nope", 5, 5) == (5, 5)


def test_ming_cli_snaps_to_square_and_prints_both_notes_in_order(
        monkeypatch, tmp_path, capsys):
    calls, out_dir = _run_main(
        monkeypatch, tmp_path, model="ming-image-design",
        extra_args=["--width", "768", "--height", "2048"],
    )
    code = gci.main()
    assert code == 0
    # Height is discarded by the square snap: both dims become 1024.
    for _, kw in calls["gen"]:
        assert (kw["width"], kw["height"]) == (1024, 1024)
        # Card defaults: 12 steps, CFG 1.0.
        assert kw["num_inference_steps"] == 12
        assert kw["guidance_scale"] == 1.0
    for m in _jsonl_rows(out_dir / "manifest.jsonl"):
        assert (m["width"], m["height"]) == (1024, 1024)
        assert m["steps"] == 12
        assert m["guidance"] == 1.0
    lines = capsys.readouterr().out.splitlines()
    note1 = "[note] ming-image-design renders fixed buckets; " \
            "768x2048 snapped to 1024x1024"
    note2 = "[note] ming-image-design is an experimental third path — " \
            "diagnostic only, not part of the M7a acceptance gate"
    assert lines[0] == note1
    assert lines[1] == note2


# ------------------------------------------------------------------ offload


def test_no_offload_calls_to_cuda_once_and_never_offload(
        monkeypatch, tmp_path):
    calls, _ = _run_main(monkeypatch, tmp_path, extra_args=["--no-offload"])
    code = gci.main()
    assert code == 0
    assert calls["to"] == ["cuda"]
    assert "offload" not in calls


def test_default_offload_calls_enable_model_cpu_offload_and_never_to(
        monkeypatch, tmp_path):
    calls, _ = _run_main(monkeypatch, tmp_path)
    code = gci.main()
    assert code == 0
    assert calls["offload"] == [True]
    assert "to" not in calls


# ----------------------------------------------------- loader guardrails


def test_empty_eval_set_raises_valueerror_before_out_dir(
        monkeypatch, tmp_path, capsys):
    calls, out_dir = _run_main(monkeypatch, tmp_path, rows=[])
    with pytest.raises(
            ValueError,
            match=f"T2I eval set is empty: {tmp_path}/eval.jsonl"):
        gci.main()
    assert not out_dir.exists()          # mkdir happens after the loader
    assert calls["load"] == 0
    assert calls["gen"] == []
    assert capsys.readouterr().out == ""


def test_missing_eval_set_raises_filenotfounderror_before_out_dir(
        monkeypatch, tmp_path):
    calls, out_dir = _run_main(monkeypatch, tmp_path, write_eval=False)
    with pytest.raises(
            FileNotFoundError,
            match=f"T2I eval set not found: {tmp_path}/eval.jsonl"):
        gci.main()
    assert not out_dir.exists()
    assert calls["load"] == 0
    assert calls["gen"] == []


def test_duplicate_prompt_id_rejected_with_line_number(
        monkeypatch, tmp_path):
    dup = [dict(ROWS[0]), dict(ROWS[0], prompt="另一個 prompt"), ROWS[1]]
    calls, out_dir = _run_main(monkeypatch, tmp_path, rows=dup)
    with pytest.raises(
            ValueError, match="line 2: duplicate prompt id: cjk01"):
        gci.main()
    assert not out_dir.exists()
    assert calls["gen"] == []


# ------------------------------------------------------- manifest / summary


def test_preexisting_manifest_rows_retained_byte_exact_and_appended(
        monkeypatch, tmp_path, capsys):
    old_row = json.dumps(
        {"id": "cjk01", "model": "qwen-image-2512", "repo_id": "R",
         "seed": 42, "steps": 30, "guidance": 3.5, "width": 1024,
         "height": 1024, "seconds_wall": 9.9},
        ensure_ascii=False)
    calls, out_dir = _run_main(
        monkeypatch, tmp_path, pre_valid=("cjk01", "cjk03"),
        pre_manifest=old_row + "\n",
    )
    code = gci.main()
    assert code == 0
    lines = (out_dir / "manifest.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert lines[0] == old_row          # retained byte-exact, not rewritten
    assert [json.loads(l)["id"] for l in lines] == ["cjk01", "cjk02"]
    # Only the regenerated row is appended; skipped rows are not re-logged.
    assert capsys.readouterr().out.splitlines()[0] == \
        "[skip] cjk01 already OK"


def test_failed_list_and_stderr_follow_eval_row_order(
        monkeypatch, tmp_path, capsys):
    # Fail prompts are handed over in reverse discovery order; the gate and
    # stderr still follow eval row order.
    calls, out_dir = _run_main(
        monkeypatch, tmp_path,
        fail_prompts=(ROWS[2]["prompt"], ROWS[0]["prompt"]),
    )
    code = gci.main()
    assert code == 1
    summary = json.loads((out_dir / "summary.json").read_text(
        encoding="utf-8"))
    assert summary["failed"] == ["cjk01", "cjk03"]
    assert summary["ok"] == 1
    captured = capsys.readouterr()
    assert captured.err == \
        "[fail] cjk01: diffusion boom\n[fail] cjk03: diffusion boom\n"
    assert captured.out.splitlines()[-1] == (
        '{"model": "qwen-image-2512", "repo_id": "Qwen/Qwen-Image-2512", '
        '"total": 3, "ok": 1, "failed": ["cjk01", "cjk03"]}'
    )


def test_summary_json_exact_bytes_key_order_and_no_trailing_newline(
        monkeypatch, tmp_path):
    calls, out_dir = _run_main(monkeypatch, tmp_path)
    code = gci.main()
    assert code == 0
    raw = (out_dir / "summary.json").read_bytes()
    assert raw == (
        b'{\n'
        b'  "model": "qwen-image-2512",\n'
        b'  "repo_id": "Qwen/Qwen-Image-2512",\n'
        b'  "total": 3,\n'
        b'  "ok": 3,\n'
        b'  "failed": []\n'
        b'}'
    )
    assert list(json.loads(raw).keys()) == [
        "model", "repo_id", "total", "ok", "failed"]


def test_manifest_row_nine_keys_in_insertion_order_and_wh_passthrough(
        monkeypatch, tmp_path):
    calls, out_dir = _run_main(
        monkeypatch, tmp_path, extra_args=["--width", "768", "--height", "512"])
    code = gci.main()
    assert code == 0
    for _, kw in calls["gen"]:
        assert (kw["width"], kw["height"]) == (768, 512)
    rows = _jsonl_rows(out_dir / "manifest.jsonl")
    assert len(rows) == 3
    for m in rows:
        assert list(m.keys()) == [
            "id", "model", "repo_id", "seed", "steps", "guidance",
            "width", "height", "seconds_wall",
        ]
        assert (m["width"], m["height"]) == (768, 512)


# ---------------------------------------------------------------- png_ok


def test_png_ok_directory_path_is_false(tmp_path):
    # exists() is True and st_size is nonzero for a directory; PIL must
    # fail the decode, so the except arm returns False.
    assert gci.png_ok(tmp_path) is False


# ------------------------------------------------- failure cleanup & load


def test_failed_save_partial_file_is_unlinked(monkeypatch, tmp_path, capsys):
    # Pins the except arm `if target.exists(): target.unlink()`: the failed
    # save leaves PARTIAL bytes behind and the script must remove them.
    calls, out_dir = _run_main(
        monkeypatch, tmp_path,
        partial_save_prompts=(ROWS[1]["prompt"],),
    )
    code = gci.main()
    assert code == 1
    assert not (out_dir / "cjk02.png").exists()
    assert [m["id"] for m in _jsonl_rows(out_dir / "manifest.jsonl")] == [
        "cjk01", "cjk03"]
    assert capsys.readouterr().err == "[fail] cjk02: save boom\n"


def test_pipeline_load_failure_propagates_after_out_dir_created(
        monkeypatch, tmp_path, capsys):
    calls, out_dir = _run_main(
        monkeypatch, tmp_path, load_exc=OSError("repo not found"))
    with pytest.raises(OSError, match="repo not found"):
        gci.main()
    # mkdir precedes the pipeline load: the directory exists, but neither
    # summary nor manifest was written and stdout stayed silent.
    assert out_dir.exists()
    assert not (out_dir / "summary.json").exists()
    assert not (out_dir / "manifest.jsonl").exists()
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- argparse


def _cli(args):
    env = dict(os.environ, COLUMNS="80")  # pin argparse usage wrapping
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_cjk_images.py"), *args],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )


def test_argparse_missing_out_exit2_full_stderr_bytes():
    r = _cli(["--eval-set", "/tmp/nope.jsonl"])
    assert r.returncode == 2
    assert r.stdout == ""
    assert r.stderr == (
        "usage: gen_cjk_images.py [-h]\n"
        "                         [--model {ming-image-design,qwen-image-2512,"
        "z-image-turbo}]\n"
        "                         [--eval-set EVAL_SET] --out OUT [--limit LIMIT]\n"
        "                         [--seed SEED] [--width WIDTH] [--height HEIGHT]\n"
        "                         [--steps STEPS] [--guidance GUIDANCE] "
        "[--no-offload]\n"
        "gen_cjk_images.py: error: the following arguments are required: "
        "--out\n"
    )


def test_argparse_invalid_model_choice_exit2():
    r = _cli(["--model", "nope", "--out", "/tmp/x"])
    assert r.returncode == 2
    assert r.stderr.splitlines()[-1] == (
        "gen_cjk_images.py: error: argument --model: invalid choice: 'nope' "
        "(choose from ming-image-design, qwen-image-2512, z-image-turbo)"
    )


def test_argparse_invalid_int_and_float_values_exit2():
    for flag in ("--steps", "--limit", "--seed"):
        r = _cli(["--out", "/tmp/x", flag, "abc"])
        assert r.returncode == 2
        assert r.stderr.splitlines()[-1] == (
            f"gen_cjk_images.py: error: argument {flag}: "
            "invalid int value: 'abc'"
        )
    r = _cli(["--out", "/tmp/x", "--guidance", "abc"])
    assert r.returncode == 2
    assert r.stderr.splitlines()[-1] == (
        "gen_cjk_images.py: error: argument --guidance: "
        "invalid float value: 'abc'"
    )
