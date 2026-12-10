# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/encode_texts.py (P1b text-cache pre-encode CLI).

tests/test_m2_encode_texts.py pins the happy-path CLI contract with fakes
(fresh run, fully cached resume economics, --smoke/--limit basics, encoder
override, retries/reset/strict forwarding, failed-exit-0 hint, tokenizer
kwargs). This file pins the *boundaries* the base suite leaves open —
every value below was first observed against the real script (real
argparse + real dataset module + real tmp manifests for the pre-plan
cases; fake plan/run harness for the plan-stage cases, mirroring the base
suite) and only then written down ("probe first, pin second"):

- argparse: missing --manifest / --out exit 2; --field / --limit /
  --max-retries reject bad values with argparse's exact messages;
- pre-plan failures: missing manifest -> FileNotFoundError, --out naming
  an existing file -> FileExistsError at the mkdir, both unhandled;
- --limit 0 -> zero-usable exit 1 (theama_p1a gen_candidates treats
  --limit 0 as falsy "encode all"; this script slices with `is not None`
  so 0 truncates to zero — the divergence is pinned as observed on both
  sides, do not harmonise);
- --limit -1 slice quirk (drops the last sample), --limit over-length
  keeps all, --smoke/--limit stacking order is code order not argv order;
- --field audio plans ``audio_text`` verbatim (the audio_caption->caption
  fallback lives in dataset.AVSample, not here) and AttributeErrors when
  a sample has no such attribute;
- --model with an unknown key KeyErrors out of main();
- --encoder "" is falsy and silently falls back to the --model repo;
- --max-retries 0 is forwarded as 0 (not treated as "no cap");
- the failure ledger is only touched under --reset-failures, and the
  "cleared" line only prints when a ledger was actually removed;
- exact stdout shapes: counts line with/without the skipped suffix,
  "wrote manifest ->" / "summary: {...} ->" lines, plural failed hint,
  and exit 0 even with --strict when the runner reports failures
  (script-level contract: --strict is only forwarded to the runner).

No GPU, torch, transformers, network, or real weights required — all
heavy deps are injected fakes except in the three real-integration
pre-plan cases, which never reach the encoder import.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "encode_texts", ROOT / "scripts" / "encode_texts.py"
)
et = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(et)

MODEL_REPO = "Wan-AI/Fake-TI2V-5B"
CAPS = [("cap one", "aud one"), ("cap two", "aud two"), ("cap three", "aud three")]
TD = [{"caption": c} for c, _ in CAPS]


# ---------------------------------------------------------------- fakes


def _install_fakes(monkeypatch, caps=CAPS, todo=(), reusable=(), skipped=(),
                   run_summary=None, ledger_cleared=False, with_audio=True):
    """Inject fake dataset/text_cache/config/transformers/torch/latent_cache.

    Mirrors tests/test_m2_encode_texts.py but samples also carry
    ``audio_text`` (unless with_audio=False) so --field audio paths can be
    exercised. Returns the recorder dict.
    """
    rec = {}
    dataset = types.ModuleType("theama.data.dataset")

    def load_manifest(path):
        rec["manifest_arg"] = path
        if with_audio:
            samples = [types.SimpleNamespace(caption=c, audio_text=a)
                       for c, a in caps]
        else:
            samples = [types.SimpleNamespace(caption=c) for c, a in caps]
        report = types.SimpleNamespace(samples=samples)
        report.summary = lambda: f"{len(samples)} usable"
        return report

    dataset.load_manifest = load_manifest

    text_cache = types.ModuleType("theama.data.text_cache")

    def plan_text_encoding(samples, out, encoder_id, resume=True,
                           max_retries=None):
        rec["plan_args"] = {
            "samples": list(samples),
            "out": Path(out),
            "encoder_id": encoder_id,
            "resume": resume,
            "max_retries": max_retries,
        }
        plan = types.SimpleNamespace(
            reusable=list(reusable), todo=list(todo), skipped=list(skipped),
            cache_invalidated=False,
            manifest_path=Path(out) / "text_latents.manifest.jsonl",
            summary_path=Path(out) / "text_latents.summary.json",
        )
        return plan

    def reset_failure_ledger(out):
        rec["reset_called"] = Path(out)
        return ledger_cleared

    def run_text_encoding(plan, encode_fn, strict=False, progress=None,
                          max_retries=None):
        rec["run_args"] = {"encode_fn": encode_fn, "strict": strict,
                           "max_retries": max_retries}
        if run_summary is not None:
            return run_summary
        return {"encoded": len(plan.todo), "reused": len(plan.reusable),
                "failed": 0}

    text_cache.plan_text_encoding = plan_text_encoding
    text_cache.reset_failure_ledger = reset_failure_ledger
    text_cache.run_text_encoding = run_text_encoding

    config = types.ModuleType("theama.inference.config")
    config.MODELS = {"ti2v-5b": types.SimpleNamespace(repo_id=MODEL_REPO)}

    transformers = types.ModuleType("transformers")

    class _FakeTokenizer:
        @staticmethod
        def from_pretrained(repo, subfolder=None):
            return object()  # tokenize never called: encode_fn unused

    class _FakeEncoderInst:
        def to(self, _device):
            return self

        def eval(self):
            return self

    class _FakeEncoder:
        @staticmethod
        def from_pretrained(repo, subfolder=None, torch_dtype=None):
            return _FakeEncoderInst()

    transformers.AutoTokenizer = _FakeTokenizer
    transformers.UMT5EncoderModel = _FakeEncoder
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16-sentinel"
    latent_cache = types.ModuleType("theama.data.latent_cache")
    latent_cache.save_latent_atomic = lambda emb, dest: None

    monkeypatch.setitem(sys.modules, "theama.data.dataset", dataset)
    monkeypatch.setitem(sys.modules, "theama.data.text_cache", text_cache)
    monkeypatch.setitem(sys.modules, "theama.inference.config", config)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "theama.data.latent_cache", latent_cache)
    return rec


def _run(monkeypatch, tmp_path, extra=(), **kw):
    rec = _install_fakes(monkeypatch, **kw)
    argv = sys.argv
    sys.argv = ["encode_texts.py", "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "texts"), *extra]
    try:
        code = et.main()
    finally:
        sys.argv = argv
    return code, rec


def _write_manifest(path, rows=3):
    """Real tmp manifest for the real-integration pre-plan cases."""
    lines = []
    for i in range(rows):
        lines.append(
            '{"video": "v%d.mp4", "audio": "a%d.wav", '
            '"caption": "cap %d", "source": "pexels:%d"}\n' % (i, i, i, i)
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _run_real(tmp_path, *extra):
    """Run main() against the real dataset/text_cache/config modules."""
    argv = sys.argv
    sys.argv = ["encode_texts.py", *extra]
    try:
        return et.main()
    finally:
        sys.argv = argv


# ------------------------------------------------------- argparse edges


def test_argparse_missing_manifest_exit_2(capsys):
    with pytest.raises(SystemExit) as ei:
        _run_real(Path("/nonexistent"), "--out", "/nonexistent")
    assert ei.value.code == 2
    assert "required: --manifest" in capsys.readouterr().err


def test_argparse_missing_out_exit_2(capsys):
    with pytest.raises(SystemExit) as ei:
        _run_real(Path("/nonexistent"), "--manifest", "/nonexistent/av.jsonl")
    assert ei.value.code == 2
    assert "required: --out" in capsys.readouterr().err


def test_argparse_field_invalid_choice_exit_2(tmp_path, capsys):
    manifest = _write_manifest(tmp_path / "av.jsonl")
    with pytest.raises(SystemExit) as ei:
        _run_real(tmp_path, "--manifest", str(manifest),
                  "--out", str(tmp_path / "texts"), "--field", "bogus")
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice: 'bogus'" in err
    assert "(choose from caption, audio)" in err


def test_argparse_limit_invalid_int_exit_2(tmp_path, capsys):
    manifest = _write_manifest(tmp_path / "av.jsonl")
    with pytest.raises(SystemExit) as ei:
        _run_real(tmp_path, "--manifest", str(manifest),
                  "--out", str(tmp_path / "texts"), "--limit", "abc")
    assert ei.value.code == 2
    assert "invalid int value: 'abc'" in capsys.readouterr().err


def test_argparse_max_retries_invalid_int_exit_2(tmp_path, capsys):
    manifest = _write_manifest(tmp_path / "av.jsonl")
    with pytest.raises(SystemExit) as ei:
        _run_real(tmp_path, "--manifest", str(manifest),
                  "--out", str(tmp_path / "texts"), "--max-retries", "abc")
    assert ei.value.code == 2
    assert "invalid int value: 'abc'" in capsys.readouterr().err


# --------------------------------------- real-integration pre-plan cases


def test_missing_manifest_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        _run_real(tmp_path, "--manifest", str(tmp_path / "nope.jsonl"),
                  "--out", str(tmp_path / "texts"))


def test_out_existing_file_raises_file_exists(tmp_path):
    manifest = _write_manifest(tmp_path / "av.jsonl")
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _run_real(tmp_path, "--manifest", str(manifest), "--out", str(blocker))


def test_limit_zero_exit_1_zero_usable(tmp_path, capsys):
    """--limit 0 slices to zero (is-not-None semantics) — unlike
    gen_candidates.py where --limit 0 is falsy and keeps everything."""
    manifest = _write_manifest(tmp_path / "av.jsonl")
    code = _run_real(tmp_path, "--manifest", str(manifest),
                     "--out", str(tmp_path / "texts"), "--limit", "0")
    assert code == 1
    assert "manifest yielded zero usable samples" in capsys.readouterr().err


# -------------------------------------------------------- plan-stage pins


def test_model_bogus_keyerrors_out_of_main(monkeypatch, tmp_path, capsys):
    _install_fakes(monkeypatch)
    argv = sys.argv
    sys.argv = ["encode_texts.py", "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "texts"), "--model", "bogus"]
    try:
        with pytest.raises(KeyError) as ei:
            et.main()
    finally:
        sys.argv = argv
    assert ei.value.args[0] == "bogus"
    assert capsys.readouterr().out.startswith("manifest: 3 usable")


def test_limit_minus_one_drops_last_sample(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--limit", "-1"),
                     todo=TD[:2], run_summary={"encoded": 2, "reused": 0,
                                               "failed": 0})
    assert code == 0
    assert [s["caption"] for s in rec["plan_args"]["samples"]] == \
        ["cap one", "cap two"]


def test_limit_over_length_keeps_all_samples(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--limit", "99"),
                     todo=TD, run_summary={"encoded": 3, "reused": 0,
                                           "failed": 0})
    assert code == 0
    assert len(rec["plan_args"]["samples"]) == 3


def test_smoke_then_limit_stacks_in_code_order(monkeypatch, tmp_path):
    """--smoke truncates to 2 first, --limit then applies to that."""
    code, rec = _run(monkeypatch, tmp_path, extra=("--smoke", "--limit", "1"),
                     todo=TD[:1], run_summary={"encoded": 1, "reused": 0,
                                               "failed": 0})
    assert code == 0
    assert [s["caption"] for s in rec["plan_args"]["samples"]] == ["cap one"]


def test_limit_then_smoke_same_code_order(monkeypatch, tmp_path):
    """Flag order on the command line is irrelevant: smoke still caps at 2."""
    code, rec = _run(monkeypatch, tmp_path, extra=("--limit", "5", "--smoke"),
                     todo=TD[:2], run_summary={"encoded": 2, "reused": 0,
                                               "failed": 0})
    assert code == 0
    assert len(rec["plan_args"]["samples"]) == 2


def test_smoke_with_single_caption_keeps_one(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, caps=CAPS[:1], extra=("--smoke",),
                     todo=TD[:1], run_summary={"encoded": 1, "reused": 0,
                                               "failed": 0})
    assert code == 0
    assert [s["caption"] for s in rec["plan_args"]["samples"]] == ["cap one"]


def test_field_audio_plans_audio_text(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--field", "audio"),
                     reusable=TD,
                     run_summary={"encoded": 0, "reused": 3, "failed": 0})
    assert code == 0
    assert [s["caption"] for s in rec["plan_args"]["samples"]] == \
        ["aud one", "aud two", "aud three"]


def test_field_audio_missing_attr_raises(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, with_audio=False)
    argv = sys.argv
    sys.argv = ["encode_texts.py", "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "texts"), "--field", "audio"]
    try:
        with pytest.raises(AttributeError):
            et.main()
    finally:
        sys.argv = argv


def test_encoder_empty_string_falls_back_to_model_repo(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--encoder", ""),
                     reusable=TD,
                     run_summary={"encoded": 0, "reused": 3, "failed": 0})
    assert code == 0
    assert rec["plan_args"]["encoder_id"] == MODEL_REPO


def test_max_retries_zero_forwarded_as_zero(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--max-retries", "0"),
                     reusable=TD,
                     run_summary={"encoded": 0, "reused": 3, "failed": 0})
    assert code == 0
    assert rec["plan_args"]["max_retries"] == 0
    assert rec["run_args"]["max_retries"] == 0


def test_reset_ledger_not_called_without_flag(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, reusable=TD,
                     run_summary={"encoded": 0, "reused": 3, "failed": 0})
    assert code == 0
    assert "reset_called" not in rec


def test_reset_ledger_cleared_false_prints_nothing(monkeypatch, tmp_path,
                                                   capsys):
    code, rec = _run(monkeypatch, tmp_path, extra=("--reset-failures",),
                     reusable=TD, ledger_cleared=False,
                     run_summary={"encoded": 0, "reused": 3, "failed": 0})
    assert code == 0
    assert rec["reset_called"] == tmp_path / "texts"
    assert "cleared failure ledger" not in capsys.readouterr().out


def test_counts_lines_exact_shapes(monkeypatch, tmp_path, capsys):
    code, _ = _run(monkeypatch, tmp_path, todo=TD[:1], reusable=TD[:2],
                   run_summary={"encoded": 1, "reused": 2, "failed": 0})
    assert code == 0
    assert "3 samples: 2 cached, 1 to encode" in \
        capsys.readouterr().out.splitlines()
    code, _ = _run(monkeypatch, tmp_path, reusable=TD[:2], skipped=TD[2:],
                   run_summary={"encoded": 0, "reused": 2, "failed": 0})
    assert code == 0
    assert ("3 samples: 2 cached, 0 to encode, "
            "1 skipped (retry budget exhausted)") in \
        capsys.readouterr().out.splitlines()


def test_wrote_and_summary_lines_exact(monkeypatch, tmp_path, capsys):
    summary = {"encoded": 0, "reused": 3, "failed": 0}
    code, _ = _run(monkeypatch, tmp_path, reusable=TD, run_summary=summary)
    assert code == 0
    out = tmp_path / "texts"
    lines = capsys.readouterr().out.splitlines()
    assert f"wrote manifest -> {out}/text_latents.manifest.jsonl" in lines
    assert (f'summary: {{"encoded": 0, "reused": 3, "failed": 0}}'
            f" -> {out}/text_latents.summary.json") in lines


def test_failed_plural_hint_exact_variants(monkeypatch, tmp_path, capsys):
    code, _ = _run(monkeypatch, tmp_path, reusable=TD[:1],
                   run_summary={"encoded": 0, "reused": 1, "failed": 2})
    assert code == 0
    assert "2 sample(s) failed to encode (rerun to retry)" in \
        capsys.readouterr().err.splitlines()
    code, _ = _run(monkeypatch, tmp_path, extra=("--max-retries", "2"),
                   reusable=TD[:1],
                   run_summary={"encoded": 0, "reused": 1, "failed": 2})
    assert code == 0
    assert ("2 sample(s) failed to encode (rerun to retry — captions that "
            "exhaust the budget are skipped until --reset-failures)") in \
        capsys.readouterr().err.splitlines()


def test_failed_with_strict_still_exits_zero(monkeypatch, tmp_path, capsys):
    """Script-level contract: --strict is only forwarded; the runner decides."""
    code, rec = _run(monkeypatch, tmp_path, extra=("--strict",),
                     reusable=TD[:1],
                     run_summary={"encoded": 0, "reused": 1, "failed": 1})
    assert code == 0
    assert rec["run_args"]["strict"] is True
    assert "1 sample(s) failed to encode (rerun to retry)" in \
        capsys.readouterr().err.splitlines()
