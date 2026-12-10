# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/encode_av_latents.py (P1b AV-latent pre-encode CLI).

tests/test_p1b_encode_av_latents.py pins the happy-path CLI contract (lazy
torch/diffusers import, --smoke/--limit truncation, exit-0-with-hint on
failures, encode_fn wiring). This file pins the *edges* that were still
unpinned, all measured against the real script first (先實測後落稿):

- --limit 0 truncates to zero usable samples -> exit 1 with the
  zero-usable stderr line, and the planner is never invoked;
- --smoke slices BEFORE --limit ([:2] then [:limit]) — --smoke --limit 1
  keeps exactly the first sample;
- negative --limit is an observed Python-slice quirk: --limit -1 silently
  drops the LAST sample (samples[:-1]) — pinned as observed, not reported
  as a bug;
- --limit larger than the sample count keeps everything;
- --reset-failures with no ledger on disk prints no "cleared" line;
- --max-retries 0 is passed through unvalidated at the CLI layer (the
  module-layer guard _check_max_retries rejects it — that rejection is
  pinned in tests/test_m2_av_latent_cache.py); pinned here as observed;
- argparse: missing --manifest / --out exit 2 naming the flag, non-int
  --max-retries exit 2;
- manifest `weight` is carried into the planned sample dict only when the
  attribute exists (getattr(..., None) guard);
- stdout summary line shape "summary: {json} -> <path>";
- no "skipped (retry budget exhausted)" suffix when nothing is skipped;
- no stderr failure hint when failed == 0;
- custom --seconds/--fps/--height/--width/--sample-rate reach the decode
  calls verbatim.

No GPU, torch, diffusers, or network — heavy deps are injected fakes,
mirroring tests/test_p1b_encode_av_latents.py. No overlap with the
in-tree boundary branches (score_check / scores_stats / manifest_stats /
joint-stats / check-av-manifest / down-weight / annotation-review /
annotation-cli / manifest-filter / profiler / smoke-decode-cli are all
different domains).
"""

import importlib.util
import io
import json
import sys
import types
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "encode_av_latents", ROOT / "scripts" / "encode_av_latents.py"
)
eav = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eav)

SAMPLES = [
    {"video": "/data/v0.mp4", "audio": "/data/a0.wav",
     "caption": "a calm lake at dawn", "source": "test"},
    {"video": "/data/v1.mp4", "audio": "/data/a1.wav",
     "caption": "busy street timelapse", "source": "test"},
    {"video": "/data/v2.mp4", "audio": "/data/a2.wav",
     "caption": "night market", "source": "test"},
]


# ---------------------------------------------------------------- fakes


class _NoGrad:
    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Any:
    """Permissive tensor stand-in: every op returns self."""

    device = "cpu"

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self

    def __truediv__(self, other):
        return self

    def __rtruediv__(self, other):
        return self

    def __sub__(self, other):
        return self

    def __rsub__(self, other):
        return self

    def __mul__(self, other):
        return self


def _install_fakes(monkeypatch, samples, todo, reusable=(), skipped=(),
                   ledger_cleared=False, run_summary=None, weight_map=None):
    """Slim fake stack mirroring the base test harness.

    `weight_map` {sample_index: value} adds a `weight` attribute to those
    manifest samples (the base harness never sets it, so the getattr
    fallback path is the only one it exercises).
    """
    rec = {}

    dataset = types.ModuleType("theama.data.dataset")

    def load_manifest(path):
        rec["manifest_arg"] = path
        rows = []
        for i, s in enumerate(samples):
            ns = types.SimpleNamespace(
                video_path=s["video"], audio_path=s["audio"],
                caption=s["caption"], source=s["source"],
            )
            if weight_map and i in weight_map:
                ns.weight = weight_map[i]
            rows.append(ns)
        report = types.SimpleNamespace(samples=rows)
        report.summary = lambda: f"{len(samples)} usable"
        return report

    dataset.load_manifest = load_manifest

    avc = types.ModuleType("theama.data.av_latent_cache")

    def plan_av_encoding(samples_, out, model, resume=True, max_retries=None):
        rec["plan_args"] = {
            "samples": list(samples_),
            "resume": resume,
            "max_retries": max_retries,
        }
        return types.SimpleNamespace(
            samples=list(samples_),
            reusable=list(reusable),
            todo=list(todo),
            skipped=list(skipped),
            cache_invalidated=False,
            out_dir=Path(out),
            model=model,
            manifest_path=Path(out) / "av_latents.manifest.jsonl",
            summary_path=Path(out) / "av_latents.summary.json",
        )

    def reset_failure_ledger(out):
        rec["reset_out"] = Path(out)
        return ledger_cleared

    def run_av_encoding(plan, encode_fn, strict=False, progress=None,
                        max_retries=None):
        rec["run_args"] = {"encode_fn": encode_fn, "strict": strict,
                           "max_retries": max_retries}
        if run_summary is not None:
            return run_summary
        return {"encoded": len(plan.todo), "reused": len(plan.reusable),
                "failed": 0}

    avc.plan_av_encoding = plan_av_encoding
    avc.reset_failure_ledger = reset_failure_ledger
    avc.run_av_encoding = run_av_encoding

    monkeypatch.setitem(sys.modules, "theama.data.dataset", dataset)
    monkeypatch.setitem(sys.modules, "theama.data.av_latent_cache", avc)
    return rec


def _install_encoder_fakes(monkeypatch, rec):
    """Full encode-path stack for tests that let plan.todo stay non-empty."""
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16-sentinel"
    torch.float32 = "f32-sentinel"
    torch.no_grad = _NoGrad()
    torch.from_numpy = lambda arr: _Any()
    torch.tensor = lambda data: _Any()

    av_latent_smoke = types.ModuleType("theama.data.av_latent_smoke")
    av_latent_smoke.pad_to_hop = lambda wave, hop: wave

    decode = types.ModuleType("theama.data.decode")

    def decode_video(path, fps=None, seconds=None, height=None, width=None):
        rec.setdefault("decode_video_calls", []).append(
            {"path": path, "fps": fps, "seconds": seconds,
             "height": height, "width": width})
        return object()

    def decode_audio(path, sample_rate=None, seconds=None):
        rec.setdefault("decode_audio_calls", []).append(
            {"path": path, "sample_rate": sample_rate, "seconds": seconds})
        return object()

    decode.decode_video = decode_video
    decode.decode_audio = decode_audio

    latent_cache = types.ModuleType("theama.data.latent_cache")
    latent_cache.save_latent_atomic = lambda t, dest: None

    config = types.ModuleType("theama.inference.config")
    config.MODELS = {"ti2v-5b": types.SimpleNamespace(
        repo_id="Wan-AI/Fake-TI2V-5B")}

    diffusers = types.ModuleType("diffusers")

    class WanPipeline:
        @staticmethod
        def from_pretrained(repo, torch_dtype=None):
            return types.SimpleNamespace(vae=_Any())

    diffusers.WanPipeline = WanPipeline

    audio_codec = types.ModuleType("theama.model.audio_codec")
    audio_codec.get_codec_spec = lambda name: types.SimpleNamespace(
        hop_length=512)
    audio_codec.encode_stereo = lambda codec, wave: _Any()

    dac_codec = types.ModuleType("theama.model.dac_codec")
    dac_codec.DACAudioCodec = types.SimpleNamespace(
        from_pretrained=lambda device=None: object())

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "theama.data.av_latent_smoke",
                        av_latent_smoke)
    monkeypatch.setitem(sys.modules, "theama.data.decode", decode)
    monkeypatch.setitem(sys.modules, "theama.data.latent_cache", latent_cache)
    monkeypatch.setitem(sys.modules, "theama.inference.config", config)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "theama.model.audio_codec", audio_codec)
    monkeypatch.setitem(sys.modules, "theama.model.dac_codec", dac_codec)


def _run(monkeypatch, tmp_path, samples, todo, extra=(), **kw):
    rec = _install_fakes(monkeypatch, samples, todo=todo, **kw)
    argv = sys.argv
    sys.argv = ["encode_av_latents.py",
                "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "latents"), *extra]
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = eav.main()
    finally:
        sys.argv = argv
    return code, rec, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------- tests


def test_limit_zero_exits_1_before_planning(monkeypatch, tmp_path):
    code, rec, out, err = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                               extra=("--limit", "0"))
    assert code == 1
    assert err == "manifest yielded zero usable samples\n"
    assert "plan_args" not in rec  # planner never invoked
    assert "cache" not in out  # no cache/plan chatter on stdout


def test_smoke_slices_before_limit(monkeypatch, tmp_path):
    code, rec, _, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           extra=("--smoke", "--limit", "1"))
    assert code == 0
    planned = rec["plan_args"]["samples"]
    assert [s["caption"] for s in planned] == ["a calm lake at dawn"]


def test_negative_limit_drops_last_sample_observed(monkeypatch, tmp_path):
    # Python slice quirk: samples[:-1] — pinned as observed, not a bug report.
    code, rec, _, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           extra=("--limit", "-1"))
    assert code == 0
    planned = rec["plan_args"]["samples"]
    assert [s["caption"] for s in planned] == [
        "a calm lake at dawn", "busy street timelapse"]


def test_limit_larger_than_sample_count_keeps_all(monkeypatch, tmp_path):
    code, rec, _, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           extra=("--limit", "99"))
    assert code == 0
    assert len(rec["plan_args"]["samples"]) == 3


def test_reset_failures_without_ledger_prints_nothing(monkeypatch, tmp_path):
    code, rec, out, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                             extra=("--reset-failures",),
                             ledger_cleared=False)
    assert code == 0
    assert rec["reset_out"] == tmp_path / "latents"  # reset still attempted
    assert "cleared failure ledger" not in out


def test_max_retries_zero_passes_through_unvalidated(monkeypatch, tmp_path):
    # CLI forwards 0 verbatim; the module-layer _check_max_retries guard
    # (pinned in tests/test_m2_av_latent_cache.py) is the real gatekeeper.
    code, rec, _, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           extra=("--max-retries", "0"))
    assert code == 0
    assert rec["plan_args"]["max_retries"] == 0
    assert rec["run_args"]["max_retries"] == 0


def test_missing_manifest_argparse_exit_2(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, SAMPLES, todo=[])
    argv = sys.argv
    sys.argv = ["encode_av_latents.py", "--out", str(tmp_path / "latents")]
    err = io.StringIO()
    try:
        with redirect_stderr(err), pytest.raises(SystemExit) as exc:
            eav.main()
    finally:
        sys.argv = argv
    assert exc.value.code == 2
    assert "--manifest" in err.getvalue()


def test_missing_out_argparse_exit_2(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, SAMPLES, todo=[])
    argv = sys.argv
    sys.argv = ["encode_av_latents.py",
                "--manifest", str(tmp_path / "av.jsonl")]
    err = io.StringIO()
    try:
        with redirect_stderr(err), pytest.raises(SystemExit) as exc:
            eav.main()
    finally:
        sys.argv = argv
    assert exc.value.code == 2
    assert "--out" in err.getvalue()


def test_non_int_max_retries_argparse_exit_2(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, SAMPLES, todo=[])
    argv = sys.argv
    sys.argv = ["encode_av_latents.py",
                "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "latents"),
                "--max-retries", "abc"]
    err = io.StringIO()
    try:
        with redirect_stderr(err), pytest.raises(SystemExit) as exc:
            eav.main()
    finally:
        sys.argv = argv
    assert exc.value.code == 2
    assert "--max-retries" in err.getvalue()


def test_weight_carried_only_when_present(monkeypatch, tmp_path):
    code, rec, _, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           weight_map={0: 0.5, 2: 0.25})
    assert code == 0
    planned = rec["plan_args"]["samples"]
    assert planned[0]["weight"] == 0.5
    assert "weight" not in planned[1]  # getattr(None) guard: key absent
    assert planned[2]["weight"] == 0.25


def test_stdout_summary_line_shape(monkeypatch, tmp_path):
    code, _, out, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[])
    assert code == 0
    summary_lines = [ln for ln in out.splitlines()
                     if ln.startswith("summary: {")]
    assert len(summary_lines) == 1
    line = summary_lines[0]
    payload, _, dest = line.partition("} -> ")
    summary = json.loads(payload[len("summary: "):] + "}")
    assert summary == {"encoded": 0, "reused": 0, "failed": 0}
    assert dest == str(tmp_path / "latents" / "av_latents.summary.json")


def test_no_skipped_suffix_when_nothing_skipped(monkeypatch, tmp_path):
    code, _, out, _ = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           skipped=())
    assert code == 0
    assert "3 samples: 0 cached, 0 to encode\n" in out
    assert "skipped (retry budget exhausted)" not in out


def test_no_failure_hint_when_zero_failed(monkeypatch, tmp_path):
    code, _, _, err = _run(monkeypatch, tmp_path, SAMPLES, todo=[],
                           run_summary={"encoded": 3, "reused": 0,
                                        "failed": 0})
    assert code == 0
    assert "sample(s) failed" not in err
    assert err == ""


def test_custom_numeric_flags_forward_to_decoders(monkeypatch, tmp_path):
    rec = _install_fakes(monkeypatch, SAMPLES, todo=[0])
    _install_encoder_fakes(monkeypatch, rec)
    # fake runner must actually call encode_fn for the todo index
    avc = sys.modules["theama.data.av_latent_cache"]
    real_run = avc.run_av_encoding

    def run_with_encode(plan, encode_fn, strict=False, progress=None,
                        max_retries=None):
        for index in plan.todo:
            encode_fn(plan.samples[index],
                      plan.out_dir / f"sample{index:04d}_video.pt",
                      plan.out_dir / f"sample{index:04d}_audio.pt")
        return real_run(plan, encode_fn, strict=strict, progress=progress,
                        max_retries=max_retries)

    monkeypatch.setattr(avc, "run_av_encoding", run_with_encode)
    argv = sys.argv
    sys.argv = ["encode_av_latents.py",
                "--manifest", str(tmp_path / "av.jsonl"),
                "--out", str(tmp_path / "latents"),
                "--seconds", "3", "--fps", "12",
                "--height", "128", "--width", "256",
                "--sample-rate", "22050"]
    try:
        code = eav.main()
    finally:
        sys.argv = argv
    assert code == 0
    assert rec["decode_video_calls"] == [
        {"path": "/data/v0.mp4", "fps": 12, "seconds": 3,
         "height": 128, "width": 256}]
    assert rec["decode_audio_calls"] == [
        {"path": "/data/a0.wav", "sample_rate": 22050, "seconds": 3}]
