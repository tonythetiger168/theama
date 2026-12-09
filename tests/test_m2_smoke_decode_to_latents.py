# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scripts/smoke_decode_to_latents.py (M2 decode->encode smoke CLI).

The module layer (theama.data.av_latent_smoke: pad_to_hop /
run_decode_encode_smoke / report) is covered by
tests/test_m2_av_latent_smoke.py; this file pins the *CLI contract* of
the script itself — the thin wiring layer that decides whether a GPU
smoke run burns a Wan VAE + DAC load for nothing:

- zero usable samples exit 1 with a stderr message **before** the
  diffusers WanPipeline / DAC codec imports (a manifest that decodes to
  nothing must not pay the model-load cost);
- happy-path wiring: pipeline loaded from MODELS[--model].repo_id in
  bf16, VAE moved to cuda/f32, DAC from_pretrained(device="cuda"),
  get_codec_spec(--codec), runner invoked with limit / batch-size /
  skip_broken pass-through, summary JSON printed to stdout;
- --strict flips skip_broken to False (default: skip broken clips);
- video_encode_fn applies the same Wan per-channel latents_mean /
  latents_std normalization as encode_pairs.py / encode_av_latents.py
  (mean/std taken from vae.config, not hard-coded);
- audio_encode_fn pads to the codec hop then encode_stereo mid+side.

No GPU, torch, diffusers, or network required — all heavy deps are
injected fakes, mirroring tests/test_p1b_encode_av_latents.py.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "smoke_decode_to_latents", ROOT / "scripts" / "smoke_decode_to_latents.py"
)
sdl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sdl)

MODEL_REPO = "Wan-AI/Fake-TI2V-5B"
ALT_REPO = "Wan-AI/Fake-T2V-A14B"
Z_DIM = 16
HOP = 512


# ---------------------------------------------------------------- fakes


class _FakeTensor:
    """Permissive tensor stand-in that records the ops the script applies."""

    def __init__(self, rec, tag):
        self._rec = rec
        self.tag = tag
        self.device = "cpu"

    def _rec_op(self, name, *args):
        self._rec.setdefault("tensor_ops", []).append(
            (self.tag, name, tuple(getattr(a, "tag", a) for a in args))
        )
        return self

    def to(self, *args):
        return self._rec_op("to", *args)

    def view(self, *shape):
        return self._rec_op("view", *shape)

    def __sub__(self, other):
        return self._rec_op("sub", other)

    def __mul__(self, other):
        return self._rec_op("mul", other)

    def __rtruediv__(self, other):
        return self._rec_op("rtruediv", other)


class _NoGrad:
    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeVAE:
    class config:
        latents_mean = [0.15] * Z_DIM
        latents_std = [0.5] * Z_DIM
        z_dim = Z_DIM

    def __init__(self, rec):
        self._rec = rec

    def to(self, device, dtype):
        self._rec["vae_moves"].append((device, dtype))
        return self

    def encode(self, x):
        self._rec["vae_encode_input"] = x
        latent = _FakeTensor(self._rec, "video_latent")
        return types.SimpleNamespace(
            latent_dist=types.SimpleNamespace(sample=lambda: latent)
        )


class _FakeAVDataset:
    def __init__(self, rec, length):
        self._rec = rec
        self._length = length

    def __call__(self, manifest, seconds=None, fps=None, sample_rate=None,
                 height=None, width=None):
        self._rec["dataset_args"] = {
            "manifest": manifest, "seconds": seconds, "fps": fps,
            "sample_rate": sample_rate, "height": height, "width": width,
        }
        return self

    def __len__(self):
        return self._length


def _install_fakes(monkeypatch, n_samples=4, smoke_summary=None):
    """Inject fake dataset/smoke-runner/torch/diffusers/codec modules.

    Returns the recorder dict. The fake run_decode_encode_smoke exercises
    both encode fns once (so their wiring is pinned too); pass
    n_samples=0 for the zero-usable tripwire path.
    """
    rec = {"vae_moves": [], "tensor_ops": [], "tensor_ctor": []}

    dataset = types.ModuleType("theama.data.dataset")
    dataset.AVDataset = _FakeAVDataset(rec, n_samples)

    av_latent_smoke = types.ModuleType("theama.data.av_latent_smoke")

    def pad_to_hop(wave, hop_length):
        rec["pad_to_hop"] = {"hop_length": hop_length, "wave": wave}
        return wave

    def run_decode_encode_smoke(ds, video_encode_fn, audio_encode_fn, out,
                                limit=None, batch_size=1, skip_broken=True):
        rec["smoke_args"] = {
            "dataset": ds, "out": out, "limit": limit,
            "batch_size": batch_size, "skip_broken": skip_broken,
        }
        rec["video_out"] = video_encode_fn(_FakeTensor(rec, "video_in"))
        rec["audio_out"] = audio_encode_fn(_FakeTensor(rec, "audio_in"))
        return smoke_summary or {"encoded": n_samples, "failed": 0}

    av_latent_smoke.pad_to_hop = pad_to_hop
    av_latent_smoke.run_decode_encode_smoke = run_decode_encode_smoke

    config = types.ModuleType("theama.inference.config")
    config.MODELS = {
        "ti2v-5b": types.SimpleNamespace(repo_id=MODEL_REPO),
        "t2v-a14b": types.SimpleNamespace(repo_id=ALT_REPO),
    }

    audio_codec = types.ModuleType("theama.model.audio_codec")

    def get_codec_spec(name):
        rec["codec_name"] = name
        return types.SimpleNamespace(hop_length=HOP)

    def encode_stereo(codec, wave):
        rec["encode_stereo"] = {"codec": codec, "wave": wave}
        return _FakeTensor(rec, "audio_tokens")

    audio_codec.get_codec_spec = get_codec_spec
    audio_codec.encode_stereo = encode_stereo

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16-sentinel"
    torch.float32 = "f32-sentinel"
    torch.no_grad = _NoGrad()

    def tensor(data):
        rec["tensor_ctor"].append(list(data))
        return _FakeTensor(rec, "meanstd")

    torch.tensor = tensor

    diffusers = types.ModuleType("diffusers")

    class WanPipeline:
        @staticmethod
        def from_pretrained(repo, torch_dtype=None):
            rec["pipeline_load"] = {"repo": repo, "torch_dtype": torch_dtype}
            vae = _FakeVAE(rec)
            rec["vae"] = vae
            return types.SimpleNamespace(vae=vae)

    diffusers.WanPipeline = WanPipeline

    dac_codec = types.ModuleType("theama.model.dac_codec")

    class DACAudioCodec:
        @staticmethod
        def from_pretrained(device=None):
            rec["codec_load"] = {"device": device}
            codec = object()
            rec["codec"] = codec
            return codec

    dac_codec.DACAudioCodec = DACAudioCodec

    monkeypatch.setitem(sys.modules, "theama.data.dataset", dataset)
    monkeypatch.setitem(sys.modules, "theama.data.av_latent_smoke",
                        av_latent_smoke)
    monkeypatch.setitem(sys.modules, "theama.inference.config", config)
    monkeypatch.setitem(sys.modules, "theama.model.audio_codec", audio_codec)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "theama.model.dac_codec", dac_codec)
    return rec


def _argv(tmp_path, *extra):
    return [
        "--manifest", str(tmp_path / "av.jsonl"),
        "--out", str(tmp_path / "smoke_out"),
        *extra,
    ]


def _run(monkeypatch, tmp_path, extra=(), **kw):
    rec = _install_fakes(monkeypatch, **kw)
    argv = sys.argv
    sys.argv = ["smoke_decode_to_latents.py", *_argv(tmp_path, *extra)]
    try:
        code = sdl.main()
    finally:
        sys.argv = argv
    return code, rec


# ------------------------------------------------------------------ tests


def test_happy_path_wires_pipeline_codec_and_runner(monkeypatch, tmp_path,
                                                    capsys):
    code, rec = _run(monkeypatch, tmp_path)
    assert code == 0
    # dataset built from the CLI geometry/clock flags
    assert rec["dataset_args"] == {
        "manifest": str(tmp_path / "av.jsonl"),
        "seconds": 5, "fps": 24, "sample_rate": 44100,
        "height": 240, "width": 432,
    }
    # pipeline + codec loaded once, from the model repo, right dtypes
    assert rec["pipeline_load"] == {"repo": MODEL_REPO,
                                    "torch_dtype": "bf16-sentinel"}
    assert rec["vae_moves"] == [("cuda", "f32-sentinel")]
    assert rec["codec_load"] == {"device": "cuda"}
    assert rec["codec_name"] == "dac_44k"
    # runner invoked with defaults: no limit, batch 1, skip broken clips
    assert rec["smoke_args"]["out"] == str(tmp_path / "smoke_out")
    assert rec["smoke_args"]["limit"] is None
    assert rec["smoke_args"]["batch_size"] == 1
    assert rec["smoke_args"]["skip_broken"] is True
    out = capsys.readouterr().out
    assert "summary:" in out
    assert json.dumps({"encoded": 4, "failed": 0}) in out
    assert "av_latents.summary.json" in out


def test_zero_usable_exit_1_before_diffusers_and_dac(monkeypatch, tmp_path,
                                                     capsys):
    rec = _install_fakes(monkeypatch, n_samples=0)
    # tripwires: any `from diffusers import ...` / DAC import raises
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setitem(sys.modules, "theama.model.dac_codec", None)
    argv = sys.argv
    sys.argv = ["smoke_decode_to_latents.py", *_argv(tmp_path)]
    try:
        code = sdl.main()
    finally:
        sys.argv = argv
    assert code == 1
    assert "zero usable samples" in capsys.readouterr().err
    assert "pipeline_load" not in rec  # Wan VAE never paid for
    assert "codec_load" not in rec  # DAC never paid for
    assert "smoke_args" not in rec  # runner never reached


def test_strict_disables_skip_broken(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--strict",))
    assert code == 0
    assert rec["smoke_args"]["skip_broken"] is False


def test_limit_and_batch_size_pass_through(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path,
                     extra=("--limit", "2", "--batch-size", "2"))
    assert code == 0
    assert rec["smoke_args"]["limit"] == 2
    assert rec["smoke_args"]["batch_size"] == 2


def test_model_flag_selects_repo(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path, extra=("--model", "t2v-a14b"))
    assert code == 0
    assert rec["pipeline_load"]["repo"] == ALT_REPO


def test_video_latent_normalized_with_vae_config(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path)
    assert code == 0
    # encode input moved to cuda/f32 before the VAE
    assert ("video_in", "to", ("cuda", "f32-sentinel")) in rec["tensor_ops"]
    # mean/std taken from vae.config (not hard-coded), mean before std
    assert rec["tensor_ctor"] == [[0.15] * Z_DIM, [0.5] * Z_DIM]
    # (latent - mean) * (1/std): rtruediv on std, then sub, then mul
    assert ("meanstd", "rtruediv", (1.0,)) in rec["tensor_ops"]
    ops = rec["tensor_ops"]
    sub_i = ops.index(("video_latent", "sub", ("meanstd",)))
    mul_i = ops.index(("video_latent", "mul", ("meanstd",)))
    assert sub_i < mul_i


def test_audio_leg_pads_to_hop_and_encodes_stereo(monkeypatch, tmp_path):
    code, rec = _run(monkeypatch, tmp_path)
    assert code == 0
    assert rec["pad_to_hop"]["hop_length"] == HOP
    # padded wave moved to cuda/f32 before encode_stereo
    assert ("audio_in", "to", ("cuda", "f32-sentinel")) in rec["tensor_ops"]
    # encode_stereo receives the DAC codec instance the script loaded
    assert rec["encode_stereo"]["codec"] is rec["codec"]
    assert rec["encode_stereo"]["wave"].tag == "audio_in"


def test_missing_required_args_exit_2(monkeypatch, tmp_path):
    _install_fakes(monkeypatch)
    argv = sys.argv
    sys.argv = ["smoke_decode_to_latents.py"]  # no --manifest / --out
    try:
        with pytest.raises(SystemExit) as excinfo:
            sdl.main()
    finally:
        sys.argv = argv
    assert excinfo.value.code == 2
