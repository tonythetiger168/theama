# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for the official DAC adapter (fake upstream model, CPU-only)."""

import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.model import dac_codec  # noqa: E402
from theama.model.audio_codec import DAC_44K, AudioCodecSpec  # noqa: E402
from theama.model.dac_codec import DACAudioCodec  # noqa: E402


def _tiny_spec():
    return AudioCodecSpec(
        name="tiny-dac",
        repo_id="example/tiny-dac",
        license="MIT",
        sample_rate=8,
        hop_length=2,
        latent_dim=4,
        n_codebooks=1,
        codebook_size=8,
        stereo_layout="mid_side",
    )


class _ProbeModel(torch.nn.Module):
    """Minimal upstream-DAC stand-in; every adapter-visible call is recorded."""

    def __init__(self, spec, encoded=None, decoded=None):
        super().__init__()
        self.spec = spec
        self.encoded = encoded
        self.decoded = decoded
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []
        self.preprocess_waveform = None
        self.decode_latents = None

    def requires_grad_(self, requires_grad=True):
        self.calls.append(("requires_grad_", requires_grad))
        return super().requires_grad_(requires_grad)

    def eval(self):
        self.calls.append(("eval",))
        return super().eval()

    def to(self, *args, **kwargs):
        self.calls.append(("to", args, kwargs))
        return super().to(*args, **kwargs)

    def preprocess(self, waveform, sample_rate):
        self.calls.append(("preprocess", sample_rate))
        self.preprocess_waveform = waveform
        return waveform

    def encode(self, waveform):
        self.calls.append(("encode", tuple(waveform.shape)))
        if self.encoded is not None:
            return self.encoded
        batch, _, samples = waveform.shape
        frames = samples // self.spec.hop_length
        return (
            torch.ones(batch, self.spec.latent_dim, frames),
            "codes",
            "commitment",
            None,
        )

    def decode(self, continuous):
        self.calls.append(
            ("decode", tuple(continuous.shape), continuous.is_contiguous(),
             continuous.requires_grad)
        )
        self.decode_latents = continuous
        if self.decoded is not None:
            return self.decoded
        return continuous


def test_public_surface_is_minimal():
    assert dac_codec.__all__ == ["DACAudioCodec"]
    assert DACAudioCodec.__module__ == "theama.model.dac_codec"
    assert DACAudioCodec.__name__ == "DACAudioCodec"


def test_init_signature_defaults_to_official_dac_44k_spec():
    sig = inspect.signature(DACAudioCodec.__init__)
    assert list(sig.parameters) == ["self", "model", "spec"]
    assert sig.parameters["spec"].default is DAC_44K
    assert sig.parameters["spec"].annotation == "AudioCodecSpec"
    assert sig.return_annotation is inspect.Signature.empty


def test_public_method_signatures_are_pinned():
    init = inspect.signature(DACAudioCodec.from_pretrained)
    assert list(init.parameters) == ["model_path", "device"]
    assert init.parameters["model_path"].default is None
    assert init.parameters["device"].default is None
    assert init.return_annotation == "'DACAudioCodec'"
    assert str(inspect.signature(DACAudioCodec.encode)) == "(self, waveform: 'torch.Tensor') -> 'torch.Tensor'"
    assert str(inspect.signature(DACAudioCodec.decode)) == "(self, latents: 'torch.Tensor') -> 'torch.Tensor'"
    assert str(inspect.signature(DACAudioCodec._validate_waveform)) == "(self, waveform: 'torch.Tensor') -> 'None'"


def test_init_stores_identities_and_freezes_before_eval():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    assert codec.model is model
    assert codec.spec is spec
    assert model.calls == [("requires_grad_", False), ("eval",)]
    assert model.weight.requires_grad is False
    assert model.training is False


def test_init_uses_default_spec_by_identity():
    model = _ProbeModel(DAC_44K)
    codec = DACAudioCodec(model)
    assert codec.spec is DAC_44K


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((6,), "expected mono waveform (B, 1, T), got (6,)"),
        ((1, 6), "expected mono waveform (B, 1, T), got (1, 6)"),
        ((1, 2, 6), "expected mono waveform (B, 1, T), got (1, 2, 6)"),
        ((1, 1, 2, 1), "expected mono waveform (B, 1, T), got (1, 1, 2, 1)"),
    ],
)
def test_validate_waveform_rejects_non_mono_shapes_exactly(shape, message):
    codec = DACAudioCodec(_ProbeModel(_tiny_spec()), _tiny_spec())
    with pytest.raises(ValueError) as excinfo:
        codec._validate_waveform(torch.zeros(*shape))
    assert str(excinfo.value) == message
    assert excinfo.value.args == (message,)


def test_validate_waveform_rejects_non_hop_multiple_exactly():
    spec = _tiny_spec()
    codec = DACAudioCodec(_ProbeModel(spec), spec)
    message = (
        "waveform length 5 is not a multiple of hop 2; "
        "pad to AudioCodecSpec.frames_for_seconds first"
    )
    with pytest.raises(ValueError) as excinfo:
        codec._validate_waveform(torch.zeros(1, 1, 5))
    assert str(excinfo.value) == message
    assert excinfo.value.args == (message,)


def test_validate_waveform_accepts_zero_length():
    spec = _tiny_spec()
    codec = DACAudioCodec(_ProbeModel(spec), spec)
    assert codec._validate_waveform(torch.zeros(1, 1, 0)) is None


def test_encode_validates_before_preprocess():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    with pytest.raises(ValueError, match="expected mono waveform"):
        codec.encode(torch.zeros(1, 2, 6))
    assert model.calls == [("requires_grad_", False), ("eval",)]


def test_encode_passes_spec_sample_rate_and_waveform_identity():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    waveform = torch.arange(6.0).reshape(1, 1, 6)
    codec.encode(waveform)
    assert ("preprocess", 8) in model.calls
    assert model.preprocess_waveform is waveform


def test_encode_uses_first_tuple_element_and_ignores_auxiliary_outputs():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    out = codec.encode(torch.zeros(2, 1, 6))
    assert out.shape == (2, 3, 4)
    assert torch.equal(out, torch.ones(2, 3, 4))


def test_encode_transposes_upstream_layout_back_to_theama_layout():
    spec = _tiny_spec()
    base = torch.arange(24.0).reshape(1, 6, 4)
    upstream_layout = base.transpose(1, 2)
    assert not upstream_layout.is_contiguous()
    model = _ProbeModel(spec, encoded=(upstream_layout, "unused"))
    codec = DACAudioCodec(model, spec)
    out = codec.encode(torch.zeros(1, 1, 12))
    assert torch.equal(out, base)
    assert out.shape == (1, 6, 4)
    assert out.is_contiguous()


def test_encode_output_does_not_require_grad():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    waveform = torch.arange(6.0, requires_grad=True).reshape(1, 1, 6)
    assert codec.encode(waveform).requires_grad is False


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(1, 4),
        torch.ones(1, 3, 6),
        torch.ones(1, 4, 3, 1),
    ],
)
def test_encode_rejects_unexpected_upstream_latent_shape_exactly(bad):
    spec = _tiny_spec()
    codec = DACAudioCodec(_ProbeModel(spec, encoded=(bad,)), spec)
    with pytest.raises(RuntimeError) as excinfo:
        codec.encode(torch.zeros(1, 1, 6))
    expected = f"unexpected DAC latent shape {tuple(bad.shape)}; expected (B,4,T_lat)"
    assert str(excinfo.value) == expected
    assert excinfo.value.args == (expected,)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((4,), "expected latents (B, T_lat, 4), got (4,)"),
        ((3, 4), "expected latents (B, T_lat, 4), got (3, 4)"),
        ((1, 3, 5), "expected latents (B, T_lat, 4), got (1, 3, 5)"),
        ((1, 3, 4, 1), "expected latents (B, T_lat, 4), got (1, 3, 4, 1)"),
    ],
)
def test_decode_rejects_bad_latent_shapes_exactly(shape, message):
    codec = DACAudioCodec(_ProbeModel(_tiny_spec()), _tiny_spec())
    with pytest.raises(ValueError) as excinfo:
        codec.decode(torch.zeros(*shape))
    assert str(excinfo.value) == message
    assert excinfo.value.args == (message,)


def test_decode_validates_before_model_call():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    with pytest.raises(ValueError, match="expected latents"):
        codec.decode(torch.zeros(1, 3, 5))
    assert model.calls == [("requires_grad_", False), ("eval",)]


def test_decode_transposes_to_upstream_layout_and_makes_contiguous():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    base = torch.arange(24.0).reshape(1, 4, 6)
    theama_layout = base.transpose(1, 2)
    assert not theama_layout.is_contiguous()
    codec.decode(theama_layout)
    assert model.decode_latents.shape == (1, 4, 6)
    assert model.decode_latents.is_contiguous()
    assert torch.equal(model.decode_latents, base)


def test_decode_returns_model_result_by_identity():
    spec = _tiny_spec()
    decoded = {"not": "a tensor"}
    model = _ProbeModel(spec, decoded=decoded)
    codec = DACAudioCodec(model, spec)
    assert codec.decode(torch.zeros(1, 3, 4)) is decoded


def test_decode_model_receives_non_grad_latents():
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    codec = DACAudioCodec(model, spec)
    latents = torch.zeros(1, 3, 4, requires_grad=True)
    codec.decode(latents)
    assert model.calls[-1] == ("decode", (1, 4, 3), True, False)


def _install_fake_dac(monkeypatch, model):
    calls = {"download": [], "load": []}

    class FakeDACClass:
        @staticmethod
        def load(path):
            calls["load"].append(path)
            return model

    fake_utils = types.SimpleNamespace(
        download=lambda model_type: calls["download"].append(model_type) or "/downloaded/dac.pth"
    )
    monkeypatch.setitem(sys.modules, "dac", types.SimpleNamespace(DAC=FakeDACClass, utils=fake_utils))
    return calls


def test_from_pretrained_explicit_path_skips_download_and_moves_before_freeze(monkeypatch):
    spec = _tiny_spec()
    model = _ProbeModel(spec)
    calls = _install_fake_dac(monkeypatch, model)
    codec = DACAudioCodec.from_pretrained(Path("/explicit path/dac.pth"), device="meta")
    assert isinstance(codec, DACAudioCodec)
    assert calls == {"download": [], "load": ["/explicit path/dac.pth"]}
    assert model.calls[:3] == [
        ("to", ("meta",), {}),
        ("requires_grad_", False),
        ("eval",),
    ]
    assert model.weight.device.type == "meta"


def test_from_pretrained_default_downloads_44k_and_keeps_default_spec(monkeypatch):
    model = _ProbeModel(DAC_44K)
    calls = _install_fake_dac(monkeypatch, model)
    codec = DACAudioCodec.from_pretrained()
    assert calls == {"download": ["44khz"], "load": ["/downloaded/dac.pth"]}
    assert codec.spec is DAC_44K
    assert model.calls == [("requires_grad_", False), ("eval",)]


def test_from_pretrained_device_none_skips_to(monkeypatch):
    model = _ProbeModel(_tiny_spec())
    _install_fake_dac(monkeypatch, model)
    DACAudioCodec.from_pretrained("/explicit.pth", device=None)
    assert all(call[0] != "to" for call in model.calls)


def test_from_pretrained_missing_dac_package_raises_import_error(monkeypatch):
    real_import = __import__

    def no_dac(name, *args, **kwargs):
        if name == "dac":
            raise ModuleNotFoundError("No module named 'dac'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "dac", raising=False)
    monkeypatch.setattr("builtins.__import__", no_dac)
    with pytest.raises(ModuleNotFoundError) as excinfo:
        DACAudioCodec.from_pretrained("/explicit.pth")
    assert str(excinfo.value) == "No module named 'dac'"
    assert excinfo.value.args == ("No module named 'dac'",)
