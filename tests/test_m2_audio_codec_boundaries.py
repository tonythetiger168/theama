# SPDX-License-Identifier: Apache-2.0
"""Module-boundary pins for ``theama.model.audio_codec``.

The base suite (``test_m2_codec``) covers the happy-path contract of the DAC
44.1 kHz spec and the mid/side helpers; the dac_codec boundary branch pins
``theama.model.dac_codec.DACAudioCodec``. This file pins the *module
boundary* of ``audio_codec`` itself: exact ``__all__``, dataclass surface,
exact error messages, and the deterministic ``MockAudioCodec`` numerics.

All values below were probed against the real module before writing (pure
CPU, no GPU, no network, no codec weights — MockAudioCodec only).
"""

import dataclasses
import inspect
import typing

import pytest
import torch

from theama.model import audio_codec as m
from theama.model.audio_codec import (
    CODEC_REGISTRY,
    DAC_44K,
    AudioCodec,
    AudioCodecSpec,
    MockAudioCodec,
    decode_stereo,
    encode_stereo,
    get_codec_spec,
    mid_side_to_stereo,
    stereo_to_mid_side,
)

EXPECTED_ALL = [
    "AudioCodecSpec",
    "AudioCodec",
    "DAC_44K",
    "CODEC_REGISTRY",
    "get_codec_spec",
    "MockAudioCodec",
    "encode_stereo",
    "decode_stereo",
    "stereo_to_mid_side",
    "mid_side_to_stereo",
]

SPEC_FIELDS = [
    "name",
    "repo_id",
    "license",
    "sample_rate",
    "hop_length",
    "latent_dim",
    "n_codebooks",
    "codebook_size",
    "stereo_layout",
]

DAC_44K_REPR = (
    "AudioCodecSpec(name='dac_44k', repo_id='descript/dac_44khz', "
    "license='MIT', sample_rate=44100, hop_length=512, latent_dim=1024, "
    "n_codebooks=9, codebook_size=1024, stereo_layout='mid_side')"
)


# ---------------------------------------------------------------- module face


def test_all_golden_list():
    assert m.__all__ == EXPECTED_ALL
    assert type(m.__all__) is list


def test_module_name():
    assert m.__name__ == "theama.model.audio_codec"


def test_top_level_torch_is_eager_import():
    assert m.torch is torch


def test_reexport_identities():
    assert m.Protocol is typing.Protocol
    assert m.dataclass is dataclasses.dataclass
    assert isinstance(m.math, type(inspect))


@pytest.mark.parametrize("name", [n for n in EXPECTED_ALL if n != "CODEC_REGISTRY"])
def test_all_members_module(name):
    assert getattr(m, name).__module__ == "theama.model.audio_codec"


def test_registry_has_no_module_attr_quirk():
    # CODEC_REGISTRY is a plain dict instance, not a module-level class
    assert not hasattr(CODEC_REGISTRY, "__module__")


# ------------------------------------------------------------ AudioCodecSpec


def test_spec_is_frozen_dataclass():
    assert dataclasses.is_dataclass(AudioCodecSpec)
    assert AudioCodecSpec.__dataclass_params__.frozen is True


def test_spec_field_names_and_order():
    assert [f.name for f in dataclasses.fields(AudioCodecSpec)] == SPEC_FIELDS


@pytest.mark.parametrize(
    "field,expected",
    [
        ("name", "str"),
        ("repo_id", "str"),
        ("license", "str"),
        ("sample_rate", "int"),
        ("hop_length", "int"),
        ("latent_dim", "int"),
        ("n_codebooks", "int"),
        ("codebook_size", "int"),
        ("stereo_layout", "str"),
    ],
)
def test_spec_field_types_are_stringized(field, expected):
    # future annotations: f.type is the string, not the type object
    f = next(f for f in dataclasses.fields(AudioCodecSpec) if f.name == field)
    assert f.type == expected


def test_spec_all_fields_required_no_factory():
    for f in dataclasses.fields(AudioCodecSpec):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING


def test_spec_init_signature():
    assert str(inspect.signature(AudioCodecSpec.__init__)) == (
        "(self, name: 'str', repo_id: 'str', license: 'str', "
        "sample_rate: 'int', hop_length: 'int', latent_dim: 'int', "
        "n_codebooks: 'int', codebook_size: 'int', stereo_layout: 'str') -> None"
    )


def test_spec_public_surface():
    assert [n for n in vars(AudioCodecSpec) if not n.startswith("__")] == [
        "latent_frame_rate",
        "dit_token_dim",
        "frames_for_seconds",
        "seconds_for_frames",
    ]


def test_spec_derived_members_are_properties():
    assert isinstance(vars(AudioCodecSpec)["latent_frame_rate"], property)
    assert isinstance(vars(AudioCodecSpec)["dit_token_dim"], property)
    assert not isinstance(vars(AudioCodecSpec)["frames_for_seconds"], property)


def test_spec_positional_construction_order():
    s = AudioCodecSpec("a", "b", "c", 1, 2, 3, 4, 5, "d")
    assert (s.name, s.repo_id, s.license) == ("a", "b", "c")
    assert (s.sample_rate, s.hop_length, s.latent_dim) == (1, 2, 3)
    assert (s.n_codebooks, s.codebook_size, s.stereo_layout) == (4, 5, "d")


def test_spec_missing_args_typeerror_exact():
    with pytest.raises(TypeError) as exc:
        AudioCodecSpec("a")
    assert str(exc.value) == (
        "AudioCodecSpec.__init__() missing 8 required positional arguments: "
        "'repo_id', 'license', 'sample_rate', 'hop_length', 'latent_dim', "
        "'n_codebooks', 'codebook_size', and 'stereo_layout'"
    )


def test_spec_eq_and_hash_by_value():
    twin = AudioCodecSpec(
        "dac_44k", "descript/dac_44khz", "MIT", 44100, 512, 1024, 9, 1024,
        "mid_side",
    )
    assert twin == DAC_44K
    assert not (twin != DAC_44K)
    assert hash(twin) == hash(DAC_44K)


def test_spec_frozen_assignment_error_exact():
    with pytest.raises(dataclasses.FrozenInstanceError) as exc:
        DAC_44K.name = "x"
    assert str(exc.value) == "cannot assign to field 'name'"


def test_spec_custom_derived_values():
    s = AudioCodecSpec("x", "r", "MIT", 8000, 80, 4, 2, 8, "mid_side")
    assert s.latent_frame_rate == 100.0
    assert type(s.latent_frame_rate) is float
    assert s.dit_token_dim == 8
    assert type(s.dit_token_dim) is int


# ------------------------------------------------------- DAC_44K and registry


def test_dac_44k_golden_values():
    assert DAC_44K.name == "dac_44k"
    assert DAC_44K.repo_id == "descript/dac_44khz"
    assert DAC_44K.license == "MIT"
    assert DAC_44K.sample_rate == 44100
    assert DAC_44K.hop_length == 512
    assert DAC_44K.latent_dim == 1024
    assert DAC_44K.n_codebooks == 9
    assert DAC_44K.codebook_size == 1024
    assert DAC_44K.stereo_layout == "mid_side"


def test_dac_44k_repr_golden():
    assert repr(DAC_44K) == DAC_44K_REPR


def test_dac_44k_derived_exact():
    assert DAC_44K.latent_frame_rate == 86.1328125
    assert DAC_44K.dit_token_dim == 2048


def test_registry_single_entry_identity():
    assert type(CODEC_REGISTRY) is dict
    assert list(CODEC_REGISTRY.keys()) == ["dac_44k"]
    assert CODEC_REGISTRY["dac_44k"] is DAC_44K


def test_get_codec_spec_signature():
    assert str(inspect.signature(get_codec_spec)) == "(name: 'str') -> 'AudioCodecSpec'"
    assert get_codec_spec.__module__ == "theama.model.audio_codec"


def test_get_codec_spec_identity():
    assert get_codec_spec("dac_44k") is DAC_44K


def test_get_codec_spec_unknown_exact():
    with pytest.raises(ValueError) as exc:
        get_codec_spec("bogus")
    assert str(exc.value) == "unknown audio codec 'bogus'; registered: ['dac_44k']"
    assert exc.value.args == ("unknown audio codec 'bogus'; registered: ['dac_44k']",)
    # raised from None: context suppressed
    assert exc.value.__suppress_context__ is True


def test_get_codec_spec_case_sensitive():
    with pytest.raises(ValueError) as exc:
        get_codec_spec("DAC_44K")
    assert str(exc.value) == "unknown audio codec 'DAC_44K'; registered: ['dac_44k']"


def test_get_codec_spec_non_str_echoes_repr():
    with pytest.raises(ValueError) as exc:
        get_codec_spec(42)
    assert str(exc.value) == "unknown audio codec 42; registered: ['dac_44k']"


# --------------------------------------------------------- frames_for_seconds


def test_frames_for_seconds_signature():
    assert str(inspect.signature(AudioCodecSpec.frames_for_seconds)) == (
        "(self, seconds: 'float') -> 'int'"
    )


@pytest.mark.parametrize(
    "seconds,expected",
    [(5.0, 431), (0.0, 0), (1.0, 87), (0.5, 44), (10.0, 862), (0.1, 9)],
)
def test_frames_for_seconds_golden(seconds, expected):
    # 0.1 quirk: 0.1 * 44100 == 4410.0 exactly in binary float
    assert DAC_44K.frames_for_seconds(seconds) == expected


def test_frames_for_seconds_accepts_int_and_bool():
    assert DAC_44K.frames_for_seconds(5) == 431
    assert DAC_44K.frames_for_seconds(True) == 87


def test_frames_for_seconds_negative_ceil_quirk():
    # no rejection of negatives: ceil(-22050 / 512) == -43
    assert DAC_44K.frames_for_seconds(-0.5) == -43


def test_frames_for_seconds_non_integer_samples_exact():
    with pytest.raises(ValueError) as exc:
        DAC_44K.frames_for_seconds(1e-9)
    assert str(exc.value) == "1e-09s is not an integer number of samples"
    assert exc.value.args == ("1e-09s is not an integer number of samples",)


# --------------------------------------------------------- seconds_for_frames


def test_seconds_for_frames_signature():
    assert str(inspect.signature(AudioCodecSpec.seconds_for_frames)) == (
        "(self, frames: 'int') -> 'float'"
    )


@pytest.mark.parametrize(
    "frames,expected",
    [
        (0, 0.0),
        (1, 0.011609977324263039),
        (512, 5.944308390022676),
        (431, 5.00390022675737),
    ],
)
def test_seconds_for_frames_golden(frames, expected):
    assert DAC_44K.seconds_for_frames(frames) == expected


def test_seconds_for_frames_returns_float():
    assert type(DAC_44K.seconds_for_frames(2)) is float


def test_seconds_for_frames_float_frames_passthrough():
    assert DAC_44K.seconds_for_frames(2.5) == 0.029024943310657598


@pytest.mark.parametrize("frames", [-1, -0.5])
def test_seconds_for_frames_negative_exact(frames):
    with pytest.raises(ValueError) as exc:
        DAC_44K.seconds_for_frames(frames)
    assert str(exc.value) == "frames must be >= 0"
    assert exc.value.args == ("frames must be >= 0",)


# ----------------------------------------------------------- stereo_to_mid_side


def test_stereo_to_mid_side_signature():
    assert str(inspect.signature(stereo_to_mid_side)) == (
        "(waveform: 'torch.Tensor') -> 'tuple[torch.Tensor, torch.Tensor]'"
    )


def test_stereo_to_mid_side_golden_values():
    st = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 2.0, 4.0]]])
    mid, side = stereo_to_mid_side(st)
    assert mid.shape == (1, 1, 3)
    assert side.shape == (1, 1, 3)
    assert torch.equal(mid, torch.tensor([[[0.5, 2.0, 3.5]]]))
    assert torch.equal(side, torch.tensor([[[0.5, 0.0, -0.5]]]))


@pytest.mark.parametrize(
    "shape",
    [(2, 1, 3), (1, 3, 8), (2, 6), (1, 2, 3, 1)],
)
def test_stereo_to_mid_side_bad_shape_exact(shape):
    with pytest.raises(ValueError) as exc:
        stereo_to_mid_side(torch.zeros(*shape))
    assert str(exc.value) == (
        f"expected stereo waveform (B, 2, T), got {tuple(shape)}"
    )


def test_stereo_to_mid_side_int_promotion_quirk():
    # integer input promotes to default float dtype via * 0.5
    st = torch.tensor([[[2, 4], [1, 3]]], dtype=torch.int64)
    mid, side = stereo_to_mid_side(st)
    assert mid.dtype is torch.float32
    assert torch.equal(mid, torch.tensor([[[1.5, 3.5]]]))
    assert torch.equal(side, torch.tensor([[[0.5, 0.5]]]))


def test_stereo_to_mid_side_grad_flows():
    st = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 2.0, 4.0]]], requires_grad=True)
    mid, side = stereo_to_mid_side(st)
    (mid.sum() + side.sum()).backward()
    assert torch.equal(
        st.grad, torch.tensor([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]])
    )


# ----------------------------------------------------------- mid_side_to_stereo


def test_mid_side_to_stereo_signature():
    assert str(inspect.signature(mid_side_to_stereo)) == (
        "(mid: 'torch.Tensor', side: 'torch.Tensor') -> 'torch.Tensor'"
    )


def test_mid_side_to_stereo_channel_order_golden():
    # channel 0 = mid + side (left), channel 1 = mid - side (right)
    mid = torch.tensor([[[0.5, 2.0]]])
    side = torch.tensor([[[0.5, 0.0]]])
    rec = mid_side_to_stereo(mid, side)
    assert rec.shape == (1, 2, 2)
    assert rec[0, 0].tolist() == [1.0, 2.0]
    assert rec[0, 1].tolist() == [0.0, 2.0]


def test_mid_side_roundtrip_exact():
    st = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 2.0, 4.0]]])
    mid, side = stereo_to_mid_side(st)
    assert torch.equal(mid_side_to_stereo(mid, side), st)


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [((1, 1, 4), (1, 1, 5)), ((1, 1, 4), (2, 1, 4))],
)
def test_mid_side_to_stereo_mismatch_exact(a_shape, b_shape):
    with pytest.raises(ValueError) as exc:
        mid_side_to_stereo(torch.zeros(*a_shape), torch.zeros(*b_shape))
    assert str(exc.value) == (
        f"mid/side shape mismatch: {tuple(a_shape)} vs {tuple(b_shape)}"
    )
    assert exc.value.args == (str(exc.value),)


def test_mid_side_to_stereo_1d_indexerror_quirk():
    # no ndim guard: torch.cat(dim=1) on 1-D inputs raises IndexError
    with pytest.raises(IndexError) as exc:
        mid_side_to_stereo(torch.zeros(3), torch.zeros(3))
    assert str(exc.value) == (
        "Dimension out of range (expected to be in range of [-1, 0], but got 1)"
    )


# ----------------------------------------------------------------- AudioCodec


def test_audio_codec_is_protocol_not_runtime_checkable():
    assert AudioCodec._is_protocol is True
    assert AudioCodec._is_runtime_protocol is False
    assert AudioCodec.__module__ == "theama.model.audio_codec"


def test_audio_codec_members():
    assert [n for n in vars(AudioCodec) if not n.startswith("_")] == [
        "encode",
        "decode",
    ]


def test_audio_codec_isinstance_typeerror_exact():
    with pytest.raises(TypeError) as exc:
        isinstance(MockAudioCodec(), AudioCodec)
    assert str(exc.value) == (
        "Instance and class checks can only be used with @runtime_checkable protocols"
    )


# --------------------------------------------------------------- encode_stereo


def test_encode_stereo_signature():
    assert str(inspect.signature(encode_stereo)) == (
        "(codec: 'AudioCodec', waveform: 'torch.Tensor') -> 'torch.Tensor'"
    )
    assert encode_stereo.__module__ == "theama.model.audio_codec"


def test_encode_stereo_token_layout_golden():
    codec = MockAudioCodec()
    st = torch.randn(1, 2, 1024, generator=torch.Generator().manual_seed(3))
    tokens = encode_stereo(codec, st)
    assert tokens.shape == (1, 2, 2048)
    mid, side = stereo_to_mid_side(st)
    # first latent_dim columns are the mid encode, rest are the side encode
    assert torch.equal(tokens[..., :1024], codec.encode(mid))
    assert torch.equal(tokens[..., 1024:], codec.encode(side))


def test_encode_stereo_output_shape_multi_batch():
    codec = MockAudioCodec()
    st = torch.randn(2, 2, 2048, generator=torch.Generator().manual_seed(7))
    assert encode_stereo(codec, st).shape == (2, 4, 2048)


def test_encode_stereo_validates_waveform_before_codec():
    class Boom:
        spec = DAC_44K

        def encode(self, waveform):  # pragma: no cover - must not run
            raise RuntimeError("codec boom")

    with pytest.raises(ValueError) as exc:
        encode_stereo(Boom(), torch.zeros(1, 1, 512))
    assert str(exc.value) == "expected stereo waveform (B, 2, T), got (1, 1, 512)"


def test_encode_stereo_latent_mismatch_exact():
    class Flaky:
        spec = DAC_44K

        def __init__(self):
            self.calls = 0

        def encode(self, waveform):
            self.calls += 1
            return torch.zeros(1, 2 + self.calls, 1024)

    with pytest.raises(ValueError) as exc:
        encode_stereo(Flaky(), torch.zeros(1, 2, 512))
    assert str(exc.value) == "mid/side codec latent shapes differ"
    assert exc.value.args == ("mid/side codec latent shapes differ",)


# --------------------------------------------------------------- decode_stereo


def test_decode_stereo_signature():
    assert str(inspect.signature(decode_stereo)) == (
        "(codec: 'AudioCodec', latents: 'torch.Tensor') -> 'torch.Tensor'"
    )
    assert decode_stereo.__module__ == "theama.model.audio_codec"


@pytest.mark.parametrize(
    "shape",
    [(1, 10, 100), (1, 2, 10, 2048), (2048,)],
)
def test_decode_stereo_bad_shape_exact(shape):
    with pytest.raises(ValueError) as exc:
        decode_stereo(MockAudioCodec(), torch.zeros(*shape))
    assert str(exc.value) == (
        f"expected stereo latents (B,T_lat,2048), got {tuple(shape)}"
    )


def test_decode_stereo_error_echoes_custom_spec_dim():
    spec = AudioCodecSpec("x", "r", "MIT", 8000, 80, 4, 2, 8, "mid_side")
    with pytest.raises(ValueError) as exc:
        decode_stereo(MockAudioCodec(spec), torch.zeros(1, 5, 7))
    assert str(exc.value) == "expected stereo latents (B,T_lat,8), got (1, 5, 7)"


def test_decode_stereo_roundtrip_shapes():
    codec = MockAudioCodec()
    st = torch.randn(2, 2, 2048, generator=torch.Generator().manual_seed(7))
    back = decode_stereo(codec, encode_stereo(codec, st))
    assert back.shape == (2, 2, 2048)
    assert torch.isfinite(back).all()


# -------------------------------------------------------------- MockAudioCodec


def test_mock_init_signature_default_spec_repr():
    assert str(inspect.signature(MockAudioCodec.__init__)) == (
        f"(self, spec: 'AudioCodecSpec' = {DAC_44K_REPR}, seed: 'int' = 0)"
    )
    assert MockAudioCodec.__module__ == "theama.model.audio_codec"


def test_mock_method_signatures():
    assert str(inspect.signature(MockAudioCodec.encode)) == (
        "(self, waveform: 'torch.Tensor') -> 'torch.Tensor'"
    )
    assert str(inspect.signature(MockAudioCodec.decode)) == (
        "(self, latents: 'torch.Tensor') -> 'torch.Tensor'"
    )


def test_mock_default_spec_identity():
    assert MockAudioCodec().spec is DAC_44K


def test_mock_proj_shape_dtype():
    codec = MockAudioCodec()
    assert codec._proj.shape == (1, 512, 1024)
    assert codec._proj.dtype is torch.float32


def test_mock_custom_spec_proj_shape():
    spec = AudioCodecSpec("t", "r", "MIT", 8000, 80, 4, 2, 8, "mid_side")
    codec = MockAudioCodec(spec)
    assert codec.spec is spec
    assert codec._proj.shape == (1, 80, 4)


def test_mock_seed_determinism():
    assert torch.equal(MockAudioCodec()._proj, MockAudioCodec()._proj)
    assert not torch.equal(MockAudioCodec(seed=0)._proj, MockAudioCodec(seed=1)._proj)


@pytest.mark.parametrize(
    "shape",
    [(1, 2, 512), (2, 512), (1, 1, 512, 1)],
)
def test_mock_encode_bad_rank_or_channels_exact(shape):
    with pytest.raises(ValueError) as exc:
        MockAudioCodec().encode(torch.zeros(*shape))
    assert str(exc.value) == (
        f"expected mono waveform (B, 1, T), got {tuple(shape)}"
    )


def test_mock_encode_non_multiple_of_hop_exact():
    with pytest.raises(ValueError) as exc:
        MockAudioCodec().encode(torch.zeros(1, 1, 513))
    assert str(exc.value) == "waveform length 513 is not a multiple of hop 512"
    assert exc.value.args == ("waveform length 513 is not a multiple of hop 512",)


def test_mock_encode_zero_length_quirk():
    out = MockAudioCodec().encode(torch.zeros(1, 1, 0))
    assert out.shape == (1, 0, 1024)


def test_mock_encode_golden_values():
    codec = MockAudioCodec()
    lat = codec.encode(torch.arange(1024, dtype=torch.float32).reshape(1, 1, 1024))
    assert lat.shape == (1, 2, 1024)
    assert lat.dtype is torch.float32
    assert lat[0, 0, :4].tolist() == pytest.approx(
        [158.5771484375, -99.22097778320312, -295.05718994140625, 158.86477661132812]
    )
    assert lat[0, 1, :4].tolist() == pytest.approx(
        [456.0596618652344, -69.14247131347656, -875.7733764648438, 203.12875366210938]
    )


def test_mock_encode_deterministic_across_calls():
    codec = MockAudioCodec()
    w = torch.randn(1, 1, 1024, generator=torch.Generator().manual_seed(11))
    assert torch.equal(codec.encode(w), codec.encode(w))


def test_mock_encode_grad_flows_to_waveform():
    codec = MockAudioCodec()
    w = torch.zeros(1, 1, 512, requires_grad=True)
    codec.encode(w).sum().backward()
    assert w.grad.abs().sum().item() > 0


@pytest.mark.parametrize(
    "shape",
    [(1, 5, 512), (2, 5)],
)
def test_mock_decode_bad_shape_exact(shape):
    with pytest.raises(ValueError) as exc:
        MockAudioCodec().decode(torch.zeros(*shape))
    assert str(exc.value) == (
        f"expected latents (B, T_lat, 1024), got {tuple(shape)}"
    )


def test_mock_decode_repeats_frames_over_hop():
    codec = MockAudioCodec()
    rec = codec.decode(torch.zeros(1, 3, 1024))
    assert rec.shape == (1, 1, 3 * 512)
    assert torch.equal(rec, torch.zeros(1, 1, 1536))
