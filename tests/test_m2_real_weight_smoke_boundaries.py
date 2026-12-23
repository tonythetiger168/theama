# SPDX-License-Identifier: Apache-2.0
"""Boundary-contract pins for ``theama.train.real_weight_smoke``.

The base ``test_m2_real_weight_smoke.py`` covers the CPU happy paths (tiny
MockAudioCodec / tiny Wan adapter round-trips, loader plumbing, CLI parser).
This file pins the module's boundary semantics instead: module face, exact
signatures, the CUDA helper guards, DAC smoke validation/failure messages,
Wan smoke dimension validation order, and report-contract goldens. All pins
were probed against the real module before being written down.

CPU-only: no GPU, no network, no weights, no ffmpeg.
"""

import inspect
import math

import pytest
import torch

from theama.model.audio_codec import AudioCodecSpec, MockAudioCodec
from theama.model.wan_adapter import WanAdapterSpec, WanVideoAdapter
from theama.train import real_weight_smoke as rws
from theama.train.real_weight_smoke import (
    cuda_memory_gib,
    reset_cuda_peak,
    run_dac_smoke,
    run_wan_smoke,
)


# --------------------------------------------------------------------------
# Shared tiny fixtures (same shapes as the base suite, independently built).
# --------------------------------------------------------------------------


def _tiny_spec() -> AudioCodecSpec:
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


def _tiny_codec() -> MockAudioCodec:
    return MockAudioCodec(_tiny_spec())


class _FakeWanTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.25))

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        return_dict=True,
    ):
        assert return_dict is False
        tv = timestep.to(hidden_states.dtype)[:, None, None, None, None] / 1000.0
        return (hidden_states * self.gain + tv,)


def _tiny_wan() -> WanVideoAdapter:
    spec = WanAdapterSpec("tiny-wan", "example/tiny-wan", latent_channels=8, text_dim=12)
    return WanVideoAdapter(_FakeWanTransformer(), spec)


WAN_KW = dict(
    device="cpu",
    dtype=torch.float32,
    audio_latent_dim=16,
    audio_dim=32,
    audio_frames=5,
    text_length=3,
    learning_rate=0.01,
)


class _CountCodec:
    """Zero codec honoring the spec shapes; records encode/decode call counts."""

    def __init__(self, spec):
        self.spec = spec
        self.enc = 0
        self.dec = 0

    def encode(self, x):
        self.enc += 1
        return torch.zeros(1, self.spec.frames_for_seconds(1.0), self.spec.latent_dim)

    def decode(self, x):
        self.dec += 1
        return torch.zeros(1, 1, x.shape[1] * self.spec.hop_length)


# --------------------------------------------------------------------------
# Module face.
# --------------------------------------------------------------------------


def test_module_all_golden():
    assert rws.__all__ == [
        "cuda_memory_gib",
        "reset_cuda_peak",
        "run_dac_smoke",
        "run_wan_smoke",
    ]


def test_module_all_is_list():
    assert type(rws.__all__) is list


def test_module_imports_torch_at_top_level():
    # Unlike the lazy-import CPU-safe modules, this one pulls torch eagerly.
    assert rws.torch is torch


def test_module_name_verbatim():
    assert rws.__name__ == "theama.train.real_weight_smoke"


@pytest.mark.parametrize(
    "name", ["cuda_memory_gib", "reset_cuda_peak", "run_dac_smoke", "run_wan_smoke"]
)
def test_module_functions_module_attr_verbatim(name):
    func = getattr(rws, name)
    assert func.__module__ == "theama.train.real_weight_smoke"
    assert rws.__dict__[name] is func


@pytest.mark.parametrize(
    "name,expected",
    [
        ("reset_cuda_peak", "(device: 'str | torch.device') -> 'None'"),
        ("cuda_memory_gib", "(device: 'str | torch.device') -> 'dict[str, float]'"),
        (
            "run_dac_smoke",
            "(codec, *, device: 'str | torch.device' = 'cuda', seconds: 'float' = 1.0)"
            " -> 'tuple[dict, torch.Tensor, torch.Tensor]'",
        ),
        (
            "run_wan_smoke",
            "(video, *, device: 'str | torch.device' = 'cuda',"
            " dtype: 'torch.dtype' = torch.bfloat16,"
            " audio_latent_dim: 'int' = 2048, audio_dim: 'int' = 64,"
            " audio_layers: 'int' = 2, audio_frames: 'int' = 8,"
            " text_length: 'int' = 16, latent_frames: 'int' = 1,"
            " latent_height: 'int' = 2, latent_width: 'int' = 2,"
            " learning_rate: 'float' = 0.0001,"
            " bridge_location: 'str' = 'latent_pre_backbone',"
            " bridge_lora_rank: 'int' = 0,"
            " bridge_lora_alpha: 'float | None' = None,"
            " bridge_time_rope: 'bool' = False, bridge_qk_norm: 'bool' = False,"
            " seed: 'int' = 42) -> 'dict'",
        ),
    ],
)
def test_function_signatures_stringified(name, expected):
    assert str(inspect.signature(getattr(rws, name))) == expected


# --------------------------------------------------------------------------
# reset_cuda_peak.
# --------------------------------------------------------------------------


def test_reset_cuda_peak_cpu_str_returns_none():
    assert reset_cuda_peak("cpu") is None


def test_reset_cuda_peak_cpu_device_returns_none():
    assert reset_cuda_peak(torch.device("cpu")) is None


def test_reset_cuda_peak_non_cuda_device_is_noop():
    assert reset_cuda_peak("meta") is None


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA host would not raise")
def test_reset_cuda_peak_cuda_unavailable_message_verbatim():
    with pytest.raises(RuntimeError) as exc:
        reset_cuda_peak("cuda")
    assert str(exc.value) == "CUDA was requested but torch.cuda.is_available() is false"
    assert exc.value.args == (
        "CUDA was requested but torch.cuda.is_available() is false",
    )


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA host would not raise")
def test_reset_cuda_peak_indexed_cuda_device_same_message():
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        reset_cuda_peak(torch.device("cuda:0"))


def test_reset_cuda_peak_bogus_device_string_rejected():
    with pytest.raises(RuntimeError) as exc:
        reset_cuda_peak("bogus")
    assert "device type at start of device string: bogus" in str(exc.value)


# --------------------------------------------------------------------------
# cuda_memory_gib.
# --------------------------------------------------------------------------


def test_cuda_memory_gib_cpu_returns_empty_dict():
    assert cuda_memory_gib("cpu") == {}


def test_cuda_memory_gib_returns_exact_dict_type():
    assert type(cuda_memory_gib("cpu")) is dict


def test_cuda_memory_gib_cpu_device_object():
    assert cuda_memory_gib(torch.device("cpu")) == {}


def test_cuda_memory_gib_non_cuda_device_empty():
    assert cuda_memory_gib("meta") == {}


def test_cuda_memory_gib_bogus_device_string_rejected():
    with pytest.raises(RuntimeError) as exc:
        cuda_memory_gib("bogus")
    assert "device type at start of device string: bogus" in str(exc.value)


# --------------------------------------------------------------------------
# run_dac_smoke: validation and calling convention.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_seconds", [0, -1.5, -0.0])
def test_dac_smoke_non_positive_seconds_rejected(bad_seconds):
    with pytest.raises(ValueError) as exc:
        run_dac_smoke(_tiny_codec(), device="cpu", seconds=bad_seconds)
    assert str(exc.value) == "seconds must be > 0"


def test_dac_smoke_seconds_validation_precedes_codec_access():
    # None codec + bad seconds must raise ValueError, not AttributeError.
    with pytest.raises(ValueError, match="seconds must be > 0"):
        run_dac_smoke(None, device="cpu", seconds=0)


def test_dac_smoke_keyword_only_arguments():
    with pytest.raises(TypeError) as exc:
        run_dac_smoke(_tiny_codec(), "cpu", 1.0)
    assert str(exc.value) == "run_dac_smoke() takes 1 positional argument but 3 were given"


# --------------------------------------------------------------------------
# run_dac_smoke: report contract goldens (tiny mock codec, CPU).
# --------------------------------------------------------------------------


def test_dac_smoke_report_key_set_golden_cpu():
    report, _, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert sorted(report.keys()) == [
        "codec",
        "device",
        "input_shape",
        "latent_frame_rate",
        "latent_shape",
        "note",
        "reconstruction_relative_l2",
        "restored_shape",
        "sample_rate",
        "smoke",
        "status",
    ]


def test_dac_smoke_report_scalar_values_golden():
    report, _, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert report["status"] == "ok"
    assert report["smoke"] == "dac_stereo_encode_decode"
    assert report["codec"] == "tiny-dac"
    assert report["device"] == "cpu"
    assert report["sample_rate"] == 8
    assert report["latent_frame_rate"] == 4.0
    assert report["note"] == "codec/layout smoke only; no perceptual-quality gate is claimed"


def test_dac_smoke_report_shape_lists_golden():
    report, _, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert report["input_shape"] == [1, 2, 8]
    assert report["latent_shape"] == [1, 4, 8]
    assert report["restored_shape"] == [1, 2, 8]


def test_dac_smoke_waveform_dtype_and_return_types():
    _, waveform, restored = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert waveform.dtype == torch.float32
    assert isinstance(restored, torch.Tensor)
    assert restored.shape == waveform.shape


def test_dac_smoke_waveform_aliases_to_dc_quirk():
    # 440 Hz / 660 Hz tones sampled at 8 Hz both alias onto DC, so the probe
    # waveform is all zeros up to float32 sin rounding.
    _, waveform, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert waveform.abs().max().item() < 1e-4
    assert waveform[0, 0, 0].item() == 0.0
    # ...but the two channels are not bit-identical rounding patterns.
    assert not torch.equal(waveform[0, 0], waveform[0, 1])


def test_dac_smoke_relative_l2_is_float_and_finite():
    report, _, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=1.0)
    assert type(report["reconstruction_relative_l2"]) is float
    assert math.isfinite(report["reconstruction_relative_l2"])


def test_dac_smoke_stereo_calls_codec_twice_each_way():
    codec = _CountCodec(_tiny_spec())
    report, _, _ = run_dac_smoke(codec, device="cpu", seconds=1.0)
    assert (codec.enc, codec.dec) == (2, 2)
    # Zero reconstruction against a (near-)zero-aliased waveform: the error
    # norm equals the waveform norm, so the clamped ratio is exactly 1.0.
    assert report["reconstruction_relative_l2"] == 1.0


def test_dac_smoke_half_second_shapes():
    report, _, _ = run_dac_smoke(_tiny_codec(), device="cpu", seconds=0.5)
    assert report["input_shape"] == [1, 2, 4]
    assert report["latent_shape"] == [1, 2, 8]
    assert report["restored_shape"] == [1, 2, 4]


# --------------------------------------------------------------------------
# run_dac_smoke: failure-path messages.
# --------------------------------------------------------------------------


class _BadLatentCodec(_CountCodec):
    def encode(self, x):
        self.enc += 1
        return torch.zeros(1, 999, self.spec.latent_dim)


def test_dac_smoke_latent_shape_mismatch_message_verbatim():
    with pytest.raises(RuntimeError) as exc:
        run_dac_smoke(_BadLatentCodec(_tiny_spec()), device="cpu", seconds=1.0)
    assert str(exc.value) == "DAC tokens (1, 999, 8) != (1, 4, 8)"


class _BadRestoredCodec(_CountCodec):
    def decode(self, x):
        self.dec += 1
        return torch.zeros(1, 1, 7)


def test_dac_smoke_restored_shape_mismatch_message_verbatim():
    with pytest.raises(RuntimeError) as exc:
        run_dac_smoke(_BadRestoredCodec(_tiny_spec()), device="cpu", seconds=1.0)
    assert str(exc.value) == "DAC reconstruction (1, 2, 7) != input (1, 2, 8)"


class _NanLatentCodec(_CountCodec):
    def encode(self, x):
        self.enc += 1
        latents = torch.zeros(1, self.spec.frames_for_seconds(1.0), self.spec.latent_dim)
        latents[0, 0, 0] = float("nan")
        return latents


def test_dac_smoke_non_finite_latents_message_verbatim():
    with pytest.raises(RuntimeError) as exc:
        run_dac_smoke(_NanLatentCodec(_tiny_spec()), device="cpu", seconds=1.0)
    assert str(exc.value) == "DAC smoke produced non-finite values"


class _InfRestoredCodec(_CountCodec):
    def decode(self, x):
        self.dec += 1
        audio = torch.zeros(1, 1, x.shape[1] * self.spec.hop_length)
        audio[0, 0, 0] = float("inf")
        return audio


def test_dac_smoke_non_finite_restored_message_verbatim():
    with pytest.raises(RuntimeError) as exc:
        run_dac_smoke(_InfRestoredCodec(_tiny_spec()), device="cpu", seconds=1.0)
    assert str(exc.value) == "DAC smoke produced non-finite values"


# --------------------------------------------------------------------------
# run_wan_smoke: dimension validation.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim",
    [
        "audio_latent_dim",
        "audio_dim",
        "audio_layers",
        "audio_frames",
        "text_length",
        "latent_frames",
        "latent_height",
        "latent_width",
    ],
)
def test_wan_smoke_zero_dimension_rejected(dim):
    with pytest.raises(ValueError) as exc:
        run_wan_smoke(_tiny_wan(), **{**WAN_KW, dim: 0})
    assert str(exc.value) == "all smoke dimensions must be positive"


def test_wan_smoke_negative_dimension_rejected():
    with pytest.raises(ValueError) as exc:
        run_wan_smoke(_tiny_wan(), **{**WAN_KW, "audio_dim": -1})
    assert str(exc.value) == "all smoke dimensions must be positive"


def test_wan_smoke_multiple_bad_dims_single_message():
    with pytest.raises(ValueError) as exc:
        run_wan_smoke(
            _tiny_wan(), **{**WAN_KW, "audio_dim": 0, "latent_width": 0}
        )
    assert str(exc.value) == "all smoke dimensions must be positive"


def test_wan_smoke_validation_precedes_video_access():
    # None video + bad dims must raise ValueError, not AttributeError.
    with pytest.raises(ValueError, match="all smoke dimensions must be positive"):
        run_wan_smoke(None, **{**WAN_KW, "audio_dim": 0})


def test_wan_smoke_keyword_only_arguments():
    with pytest.raises(TypeError) as exc:
        run_wan_smoke(_tiny_wan(), "cpu")
    assert str(exc.value) == "run_wan_smoke() takes 1 positional argument but 2 were given"


# --------------------------------------------------------------------------
# run_wan_smoke: report contract goldens (tiny Wan adapter, CPU).
# --------------------------------------------------------------------------


def test_wan_smoke_report_key_set_golden_cpu():
    report = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert sorted(report.keys()) == [
        "adapter",
        "audio_shape",
        "bridge_grad_tensors",
        "bridge_location",
        "bridge_lora_alpha",
        "bridge_lora_rank",
        "bridge_qk_norm",
        "bridge_time_rope",
        "bridge_video_dim",
        "device",
        "dtype",
        "max_bridge_delta",
        "metrics",
        "note",
        "smoke",
        "status",
        "text_cond_shape",
        "trainable_parameters",
        "updated_bridge_tensors",
        "video_shape",
        "wan_bridge_blocks",
        "wan_frozen",
    ]


def test_wan_smoke_report_scalar_values_golden():
    report = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert report["status"] == "ok"
    assert report["smoke"] == "wan_5d_av_forward_backward"
    assert report["adapter"] == "tiny-wan"
    assert report["device"] == "cpu"
    assert report["dtype"] == "float32"
    assert report["video_shape"] == [1, 8, 1, 2, 2]
    assert report["audio_shape"] == [1, 5, 16]
    assert report["text_cond_shape"] == [1, 3, 12]
    assert report["bridge_location"] == "latent_pre_backbone"
    assert report["bridge_video_dim"] == 8
    assert report["wan_bridge_blocks"] == []
    assert report["bridge_lora_rank"] == 0
    assert report["bridge_lora_alpha"] is None
    assert report["bridge_time_rope"] is False
    assert report["bridge_qk_norm"] is False
    assert report["wan_frozen"] is True
    assert (
        report["note"]
        == "random latent/text-conditioning smoke; no video or A/V quality gate is claimed"
    )


def test_wan_smoke_counter_types_and_values_golden():
    report = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert report["trainable_parameters"] == 6880
    assert type(report["trainable_parameters"]) is int
    assert report["bridge_grad_tensors"] == 32
    assert report["updated_bridge_tensors"] == 32
    assert report["updated_bridge_tensors"] == report["bridge_grad_tensors"]
    assert type(report["max_bridge_delta"]) is float
    assert report["max_bridge_delta"] > 0


def test_wan_smoke_metrics_key_set_golden():
    report = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert sorted(report["metrics"].keys()) == [
        "audio_loss",
        "cfg_dropped",
        "grad_norm",
        "loss",
        "t_audio_mean",
        "t_video_mean",
        "task_id",
        "video_loss",
    ]
    assert report["metrics"]["task_id"] == 0.0
    assert report["metrics"]["cfg_dropped"] == 0.0
    assert all(math.isfinite(value) for value in report["metrics"].values())


def test_wan_smoke_same_seed_is_deterministic():
    first = run_wan_smoke(_tiny_wan(), **WAN_KW)
    second = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert first["metrics"] == second["metrics"]
    assert first["max_bridge_delta"] == second["max_bridge_delta"]


def test_wan_smoke_different_seed_changes_metrics():
    base = run_wan_smoke(_tiny_wan(), **WAN_KW)
    other = run_wan_smoke(_tiny_wan(), **{**WAN_KW, "seed": 7})
    assert base["metrics"] != other["metrics"]


def test_wan_smoke_lora_alpha_defaults_to_twice_rank():
    report = run_wan_smoke(_tiny_wan(), **{**WAN_KW, "bridge_lora_rank": 2})
    assert report["bridge_lora_rank"] == 2
    assert report["bridge_lora_alpha"] == 4


def test_wan_smoke_explicit_lora_alpha_wins():
    report = run_wan_smoke(
        _tiny_wan(), **{**WAN_KW, "bridge_lora_rank": 2, "bridge_lora_alpha": 8.0}
    )
    assert report["bridge_lora_alpha"] == 8.0


def test_wan_smoke_lora_alpha_without_rank_passthrough():
    report = run_wan_smoke(_tiny_wan(), **{**WAN_KW, "bridge_lora_alpha": 8.0})
    assert report["bridge_lora_rank"] == 0
    assert report["bridge_lora_alpha"] == 8.0


def test_wan_smoke_time_rope_qk_norm_flags_echo_and_widen_bridges():
    report = run_wan_smoke(
        _tiny_wan(), **{**WAN_KW, "bridge_time_rope": True, "bridge_qk_norm": True}
    )
    assert report["bridge_time_rope"] is True
    assert report["bridge_qk_norm"] is True
    assert report["status"] == "ok"
    assert report["trainable_parameters"] == 6920
    assert report["bridge_grad_tensors"] == 40


def test_wan_smoke_wan_blocks_requires_inner_dim_message_verbatim():
    # The fake transformer exposes no patch_embedding, so the wan_blocks
    # location surfaces the adapter's inner_dim guard verbatim.
    with pytest.raises(ValueError) as exc:
        run_wan_smoke(_tiny_wan(), **{**WAN_KW, "bridge_location": "wan_blocks"})
    assert str(exc.value) == "Wan transformer must expose patch_embedding.out_channels"


def test_wan_smoke_latent_path_never_touches_inner_dim():
    # Same patch_embedding-less fake runs fine on the latent-grid path.
    report = run_wan_smoke(_tiny_wan(), **WAN_KW)
    assert report["status"] == "ok"
    assert report["bridge_video_dim"] == 8
