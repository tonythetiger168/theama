# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for src/theama/model/rope3d.py (3D multimodal RoPE).

Base coverage touches rope3d only indirectly (test_m1_dit_wrapper /
test_m2_av_time_alignment / test_smoke). This suite pins module-level
boundaries, all probed against the real module before writing (先實測後落稿).
Pure CPU math — no GPU, no network, no real weights.
"""

import math

import pytest
import torch

from theama.model.rope3d import (
    apply_rope,
    audio_time_map,
    audio_token_time_positions,
    build_3d_rope,
    causal_vae_latent_frames,
    rope_1d,
    rope_freqs,
    video_token_time_positions,
)


# ---- rope_freqs ------------------------------------------------------------

def test_rope_freqs_odd_dim_quirk():
    # docstring says size dim//2, but arange(0, 3, 2) yields 2 entries — 觀察值
    assert rope_freqs(3).tolist() == [1.0, 0.002154434332624078]


def test_rope_freqs_zero_dim_empty():
    assert rope_freqs(0).tolist() == []


def test_rope_freqs_theta_one_all_ones():
    assert rope_freqs(4, theta=1.0).tolist() == [1.0, 1.0]


def test_rope_freqs_dim4_exact_values():
    assert rope_freqs(4).tolist() == [1.0, 0.009999999776482582]


# ---- build_3d_rope ---------------------------------------------------------

def test_build_dim6_width_quirk():
    # dt=3 -> rope_freqs(3) has 2 entries (arange(0,3,2)); dh=1 -> 1 entry;
    # cat width 2+1+1=4, not dim//2=3 — 觀察值
    assert build_3d_rope(2, 2, 2, 6).shape == (8, 4)


def test_build_dim2_width_one():
    # dh = 0 -> h/w freqs empty, only the t column survives
    assert build_3d_rope(2, 2, 2, 2).shape == (8, 1)


def test_build_zero_frames_reshape_error():
    with pytest.raises(RuntimeError) as ei:
        build_3d_rope(0, 2, 2, 8)
    assert str(ei.value) == (
        "cannot reshape tensor of 0 elements into shape [0, -1] because the "
        "unspecified dimension size -1 can be any value and is ambiguous"
    )


def test_build_grid_exact_values():
    # (t=1, h=1, w=2, dim=8): dh=2 -> rope_freqs(2)=[1.0]; w=1 token gets fw=1
    assert build_3d_rope(1, 1, 2, 8).tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


# ---- audio_time_map --------------------------------------------------------

def test_audio_time_map_single_video_frame_not_collapsed():
    # max(video_t - 1, 1) clamps the range to 1 — no collapse here (caller does it)
    assert audio_time_map(1, 3).tolist() == [0.0, 0.5, 1.0]


def test_audio_time_map_zero_video_frames_quirk():
    # no validation: video_t=0 -> max(-1, 1) = 1 — 觀察值
    assert audio_time_map(0, 3).tolist() == [0.0, 0.5, 1.0]


def test_audio_time_map_negative_video_frames_quirk():
    # negative video_t silently maps onto 0..1 as well — 觀察值
    assert audio_time_map(-2, 3).tolist() == [0.0, 0.5, 1.0]


def test_audio_time_map_zero_audio_tokens_empty():
    assert audio_time_map(5, 0).tolist() == []


def test_audio_time_map_endpoints_aligned():
    assert audio_time_map(4, 3).tolist() == [0.0, 1.5, 3.0]


# ---- apply_rope ------------------------------------------------------------

def test_apply_rope_odd_dim_broadcast_error():
    x = torch.randn(1, 1, 2, 5)
    freqs = torch.zeros(2, 3)
    with pytest.raises(RuntimeError) as ei:
        apply_rope(x, freqs)
    assert str(ei.value) == (
        "The size of tensor a (2) must match the size of tensor b (3) "
        "at non-singleton dimension 3"
    )


def test_apply_rope_freqs_width_mismatch_error():
    x = torch.randn(1, 1, 3, 4)
    with pytest.raises(RuntimeError) as ei:
        apply_rope(x, torch.zeros(3, 3))
    assert str(ei.value) == (
        "The size of tensor a (2) must match the size of tensor b (3) "
        "at non-singleton dimension 3"
    )


def test_apply_rope_zero_position_is_identity():
    x = torch.randn(1, 1, 3, 4)
    out = apply_rope(x, rope_1d(torch.zeros(3), 4))
    assert torch.equal(out, x)


def test_apply_rope_preserves_norm():
    x = torch.tensor([[[[0.5, -1.25, 3.0, 2.0], [1.5, 0.25, -0.75, 2.5]]]])
    out = apply_rope(x, rope_1d(torch.tensor([1.0, 2.0]), 4))
    assert abs(out.norm().item() - x.norm().item()) < 1e-6


def test_apply_rope_quarter_turn_exact_rotation():
    # dim=2 -> rope_freqs(2)=[1.0] so angle == position; at pi/2: (x1, x2) -> (-x2, x1)
    x = torch.tensor([[[[1.0, 2.0]]]])  # x1=[1], x2=[2]
    out = apply_rope(x, rope_1d(torch.tensor([math.pi / 2]), 2))
    assert torch.allclose(out, torch.tensor([[[[-2.0, 1.0]]]]), atol=1e-6)


# ---- causal_vae_latent_frames ----------------------------------------------

def test_causal_vae_latent_frames_wan_anchor():
    assert causal_vae_latent_frames(121) == 31


def test_causal_vae_latent_frames_exact_multiple():
    assert causal_vae_latent_frames(120) == 30


def test_causal_vae_latent_frames_single_frame():
    assert causal_vae_latent_frames(1) == 1


def test_causal_vae_latent_frames_stride_one():
    assert causal_vae_latent_frames(5, 1) == 5


@pytest.mark.parametrize("frames,stride", [(0, 4), (8, 0), (-3, 4)])
def test_causal_vae_latent_frames_rejects_non_positive(frames, stride):
    with pytest.raises(ValueError) as ei:
        causal_vae_latent_frames(frames, stride)
    assert str(ei.value) == "num_frames and temporal_stride must be positive"


# ---- video_token_time_positions --------------------------------------------

def test_video_token_time_positions_frame_major_order():
    assert video_token_time_positions(2, 1, 2).tolist() == [0.0, 0.0, 1.0, 1.0]


def test_video_token_time_positions_float32():
    assert video_token_time_positions(2, 1, 1).dtype == torch.float32


def test_video_token_time_positions_rejects_zero_dim():
    with pytest.raises(ValueError) as ei:
        video_token_time_positions(2, 0, 2)
    assert str(ei.value) == "video token grid dims must be positive"


# ---- audio_token_time_positions --------------------------------------------

def test_audio_token_positions_single_video_frame_collapse():
    # the `* (video_frames > 1)` gate zeroes every audio token
    assert audio_token_time_positions(1, 3).tolist() == [0.0, 0.0, 0.0]


def test_audio_token_positions_single_audio_token_zero():
    out = audio_token_time_positions(5, 1)
    assert out.shape == (1,)
    assert out.tolist() == [0.0]


def test_audio_token_positions_endpoint_aligned():
    assert audio_token_time_positions(4, 3).tolist() == [0.0, 1.5, 3.0]


@pytest.mark.parametrize("v,a", [(0, 3), (5, 0)])
def test_audio_token_positions_rejects_non_positive(v, a):
    with pytest.raises(ValueError) as ei:
        audio_token_time_positions(v, a)
    assert str(ei.value) == "video_frames and audio_t must be positive"


# ---- rope_1d ---------------------------------------------------------------

@pytest.mark.parametrize("dim", [3, 0, -2])
def test_rope_1d_rejects_bad_dim(dim):
    with pytest.raises(ValueError) as ei:
        rope_1d(torch.zeros(2), dim)
    assert str(ei.value) == f"rotary dim must be a positive even number, got {dim}"


def test_rope_1d_custom_theta():
    assert rope_1d(torch.tensor([1.0]), 4, theta=100.0).tolist() == [
        [1.0, 0.10000000149011612]
    ]


def test_rope_1d_fractional_positions_exact():
    assert rope_1d(torch.tensor([0.0, 2.5]), 4).tolist() == [
        [0.0, 0.0],
        [2.5, 0.02499999850988388],
    ]


def test_rope_1d_int_positions_float_output():
    out = rope_1d(torch.tensor([0, 1]), 4)
    assert out.dtype == torch.float32
    assert out.shape == (2, 2)
