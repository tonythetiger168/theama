# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for JointAVSampler (src/theama/inference/joint_av_sampler.py)."""

from __future__ import annotations

import torch
import torch.nn as nn

from theama.inference.joint_av_sampler import (
    JointAVSampler,
    JointAVSamplerConfig,
    flow_shift_schedule,
)
from theama.model.audio_codec import AudioLatentStats
from theama.model.audio_dit import AudioDiT
from theama.train.joint_av_runner import StubVideoBackbone


def test_flow_shift_schedule_monotone_and_endpoints():
    sched = flow_shift_schedule(20, shift=5.0)
    assert sched.shape == (21,)
    assert float(sched[0]) == 1.0 and float(sched[-1]) == 0.0
    assert bool((sched[:-1] > sched[1:]).all())
    # Higher shift spends more timesteps near high noise
    linear = flow_shift_schedule(20, shift=1.0)
    assert float(sched[10]) > float(linear[10])


def test_joint_sampler_exact_one_step_recovery_with_oracle_velocity():
    torch.manual_seed(0)
    target_v = torch.randn(1, 4, 2, 2, 2)
    target_a = torch.randn(1, 6, 16)

    gen_ref = torch.Generator().manual_seed(123)
    init_a = torch.randn((1, 6, 16), generator=gen_ref)
    init_v = torch.randn((1, 4, 2, 2, 2), generator=gen_ref)

    class _OracleVideo(nn.Module):
        def predict_joint_velocity(self, hidden_states, t, encoder_hidden_states, **kw):
            del hidden_states, t, encoder_hidden_states, kw
            return init_v - target_v, init_a - target_a

    sampler = JointAVSampler(
        _OracleVideo(),
        nn.Module(),
        JointAVSamplerConfig(
            num_steps=1, video_guidance_scale=1.0, audio_guidance_scale=1.0,
            bridge_location="wan_blocks",
        ),
    )
    gen = torch.Generator().manual_seed(123)
    v_out, a_out = sampler.sample(
        video_shape=tuple(target_v.shape),
        audio_shape=tuple(target_a.shape),
        video_cond=torch.zeros(1, 4, 16),
        audio_cond=torch.zeros(1, 32),
        generator=gen,
    )
    assert torch.allclose(v_out, target_v, atol=1e-5)
    assert torch.allclose(a_out, target_a, atol=1e-5)


def test_joint_sampler_t2va_i2va_v2a_cfg_and_audio_denorm():
    torch.manual_seed(1)
    audio = AudioDiT(
        dim=32, layers=4, heads=4, video_dim=4, bridge_every=2, latent_dim=16,
        zero_init_bridge=True, adaln_zero=True, use_time_mlp=True, text_dim=24,
    )
    video = StubVideoBackbone()
    sampler = JointAVSampler(
        video, audio,
        JointAVSamplerConfig(
            num_steps=3,
            video_guidance_scale=3.0,
            audio_guidance_scale=2.5,
            bridge_location="latent_pre_backbone",
            i2va_expand_timesteps=False,
        ),
    )
    v_cond = torch.randn(1, 5, 24)
    a_cond = torch.randn(1, 32)
    mask = torch.ones(1, 5)

    # T2VA with CFG + audio denormalization
    stats = AudioLatentStats(mean=torch.full((16,), 2.0), std=torch.full((16,), 3.0))
    v_out, a_out = sampler.sample(
        video_shape=(1, 4, 2, 2, 2),
        audio_shape=(1, 6, 16),
        video_cond=v_cond,
        audio_cond=a_cond,
        audio_text_tokens=v_cond,
        audio_text_mask=mask,
        task="t2va",
        audio_stats=stats,
        generator=torch.Generator().manual_seed(10),
    )
    assert v_out.shape == (1, 4, 2, 2, 2) and torch.isfinite(v_out).all()
    assert a_out.shape == (1, 6, 16) and torch.isfinite(a_out).all()

    # I2VA keeps first frame exactly intact
    first_frame = torch.randn(1, 4, 1, 2, 2)
    v_i2v, a_i2v = sampler.sample(
        video_shape=(1, 4, 3, 2, 2),
        audio_shape=(1, 6, 16),
        video_cond=v_cond,
        audio_cond=a_cond,
        task="i2va",
        first_frame=first_frame,
        generator=torch.Generator().manual_seed(11),
    )
    assert torch.equal(v_i2v[:, :, :1], first_frame)
    assert torch.isfinite(a_i2v).all()

    # V2A returns clean_video unchanged
    clean_video = torch.randn(1, 4, 2, 2, 2)
    v_v2a, a_v2a = sampler.sample(
        video_shape=tuple(clean_video.shape),
        audio_shape=(1, 6, 16),
        video_cond=v_cond,
        audio_cond=a_cond,
        task="v2a",
        clean_video=clean_video,
        generator=torch.Generator().manual_seed(12),
    )
    assert torch.equal(v_v2a, clean_video)
    assert torch.isfinite(a_v2a).all()
