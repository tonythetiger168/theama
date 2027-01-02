# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for clean-room Apache-2.0 1080p / 2K / 4K in-context regenerate
(src/theama/inference/upscale_4k.py).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from theama.inference.upscale_4k import (
    DEFAULT_STAGES,
    STAGES_1080P,
    TwoStageUpscaler,
    UpscaleStage,
    cosine_tile_weight,
    regenerate_latents,
    resize_video_latents,
    tiled_velocity_predict,
)
from theama.train.joint_av_runner import StubVideoBackbone


def test_stages_1080p_aligned_to_wan_spatial_stride():
    assert len(STAGES_1080P) == 1
    s = STAGES_1080P[0]
    assert s.width == 1920 and s.height == 1088
    assert s.width % 16 == 0 and s.height % 16 == 0
    assert 0.0 < s.denoise_strength < 0.5


def test_resize_video_latents_shape_and_dtype():
    z = torch.randn(1, 16, 3, 4, 6, dtype=torch.bfloat16)
    up = resize_video_latents(z, 8, 12)
    assert up.shape == (1, 16, 3, 8, 12)
    assert up.dtype == torch.bfloat16
    assert torch.isfinite(up).all()


def test_tiled_velocity_predict_exact_on_identity_and_smooth_blending():
    torch.manual_seed(0)
    z = torch.randn(1, 4, 2, 10, 12)
    t = torch.tensor([0.3])
    cond = torch.randn(1, 4, 8)
    w = cosine_tile_weight(6, 6, 2, 2)
    assert w.shape == (1, 1, 1, 6, 6)
    assert float(w.min()) > 0.0 and float(w.max()) <= 1.0

    # A pointwise linear velocity predictor must match full-frame exactly after tile blending
    def pointwise(patch, _t, _c):
        return patch * 0.75 + 1.25

    tiled = tiled_velocity_predict(pointwise, z, t, cond, tile_h=6, tile_w=6, overlap=2)
    full = pointwise(z, t, cond)
    assert torch.allclose(tiled, full, atol=1e-5)


def test_regenerate_latents_exact_one_step_recovery_with_oracle():
    torch.manual_seed(1)
    base = torch.randn(1, 4, 2, 4, 6)
    stage = UpscaleStage("mini1080", 128, 96, denoise_strength=0.30, tiled=False)
    x_up = resize_video_latents(base, 6, 8)

    gen_ref = torch.Generator().manual_seed(99)
    noise = torch.randn(x_up.shape, generator=gen_ref)
    target = x_up * 1.1  # clean refined target

    class _OracleBackbone(nn.Module):
        def predict_velocity(self, x_t, t, cond):
            del x_t, t, cond
            # At x_{t_start} = (1 - s)*x_up + s*noise, 1 step of dt = -s recovers target
            return (noise - x_up) + (x_up - target) / stage.denoise_strength

    out = regenerate_latents(
        _OracleBackbone(),
        base,
        torch.zeros(1, 4, 8),
        stage,
        num_steps=1,
        guidance_scale=1.0,
        spatial_stride=16,
        generator=torch.Generator().manual_seed(99),
    )
    assert out.shape == (1, 4, 2, 6, 8)
    assert torch.allclose(out, target, atol=1e-5)


def test_two_stage_upscaler_runs_1080p_and_tiled_multi_stage():
    torch.manual_seed(2)
    backbone = StubVideoBackbone()
    z = torch.randn(1, 4, 2, 4, 6)
    cond = torch.randn(1, 4, 8)

    # 1-stage 1080p-style mini upscale
    stages = [
        UpscaleStage("regen1080_mini", 128, 96, denoise_strength=0.30, tiled=False),
        UpscaleStage("regen4k_mini", 192, 128, denoise_strength=0.25, tiled=True),
    ]
    out = TwoStageUpscaler(backbone, stages=stages).upscale(
        z, cond,
        num_steps=2,
        guidance_scale=2.0,
        spatial_stride=16,
        tile_size_latents=6,
        tile_overlap_latents=2,
        generator=torch.Generator().manual_seed(5),
    )
    assert out.shape == (1, 4, 2, 8, 12)
    assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="divisible"):
        regenerate_latents(
            backbone, z, cond, UpscaleStage("bad", 1920, 1080, 0.3), spatial_stride=16
        )


def test_commercial_audio_license_whitelist_and_clean_room_compressor():
    from theama.model.audio_codec import (
        ALLOWED_AUDIO_CODEC_LICENSES,
        AudioCodecSpec,
        AudioLatentCompressor,
        DAC_44K,
    )

    assert DAC_44K.license in ALLOWED_AUDIO_CODEC_LICENSES
    # Community-license / non-commercial audio VAEs (e.g. Stable Audio Open) must be rejected
    with pytest.raises(ValueError, match="disallowed license"):
        AudioCodecSpec(
            name="sa_audio_vae",
            repo_id="stabilityai/stable-audio-open-1.0",
            license="Stability Community",
            sample_rate=44100,
            hop_length=2048,
            latent_dim=64,
            n_codebooks=0,
            codebook_size=0,
            stereo_layout="stereo",
        )

    # Clean-room Apache-2.0 AudioLatentCompressor compresses 2048 -> 64 @ 2x temporal stride
    torch.manual_seed(7)
    comp = AudioLatentCompressor(in_dim=64, bottleneck_dim=16, hidden_dim=32, temporal_stride=2)
    x = torch.randn(2, 17, 64, requires_grad=True)  # odd length exercises target_length match
    recon, z = comp(x)
    assert recon.shape == x.shape
    assert z.shape == (2, 8, 16)
    # Bottleneck LayerNorm keeps compressed tokens unit-scale for flow matching
    assert z.mean(dim=-1).abs().max() < 1e-4
    assert (z.std(dim=-1, unbiased=False) - 1.0).abs().max() < 1e-2
    loss = (recon - x).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_upscale_av_keeps_audio_bit_exact():
    torch.manual_seed(8)
    backbone = StubVideoBackbone()
    v = torch.randn(1, 4, 2, 4, 6)
    a = torch.randn(1, 12, 32)
    cond = torch.randn(1, 4, 8)
    stage = [UpscaleStage("mini1080", 128, 96, denoise_strength=0.30, tiled=False)]
    v_up, a_out = TwoStageUpscaler(backbone, stages=stage).upscale_av(
        v, a, cond, num_steps=2, guidance_scale=1.0, spatial_stride=16,
        generator=torch.Generator().manual_seed(3),
    )
    assert v_up.shape == (1, 4, 2, 6, 8)
    assert torch.equal(a_out, a), "video upscale must leave the paired audio track bit-exact"


def test_avatar_1080p_preset_and_crop_to_1080p():
    from theama.avatar.identity import IdentityBank
    from theama.avatar.streaming import StreamConfig, StreamingAvatarSession
    from theama.inference.upscale_4k import crop_to_1080p

    cfg = StreamConfig.preset_1080p()
    assert (cfg.width, cfg.height) == (1280, 720)
    assert (cfg.output_width, cfg.output_height) == (1920, 1088)

    backbone = StubVideoBackbone()
    up = TwoStageUpscaler(
        backbone, stages=[UpscaleStage("mini1080", 128, 96, denoise_strength=0.30)]
    )
    session = StreamingAvatarSession(backbone, IdentityBank(), config=cfg, upscaler=up)
    z = torch.randn(1, 4, 2, 4, 6)
    cond = torch.randn(1, 4, 8)
    out = session.upscale_chunk(
        z, cond, num_steps=2, guidance_scale=1.0, spatial_stride=16,
        generator=torch.Generator().manual_seed(4),
    )
    assert out.shape == (1, 4, 2, 6, 8)

    # Decoded pixel crop: 1920x1088 -> exact 1920x1080 (both THWC and BCFHW layouts)
    thwc = torch.zeros(5, 1088, 1920, 3, dtype=torch.uint8)
    assert crop_to_1080p(thwc).shape == (5, 1080, 1920, 3)
    bcfhw = torch.zeros(1, 3, 5, 1088, 1920)
    assert crop_to_1080p(bcfhw).shape == (1, 3, 5, 1080, 1920)


def test_progressive_1080p_2k_4k_8k_ladder_specs():
    from theama.inference.upscale_4k import (
        STAGES_2K,
        STAGES_4K,
        STAGES_8K,
        stages_for_target,
    )

    assert [s.name for s in stages_for_target("1080p")] == ["regen1080p"]
    assert [s.name for s in stages_for_target("2K")] == ["regen1080p", "regen2k"]
    assert [s.name for s in stages_for_target("4k")] == ["regen1080p", "regen2k", "regen4k"]
    assert [s.name for s in stages_for_target("8K")] == [
        "regen1080p", "regen2k", "regen4k", "regen8k"
    ]
    assert STAGES_2K[-1].width == 2560 and STAGES_2K[-1].height == 1440
    assert STAGES_4K[-1].width == 3840 and STAGES_4K[-1].height == 2160 and STAGES_4K[-1].tiled
    assert STAGES_8K[-1].width == 7680 and STAGES_8K[-1].height == 4320 and STAGES_8K[-1].tiled
    assert STAGES_8K[-1].denoise_strength <= STAGES_4K[-1].denoise_strength
    for stage in STAGES_8K:
        assert stage.width % 16 == 0 and stage.height % 16 == 0

    with pytest.raises(ValueError, match="unknown upscale target"):
        stages_for_target("16k")


def test_upscale_wan_frames_end_to_end_and_tiled_vae():
    import types
    import numpy as np
    from theama.inference.config import MODELS
    from theama.inference.upscale_4k import upscale_wan_frames

    class _FakeVAE(nn.Module):
        def __init__(self, channels: int = 48):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(
                latents_mean=[0.0] * channels, latents_std=[1.0] * channels
            )
            self.tiling_enabled = False
            self.channels = channels

        def enable_tiling(self):
            self.tiling_enabled = True

        def encode(self, video_in: torch.Tensor):
            # (1, 3, T, H, W) -> (1, C, T, H//16, W//16)
            b, _, t, h, w = video_in.shape
            z = torch.zeros(b, self.channels, t, h // 16, w // 16, device=video_in.device)
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mean=z))

        def decode(self, z: torch.Tensor):
            b, _, t, h, w = z.shape
            px = torch.zeros(b, 3, t, h * 16, w * 16, device=z.device)
            return types.SimpleNamespace(sample=px)

    class _FakeWanTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, *, hidden_states, timestep, encoder_hidden_states,
                    encoder_hidden_states_image=None, return_dict=False):
            del timestep, encoder_hidden_states, encoder_hidden_states_image
            out = hidden_states * 0.5
            return (out,) if return_dict is False else out

    class _FakePipe:
        def __init__(self):
            self.vae = _FakeVAE(channels=48)
            self.transformer = _FakeWanTransformer()

        def encode_prompt(self, *, prompt, negative_prompt=None,
                          do_classifier_free_guidance=True, device=None, dtype=None):
            del prompt, negative_prompt, do_classifier_free_guidance
            c = torch.zeros(1, 4, 4096, device=device, dtype=dtype)
            return c, c.clone()

    pipe = _FakePipe()
    spec = MODELS["ti2v-5b"]
    frames = np.zeros((2, 64, 96, 3), dtype=np.uint8)
    mini_8k = [
        UpscaleStage("mini1080", 128, 96, denoise_strength=0.30, tiled=False),
        UpscaleStage("mini8k", 192, 128, denoise_strength=0.20, tiled=True),
    ]
    out = upscale_wan_frames(
        pipe, spec, frames, "taipei night market",
        target="8k", num_steps=2, seed=7,
        tile_size_latents=6, tile_overlap_latents=2, stages=mini_8k,
    )
    assert pipe.vae.tiling_enabled is True, "tiled 4K/8K stage must enable Wan VAE tiling"
    assert out.shape == (2, 128, 192, 3) and out.dtype == np.uint8


def test_pipeline_cli_resolution_8k_and_audio_and_hls_8k_ladder(monkeypatch, tmp_path):
    import sys
    import types
    from theama.inference import pipeline
    from theama.inference.hls import build_ladder
    from theama.model.dit import BackboneConfig, VideoBackbone

    # HLS 8K master includes 4320p AV1 HDR10 at top while 4K remains unchanged
    rungs_8k = build_ladder(7680, 4320, hdr="hdr10")
    assert [r["name"] for r in rungs_8k] == ["4320p", "2160p", "1080p", "720p", "480p"]
    assert rungs_8k[0]["vcodec"] == "av1" and rungs_8k[0]["hdr"] == "hdr10"
    assert all(r["hdr"] is None for r in rungs_8k[1:])

    # Wan CLI wires --resolution 8k -> upscale_wan_frames and --audio -> mux_mp4
    calls = {"upscale": [], "mux": []}
    fake_t2v = types.ModuleType("theama.inference.t2v")
    fake_t2v.load_pipeline = lambda model, offload=True: ("PIPE", None)
    fake_t2v.generate_frames = lambda pipe, spec, prompt, seed=0, num_frames=1: ["f0"]
    fake_t2v.save_frames = lambda frames, d: d
    monkeypatch.setitem(sys.modules, "theama.inference.t2v", fake_t2v)

    def fake_upscale(pipe, spec, frames, prompt, *, target="8k", seed=42, **kw):
        calls["upscale"].append({"pipe": pipe, "model": spec.name, "target": target, "seed": seed})
        return ["f0_8k"]

    import theama.inference.upscale_4k as up_mod
    monkeypatch.setattr(up_mod, "upscale_wan_frames", fake_upscale)
    monkeypatch.setattr(
        pipeline, "mux_mp4",
        lambda d, out, fps=24, audio_wav=None: calls["mux"].append({"out": out, "audio": audio_wav}),
    )
    monkeypatch.setattr(
        pipeline, "probe_mp4",
        lambda out: {"width": 7680, "height": 4320, "duration": 5.0, "fps": 24.0, "audio_codec": "aac"},
    )
    out_mp4 = str(tmp_path / "out_8k.mp4")
    wav = str(tmp_path / "speech.wav")
    monkeypatch.setattr(
        sys, "argv",
        ["pipeline", "--prompt", "night rain", "--out", out_mp4, "--resolution", "8k", "--audio", wav],
    )
    assert pipeline.main() == 0
    assert calls["upscale"] == [{"pipe": "PIPE", "model": "ti2v-5b", "target": "8k", "seed": 42}]
    assert calls["mux"] == [{"out": out_mp4, "audio": wav}]

    # VideoBackbone.generate(..., target_resolution="8k") also delegates to upscale_wan_frames
    bb = VideoBackbone(BackboneConfig(), dev=True)
    fake_pipe = lambda **kw: types.SimpleNamespace(frames=[["f_base"]])
    res = bb.generate(fake_pipe, prompt="test", seed=9, target_resolution="8k")
    assert res == ["f0_8k"]
    assert calls["upscale"][-1]["target"] == "8k"




