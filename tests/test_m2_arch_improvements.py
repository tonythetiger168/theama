# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for AudioDiT, CrossModalBridge, DAC latent norm, Stage-0
audio_only pretraining, per-token i2va timesteps, and bridge block placement.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from theama.model.audio_codec import (
    AudioLatentStats,
    DAC_44K,
    MockAudioCodec,
    compute_audio_latent_stats,
    decode_stereo,
    denormalize_audio_latents,
    encode_stereo,
    normalize_audio_latents,
)
from theama.model.audio_dit import AudioDiT, AudioDiTBlock, CrossModalBridge
from theama.model.lora import inject_lora_into_audio_dit, lora_parameters
from theama.model.wan_adapter import (
    WanVideoAdapter,
    expand_i2v_timestep,
    get_wan_adapter_spec,
    select_wan_bridge_blocks,
)
from theama.train.joint_av_runner import (
    JointAVRunner,
    RunnerConfig,
    StubVideoBackbone,
    build_cond_pooler,
)
from theama.train.train_joint_av import JointAVTrainer


class _FakeWanTransformer(nn.Module):
    """Minimal Wan-like transformer for CPU tests (supports 1-D and 2-D timesteps)."""

    def __init__(self, channels: int = 48, inner_dim: int = 64, num_blocks: int = 6):
        super().__init__()
        self.patch_embedding = nn.Conv3d(channels, inner_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.blocks = nn.ModuleList(nn.Linear(inner_dim, inner_dim) for _ in range(num_blocks))
        self.unpatch = nn.Linear(inner_dim, channels * 4)
        self.last_timestep: torch.Tensor | None = None

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image=None,
        return_dict: bool = False,
    ):
        del encoder_hidden_states, encoder_hidden_states_image
        self.last_timestep = timestep.detach().clone()
        b, c, f, h, w = hidden_states.shape
        x = self.patch_embedding(hidden_states)  # (B, inner, F, H/2, W/2)
        _, d, f2, h2, w2 = x.shape
        tok = x.permute(0, 2, 3, 4, 1).reshape(b, f2 * h2 * w2, d)
        for blk in self.blocks:
            tok = blk(tok)
        out = self.unpatch(tok).reshape(b, f2, h2, w2, c, 2, 2)
        out = out.permute(0, 4, 1, 2, 5, 3, 6).reshape(b, c, f, h, w)
        return (out,) if return_dict is False else out


# ---- #1: zero-init bridge = exact step-0 identity on frozen Wan --------------


def test_zero_init_bridge_exact_identity_on_video_dense_and_lora():
    torch.manual_seed(0)
    model = AudioDiT(
        dim=64, layers=4, heads=4, video_dim=16, bridge_every=2, latent_dim=32,
        zero_init_bridge=True, norm_audio_kv=True, bridge_inner_dim=64,
    )
    v = torch.randn(2, 12, 16)
    a = torch.randn(2, 10, 32)
    c = torch.randn(2, 64)
    _, v_dense = model(a, v, c)
    assert torch.equal(v_dense, v), "zero_init_bridge must leave video tokens bit-identical at step 0"

    inject_lora_into_audio_dit(model, rank=4, alpha=8)
    _, v_lora = model(a, v, c)
    assert torch.equal(v_lora, v), "zero_init_bridge + LoRA B=0 must remain exact identity at step 0"


def test_zero_init_bridge_wan_blocks_matches_unbridged_wan_and_trains_lora_step1():
    torch.manual_seed(1)
    spec = get_wan_adapter_spec("ti2v-5b")
    wan_tr = _FakeWanTransformer(channels=48, inner_dim=64, num_blocks=6)
    video = WanVideoAdapter(wan_tr, spec)
    audio = AudioDiT(
        dim=32, layers=4, heads=4, video_dim=64, bridge_every=2, latent_dim=16,
        norm_video_kv=True, zero_init_bridge=True, norm_audio_kv=True,
    )
    x_v = torch.randn(1, 48, 2, 4, 4)
    x_a = torch.randn(1, 8, 16)
    t = torch.tensor([0.5])
    text = torch.randn(1, 6, spec.text_dim)
    a_cond = torch.randn(1, 32)

    with torch.no_grad():
        v_pure = video.predict_velocity(x_v, t, text)
        v_joint, _ = video.predict_joint_velocity(
            x_v, t, text, audio_dit=audio, audio_latent=x_a, audio_cond=a_cond
        )
    assert torch.allclose(v_joint, v_pure, atol=1e-6), (
        "wan_blocks with zero_init_bridge must match un-bridged Wan at step 0"
    )

    trainer = JointAVTrainer(
        video, audio,
        {"phase": "bridge", "bridge_lora_rank": 4, "bridge_location": "wan_blocks"},
    )
    before = [p.detach().clone() for p in lora_parameters(audio.bridges)]
    metrics = trainer.train_step({
        "audio_latent": x_a, "video_tokens": x_v, "cond": a_cond, "video_cond": text,
    })
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    # Every lora_b (indices 1, 3, 5, 7) starts at 0 and must receive a non-zero
    # gradient on step 1 (AdamW weight decay also nudges lora_a).
    lora_b_params = lora_parameters(audio.bridges)[1::2]
    assert all(p.detach().abs().max().item() > 0 for p in lora_b_params), (
        "every lora_b tensor must receive non-zero grads on step 1"
    )


# ---- #4 & #6: adaLN-Zero + final adaLN-norm + TimestepEmbedder ---------------


def test_adaln_zero_block_identity_and_zero_out():
    torch.manual_seed(2)
    blk = AudioDiTBlock(dim=32, heads=4, adaln_zero=True)
    x = torch.randn(2, 6, 32)
    cond = torch.randn(2, 32)
    assert torch.equal(blk(x, cond), x), "adaLN-Zero block must be identity at init"

    model = AudioDiT(
        dim=32, layers=4, heads=4, video_dim=16, bridge_every=2, latent_dim=16,
        adaln_zero=True, use_time_mlp=True, zero_init_bridge=True,
    )
    a = torch.randn(2, 8, 16)
    v = torch.randn(2, 6, 16)
    eps, v2 = model(a, v, cond)
    assert torch.equal(eps, torch.zeros_like(eps)), "adaLN-Zero AudioDiT output starts at 0"
    assert torch.equal(v2, v)
    assert model.time_mlp is not None
    assert model.final_norm is not None and model.final_adaln is not None


# ---- #5: token-level text cross-attention + CFG dropout ----------------------


def test_audio_block_text_cross_attention_and_empty_mask_safety():
    torch.manual_seed(3)
    blk = AudioDiTBlock(dim=32, heads=4, text_dim=48, adaln_zero=False)
    x = torch.randn(2, 5, 32)
    cond = torch.randn(2, 32)
    txt1 = torch.randn(2, 7, 48)
    txt2 = torch.randn(2, 7, 48)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]])  # row 1 all-masked

    out1 = blk(x, cond, text_tokens=txt1, text_mask=mask)
    out2 = blk(x, cond, text_tokens=txt2, text_mask=mask)
    assert torch.isfinite(out1).all(), "all-masked row must not produce NaN softmax"
    assert not torch.allclose(out1[0], out2[0]), "text cross-attention must modulate audio"


# ---- #7 & #8: norm_audio_kv and bridge_inner_dim for A14B head_dim=1 ---------


def test_norm_audio_kv_scale_invariance_and_bridge_inner_dim_a14b():
    torch.manual_seed(4)
    # A14B has video_dim=16, heads=16 -> head_dim=1 without bridge_inner_dim!
    bridge = CrossModalBridge(
        video_dim=16, audio_dim=64, heads=16,
        norm_audio_kv=True, qk_norm=True, time_rope=True, bridge_inner_dim=128,
    )
    assert bridge.a2v_q_norm.weight.shape == (8,)  # 128 / 16 = 8 (healthy head_dim)
    v = torch.randn(1, 8, 16)
    a = torch.randn(1, 10, 64)
    v_pos = torch.arange(8, dtype=torch.float32)
    a_pos = torch.linspace(0, 7, 10)

    v_unit, _ = bridge(v, a, v_pos, a_pos)
    v_scaled, _ = bridge(v, a * 50.0, v_pos, a_pos)
    assert torch.allclose(v_unit, v_scaled, rtol=1e-4, atol=1e-5), (
        "norm_audio_kv must make a2v invariant to positive audio residual scaling"
    )


# ---- #2: Stage-0 audio_only pretraining phase & 3-stage runner schedule ------


def test_stage0_audio_only_trains_audio_stream_without_calling_video(tmp_path):
    torch.manual_seed(5)

    class _FailVideo(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def predict_velocity(self, *args, **kwargs):
            raise AssertionError("video backbone must never be called during audio_only phase")

    audio = AudioDiT(
        dim=32, layers=4, heads=4, video_dim=8, bridge_every=2, latent_dim=16,
        zero_init_bridge=True, adaln_zero=True, use_time_mlp=True, text_dim=24,
    )
    build_cond_pooler(audio, text_dim=24)
    trainer = JointAVTrainer(_FailVideo(), audio, {"phase": "audio_only", "cfg_dropout": 0.5})

    bridge_ids = {id(p) for p in audio.bridges.parameters()}
    assert all(not p.requires_grad for p in audio.bridges.parameters())
    assert all(p.requires_grad for p in audio.parameters() if id(p) not in bridge_ids)

    batch = {
        "audio_latent": torch.randn(2, 6, 16),
        "video_tokens": torch.randn(2, 4, 8),
        "cond": torch.randn(2, 32),
        "video_cond": torch.randn(2, 5, 24),
        "text_mask": torch.ones(2, 5),
    }
    metrics = trainer.train_step(batch)
    assert metrics["video_loss"] == 0.0
    assert torch.isfinite(torch.tensor(metrics["audio_loss"]))

    # Full 3-phase runner schedule: audio_only (2 steps) -> bridge (2 steps) -> full (2 steps)
    audio2 = AudioDiT(
        dim=32, layers=4, heads=4, video_dim=4, bridge_every=2, latent_dim=16,
        zero_init_bridge=True, adaln_zero=True, use_time_mlp=True, text_dim=24,
    )
    build_cond_pooler(audio2, text_dim=24)
    trainer2 = JointAVTrainer(
        StubVideoBackbone(), audio2,
        {"phase": "audio_only", "bridge_lora_rank": 4, "cfg_dropout": 0.1},
    )
    batches = [{
        "audio_latent": torch.randn(2, 6, 16),
        "video_tokens": torch.randn(2, 4, 2, 2, 2),
        "video_cond": torch.randn(2, 5, 24),
        "text_mask": torch.ones(2, 5),
    }]
    runner = JointAVRunner(
        trainer2, batches,
        RunnerConfig(
            out_dir=str(tmp_path / "run"),
            max_steps=6, audio_only_steps=2, bridge_steps=4,
            log_every=1, save_every=3,
        ),
    )
    summary = runner.train()
    assert summary["steps_completed"] == 6
    assert summary["final_phase"] == "full"


# ---- #3: DAC audio latent normalization --------------------------------------


def test_audio_latent_stats_roundtrip_and_codec_integration(tmp_path):
    torch.manual_seed(6)
    # Channel-varying means and scales simulating raw DAC continuous latents
    scales = torch.linspace(0.2, 8.0, 16)
    means = torch.linspace(-3.0, 4.0, 16)
    latents = [torch.randn(1, 20, 16) * scales + means for _ in range(5)]

    stats = compute_audio_latent_stats(latents)
    saved = stats.save_json(tmp_path / "audio_stats.json")
    loaded = AudioLatentStats.load_json(saved)
    assert torch.allclose(loaded.mean, stats.mean, atol=1e-5)
    assert torch.allclose(loaded.std, stats.std, atol=1e-5)

    normed = torch.cat([normalize_audio_latents(z, loaded) for z in latents], dim=1)
    assert normed.mean(dim=(0, 1)).abs().max() < 1e-4
    assert (normed.std(dim=(0, 1), unbiased=False) - 1.0).abs().max() < 1e-3

    restored = denormalize_audio_latents(normed[:, :20], loaded)
    assert torch.allclose(restored, latents[0], atol=1e-4)

    # Integration with encode_stereo / decode_stereo
    codec = MockAudioCodec(DAC_44K, seed=0)
    wav = torch.randn(1, 2, DAC_44K.hop_length * 4)
    raw_z = encode_stereo(codec, wav)
    dac_stats = compute_audio_latent_stats([raw_z])
    norm_z = encode_stereo(codec, wav, stats=dac_stats)
    assert torch.allclose(denormalize_audio_latents(norm_z, dac_stats), raw_z, atol=1e-4)
    wav_norm = decode_stereo(codec, norm_z, stats=dac_stats)
    wav_raw = decode_stereo(codec, raw_z)
    assert torch.allclose(wav_norm, wav_raw, atol=1e-4)


# ---- #9 & #11: per-token i2va timestep & exclude_last bridge placement -------


def test_per_token_i2va_timestep_and_exclude_last_bridge_blocks():
    assert select_wan_bridge_blocks(30, 4, exclude_last=False) == [6, 14, 21, 29]
    indices = select_wan_bridge_blocks(30, 4, exclude_last=True)
    assert len(indices) == 4 and indices[-1] < 29

    ts = expand_i2v_timestep(torch.tensor([0.5, 0.25]), (3, 2, 2), scale=1000)
    assert ts.shape == (2, 12)
    assert torch.equal(ts[:, :4], torch.zeros(2, 4, dtype=torch.long))
    assert torch.equal(ts[0, 4:], torch.full((8,), 500, dtype=torch.long))
    assert torch.equal(ts[1, 4:], torch.full((8,), 250, dtype=torch.long))

    spec = get_wan_adapter_spec("ti2v-5b")
    wan_tr = _FakeWanTransformer(channels=48, inner_dim=64, num_blocks=6)
    video = WanVideoAdapter(wan_tr, spec)
    x_v = torch.randn(1, 48, 3, 4, 4)
    text = torch.randn(1, 4, spec.text_dim)
    video.predict_velocity(x_v, torch.tensor([0.4]), text, first_frame_clean=True)
    assert wan_tr.last_timestep is not None
    assert wan_tr.last_timestep.shape == (1, 3 * 2 * 2)
    assert torch.equal(wan_tr.last_timestep[:, :4], torch.zeros(1, 4, dtype=torch.long))
    assert torch.equal(wan_tr.last_timestep[:, 4:], torch.full((1, 8), 400, dtype=torch.long))


def test_physical_time_rope_causal_vae_alignment_and_block_qk_norm():
    from theama.model.rope3d import (
        physical_audio_time_positions,
        physical_video_time_positions,
    )
    from theama.model.wan_adapter import shared_av_time_positions

    # Video causal VAE centers: frame 0 -> 0.0, frame 1 -> 2.5, frame 2 -> 6.5
    v_pos = physical_video_time_positions(3, 2, 2, temporal_stride=4)
    assert v_pos.tolist() == [0.0] * 4 + [2.5] * 4 + [6.5] * 4

    # Audio physical step is identical regardless of clip length (Stage 0 == Stage 1/2)
    a_short = physical_audio_time_positions(50, video_fps=24.0)
    a_long = physical_audio_time_positions(200, video_fps=24.0)
    assert torch.allclose(a_short, a_long[:50], atol=1e-6)
    # 4x sharper step than endpoint-compressed [0, 30]
    v_phys, a_phys = shared_av_time_positions((31, 1, 1), 434, physical_time=True)
    assert float(a_phys[1] - a_phys[0]) > 0.25  # ~0.279 pixel frames/token vs 0.069

    # AudioDiTBlock self-attention qk_norm bounds logits under large input scaling
    torch.manual_seed(9)
    blk = AudioDiTBlock(dim=32, heads=4, time_rope=True, qk_norm=True)
    assert blk.self_q_norm is not None and blk.self_k_norm is not None
    x = torch.randn(2, 8, 32)
    cond = torch.randn(2, 32)
    out = blk(x, cond, pos=a_short[:8])
    assert out.shape == x.shape and torch.isfinite(out).all()

