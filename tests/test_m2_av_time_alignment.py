# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the MAGI-2-style shared A/V timeline.

MAGI-2 Preview (Sand.ai, Apache-2.0 inference code, same Wan2.2 TI2V-5B video
VAE as Theama) puts video latent ``j`` at ``t = j`` and audio latent ``i`` of
``La`` at ``t = i * (Tv - 1) / (La - 1)``, then rotates q/k by that shared
``t``; it also RMS-normalises q/k per modality. Before this change Theama's
bridges and audio self-attention carried no positional signal at all, so the
audio stream could not tell which video frame it attended to. These tests pin:

- the timeline helpers (endpoint alignment, causal VAE frame count, grids);
- ``mha_attend`` reproduces ``nn.MultiheadAttention`` exactly when unused,
  and RoPE makes attention depend on relative time only;
- default-off flags keep the previous model bit-identical;
- ``time_rope`` makes the bridge time-aware and fails closed without positions;
- ``qk_norm`` makes attention weights invariant to the key input scale;
- end-to-end plumbing through the trainer (latent path), the Wan block hooks
  (post-patchify grid), LoRA, YAML kwargs and the real-weight smoke CLI.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.model.audio_dit import AudioDiT, CrossModalBridge, mha_attend
from theama.model.lora import inject_lora_into_audio_dit, lora_parameters
from theama.model.rope3d import (
    audio_time_map,
    audio_token_time_positions,
    causal_vae_latent_frames,
    rope_1d,
    video_token_time_positions,
)
from theama.model.wan_adapter import (
    WanAdapterSpec,
    WanVideoAdapter,
    shared_av_time_positions,
)
from theama.train.joint_av_runner import audio_dit_kwargs
from theama.train.real_weight_smoke import run_wan_smoke
from theama.train.train_joint_av import JointAVTrainer

LATENT_CHANNELS = 8
INNER_DIM = 16
TEXT_DIM = 12
AUDIO_DIM = 32
AUDIO_LATENT_DIM = 16


# ---- timeline helpers ----------------------------------------------------------


def test_causal_vae_latent_frames_matches_wan_and_magi2_preview():
    assert causal_vae_latent_frames(121, 4) == 31  # TI2V-5B 5 s @ 24 fps
    assert causal_vae_latent_frames(1, 4) == 1
    assert causal_vae_latent_frames(250, 8) == 32  # MAGI-2 Preview 10 s @ 25 fps, stride 8
    with pytest.raises(ValueError):
        causal_vae_latent_frames(0, 4)


def test_audio_positions_are_endpoint_aligned_onto_video_axis():
    a_pos = audio_token_time_positions(31, 434)
    assert a_pos.shape == (434,)
    assert a_pos[0] == 0 and math.isclose(float(a_pos[-1]), 30.0, rel_tol=1e-6)
    assert torch.all(a_pos[1:] > a_pos[:-1])
    assert torch.equal(a_pos, audio_time_map(31, 434))
    # MAGI-2 Preview's own numbers: 250 audio tokens over 32 video latents
    magi = audio_token_time_positions(32, 250)
    assert math.isclose(float(magi[-1]), 31.0, rel_tol=1e-6)
    # degenerate grids collapse to t = 0 instead of inventing a timeline
    assert torch.equal(audio_token_time_positions(1, 5), torch.zeros(5))
    assert torch.equal(audio_token_time_positions(7, 1), torch.zeros(1))


def test_video_token_positions_follow_flattened_fhw_order():
    pos = video_token_time_positions(3, 2, 2)
    assert pos.tolist() == [0.0] * 4 + [1.0] * 4 + [2.0] * 4
    v_pos, a_pos = shared_av_time_positions((3, 2, 2), 9)
    assert torch.equal(v_pos, pos)
    assert a_pos[0] == 0 and a_pos[-1] == 2


def test_rope_1d_shape_and_validation():
    assert rope_1d(torch.arange(5.0), 8).shape == (5, 4)
    with pytest.raises(ValueError):
        rope_1d(torch.arange(5.0), 7)


# ---- attention primitive -------------------------------------------------------


@pytest.mark.parametrize("kdim", [None, 12])
def test_mha_attend_reproduces_multihead_attention_when_unused(kdim):
    torch.manual_seed(0)
    mha = torch.nn.MultiheadAttention(32, 4, kdim=kdim, vdim=kdim, batch_first=True).eval()
    q = torch.randn(2, 5, 32)
    kv = torch.randn(2, 7, kdim or 32)
    expected = mha(q, kv, kv)[0]
    assert torch.allclose(mha_attend(mha, q, kv, kv), expected, atol=1e-6)
    # zero positions are the identity rotation
    zero_q, zero_k = torch.zeros(5), torch.zeros(7)
    assert torch.allclose(
        mha_attend(mha, q, kv, kv, q_pos=zero_q, k_pos=zero_k), expected, atol=1e-6
    )


def test_time_rope_depends_on_relative_time_only():
    torch.manual_seed(1)
    mha = torch.nn.MultiheadAttention(32, 4, kdim=16, vdim=16, batch_first=True).eval()
    q, kv = torch.randn(1, 6, 32), torch.randn(1, 9, 16)
    q_pos, k_pos = torch.linspace(0, 4, 6), torch.arange(9.0) / 2
    base = mha_attend(mha, q, kv, kv, q_pos=q_pos, k_pos=k_pos)
    shifted = mha_attend(mha, q, kv, kv, q_pos=q_pos + 3.5, k_pos=k_pos + 3.5)
    assert torch.allclose(base, shifted, atol=1e-5)
    moved = mha_attend(mha, q, kv, kv, q_pos=q_pos, k_pos=k_pos + 3.5)
    assert not torch.allclose(base, moved, atol=1e-4)
    with pytest.raises(ValueError, match="both q_pos and k_pos"):
        mha_attend(mha, q, kv, kv, q_pos=q_pos)
    with pytest.raises(ValueError, match="do not match"):
        mha_attend(mha, q, kv, kv, q_pos=q_pos, k_pos=k_pos[:4])


def test_odd_head_dim_uses_partial_rotation():
    # latent-grid a2v: 48 TI2V-5B channels / 16 heads = head dim 3
    torch.manual_seed(2)
    mha = torch.nn.MultiheadAttention(48, 16, kdim=32, vdim=32, batch_first=True).eval()
    q, kv = torch.randn(1, 4, 48), torch.randn(1, 6, 32)
    a = mha_attend(mha, q, kv, kv, q_pos=torch.arange(4.0), k_pos=torch.arange(6.0))
    b = mha_attend(mha, q, kv, kv, q_pos=torch.arange(4.0), k_pos=torch.arange(6.0) + 2)
    assert torch.isfinite(a).all() and not torch.allclose(a, b, atol=1e-5)


# ---- bridge --------------------------------------------------------------------


def _bridge(**kw) -> CrossModalBridge:
    torch.manual_seed(3)
    return CrossModalBridge(INNER_DIM, AUDIO_DIM, heads=4, **kw).eval()


def test_default_bridge_is_unchanged_and_time_blind():
    plain = _bridge()
    assert not plain.uses_custom_attention
    assert not any("q_norm" in key or "k_norm" in key for key in plain.state_dict())
    v, a = torch.randn(1, 12, INNER_DIM), torch.randn(1, 9, AUDIO_DIM)
    out_v, out_a = plain(v, a)
    # positions are ignored when time_rope is off
    pos_v, pos_a = shared_av_time_positions((3, 2, 2), 9)
    again_v, again_a = plain(v, a, pos_v, pos_a)
    assert torch.equal(out_v, again_v) and torch.equal(out_a, again_a)
    # the gap MAGI-2 closes: shuffling video frames does not change the audio update
    perm = torch.randperm(12)
    _, shuffled_a = plain(v[:, perm], a)
    assert torch.allclose(out_a, shuffled_a, atol=1e-5)


def test_time_rope_bridge_is_time_aware_and_fails_closed():
    bridge = _bridge(time_rope=True)
    v, a = torch.randn(1, 12, INNER_DIM), torch.randn(1, 9, AUDIO_DIM)
    v_pos, a_pos = shared_av_time_positions((3, 2, 2), 9)
    _, out_a = bridge(v, a, v_pos, a_pos)
    # reverse the frame order (tokens move, their time stamps stay)
    frames = v.view(1, 3, 4, INNER_DIM).flip(1).reshape(1, 12, INNER_DIM)
    _, flipped_a = bridge(frames, a, v_pos, a_pos)
    assert not torch.allclose(out_a, flipped_a, atol=1e-4)
    with pytest.raises(ValueError, match="needs v_pos and a_pos"):
        bridge(v, a)


def test_qk_norm_makes_attention_invariant_to_key_scale():
    # issue #4: Wan block hidden states arrive ~40x VAE-latent scale. With
    # per-modality QK RMSNorm the attention weights cannot blow up with it.
    bridge = _bridge(qk_norm=True)
    with torch.no_grad():
        bridge.v2a.in_proj_bias.zero_()
    a = torch.randn(1, 9, AUDIO_DIM)
    keys, values = torch.randn(1, 12, INNER_DIM), torch.randn(1, 12, INNER_DIM)
    norms = {"q_norm": bridge.v2a_q_norm, "k_norm": bridge.v2a_k_norm}
    base = mha_attend(bridge.v2a, a, keys, values, **norms)
    scaled = mha_attend(bridge.v2a, a, 40.0 * keys, values, **norms)
    assert torch.allclose(base, scaled, atol=1e-4)
    raw = mha_attend(bridge.v2a, a, 40.0 * keys, values)
    assert not torch.allclose(mha_attend(bridge.v2a, a, keys, values), raw, atol=1e-3)


# ---- end-to-end plumbing ---------------------------------------------------------


def _audio(video_dim: int, **kw) -> AudioDiT:
    return AudioDiT(dim=AUDIO_DIM, layers=2, heads=4, video_dim=video_dim, bridge_every=1,
                    latent_dim=AUDIO_LATENT_DIM, **kw)


class _LatentWan(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.25))

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_hidden_states_image=None, return_dict=True):
        tv = timestep.to(hidden_states.dtype)[:, None, None, None, None] / 1000.0
        return (hidden_states * self.gain + tv,)


class _PatchedWanBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, tokens):
        return tokens * self.gain


class _PatchedWan(torch.nn.Module):
    """Fake Wan with a (1, 2, 2) patch embedding, so the token grid != latent grid."""

    def __init__(self):
        super().__init__()
        self.patch_embedding = torch.nn.Conv3d(
            LATENT_CHANNELS, INNER_DIM, kernel_size=(1, 2, 2), stride=(1, 2, 2)
        )
        self.blocks = torch.nn.ModuleList(_PatchedWanBlock() for _ in range(4))
        self.proj_out = torch.nn.Linear(INNER_DIM, LATENT_CHANNELS)
        self.gradient_checkpointing = False
        self.token_counts = []

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_hidden_states_image=None, return_dict=True):
        tokens = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        self.token_counts.append(tokens.shape[1])
        for block in self.blocks:
            tokens = block(tokens)
        shift = self.proj_out(tokens).mean(dim=1)[:, :, None, None, None]
        return (hidden_states + shift,)


def _spec(name: str) -> WanAdapterSpec:
    return WanAdapterSpec(name, f"example/{name}", latent_channels=LATENT_CHANNELS,
                          text_dim=TEXT_DIM)


def _batch(frames: int, height: int, width: int, audio_t: int = 11) -> dict:
    return {
        "audio_latent": torch.randn(1, audio_t, AUDIO_LATENT_DIM),
        "video_tokens": torch.randn(1, LATENT_CHANNELS, frames, height, width),
        "cond": torch.randn(1, AUDIO_DIM),
        "video_cond": torch.randn(1, 3, TEXT_DIM),
    }


def test_latent_path_trains_with_time_rope_and_qk_norm():
    torch.manual_seed(4)
    audio = _audio(LATENT_CHANNELS, time_rope=True, qk_norm=True)
    trainer = JointAVTrainer(WanVideoAdapter(_LatentWan(), _spec("tiny-latent")), audio,
                             {"phase": "bridge", "lr": 0.01})
    before = [p.detach().clone() for p in audio.bridges.parameters()]
    metrics = trainer.train_step(_batch(3, 2, 2))
    assert all(math.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, audio.bridges.parameters()))
    flat = JointAVTrainer(WanVideoAdapter(_LatentWan(), _spec("tiny-flat")),
                          _audio(LATENT_CHANNELS, time_rope=True), {"phase": "bridge"})
    with pytest.raises(ValueError, match="time_rope needs Wan latents"):
        flat.train_step({**_batch(3, 2, 2), "video_tokens": torch.randn(1, 12, LATENT_CHANNELS)})


def test_wan_blocks_path_uses_post_patchify_grid_and_lora():
    torch.manual_seed(5)
    wan = _PatchedWan()
    video = WanVideoAdapter(wan, _spec("tiny-patched"))
    assert video.token_grid((1, LATENT_CHANNELS, 3, 4, 4)) == (3, 2, 2)
    with pytest.raises(ValueError, match="not divisible"):
        video.token_grid((1, LATENT_CHANNELS, 3, 3, 4))
    audio = _audio(INNER_DIM, norm_video_kv=True, time_rope=True, qk_norm=True)
    trainer = JointAVTrainer(
        video, audio,
        {"phase": "bridge", "bridge_location": "wan_blocks", "lr": 0.01,
         "bridge_lora_rank": 2, "bridge_lora_alpha": 4},
    )
    assert lora_parameters(audio.bridges)
    metrics = trainer.train_step(_batch(3, 4, 4))
    assert all(math.isfinite(v) for v in metrics.values())
    assert wan.token_counts == [12]  # 3 x (4/2) x (4/2) patch tokens, positions matched
    assert all(not hook for block in wan.blocks for hook in block._forward_hooks.values())


def test_lora_injection_keeps_time_rope_bridge_output_at_init():
    torch.manual_seed(6)
    audio = _audio(INNER_DIM, time_rope=True).eval()
    v, a = torch.randn(1, 12, INNER_DIM), torch.randn(1, 9, AUDIO_LATENT_DIM)
    cond = torch.randn(1, AUDIO_DIM)
    v_pos, a_pos = shared_av_time_positions((3, 2, 2), 9)
    before = audio(a, v, cond, v_pos, a_pos)
    inject_lora_into_audio_dit(audio, rank=2, alpha=4)
    after = audio(a, v, cond, v_pos, a_pos)
    assert torch.allclose(before[0], after[0], atol=1e-6)
    assert torch.allclose(before[1], after[1], atol=1e-6)


def test_yaml_kwargs_and_smoke_cli_expose_the_flags():
    kwargs = audio_dit_kwargs({
        "dim": 64, "layers": 2, "heads": 4, "video_dim": 16, "bridge_every": 1,
        "latent_dim": 8, "time_rope": True, "qk_norm": True,
    })
    assert kwargs["time_rope"] is True and kwargs["qk_norm"] is True
    assert AudioDiT(**kwargs).bridges[0].uses_custom_attention

    report = run_wan_smoke(
        WanVideoAdapter(_LatentWan(), _spec("tiny-smoke")),
        device="cpu", dtype=torch.float32, audio_latent_dim=16, audio_dim=32,
        audio_frames=5, text_length=3, latent_frames=2, learning_rate=0.01,
        bridge_time_rope=True, bridge_qk_norm=True,
    )
    assert report["bridge_time_rope"] is True and report["bridge_qk_norm"] is True
    assert report["updated_bridge_tensors"] > 0

    path = ROOT / "scripts" / "smoke_m2_real_weights.py"
    spec = importlib.util.spec_from_file_location("smoke_m2_real_weights_tr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args(
        ["wan", "--out", "x", "--bridge-time-rope", "--bridge-qk-norm"]
    )
    assert args.bridge_time_rope is True and args.bridge_qk_norm is True
    default = module.build_parser().parse_args(["wan", "--out", "x"])
    assert default.bridge_time_rope is False and default.bridge_qk_norm is False


def test_wan_smoke_is_reproducible_across_variants_for_one_seed():
    # PR #9 GPU A/B: the smoke only seeded its tensor generator, so the
    # trainer's timesteps differed per variant and losses were incomparable.
    def run(**kw):
        torch.manual_seed(1234)  # disturb global RNG; the smoke must reseed
        torch.rand(7)
        return run_wan_smoke(
            WanVideoAdapter(_LatentWan(), _spec("tiny-seed")),
            device="cpu", dtype=torch.float32, audio_latent_dim=16, audio_dim=32,
            audio_frames=5, text_length=3, latent_frames=2, seed=42, **kw,
        )["metrics"]

    base = run()
    assert run() == base
    variant = run(bridge_time_rope=True, bridge_qk_norm=True)
    assert variant["t_audio_mean"] == base["t_audio_mean"]
    assert variant["t_video_mean"] == base["t_video_mean"]
