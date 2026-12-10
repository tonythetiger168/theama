# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for the M2 audio DiT skeleton (theama.model.audio_dit).

Happy paths live in test_m2.py (shapes, gradients, determinism, floor
schedule), the MAGI-2-style timeline contracts live in
test_m2_av_time_alignment.py (mha_attend reproduction, relative-time RoPE,
fail-closed bridge, qk_norm scale invariance, trainer plumbing), and the
issue #4 norm_video_kv flag lives in test_m2_bridge_video_norm.py. This file
pins the edges none of those cover — all values probed against the real
module first (CPU only, no weights, no network):

- mha_attend guards: attention dropout is refused in training mode
  (NotImplementedError), a non-batch-first module is refused (ValueError),
  and a dropout>0 module in eval still reproduces nn.MultiheadAttention.
- mha_attend odd corners: bias-free modules reproduce exactly; a head dim
  of 1 makes time positions a no-op (nothing to rotate).
- HeadRMSNorm: init equals a manual RMS reduction, dtype is preserved
  through the float32 round-trip, eps actually changes the output.
- qk_norm-only bridges take the custom path yet ignore positions
  (time_rope is what consumes them), gain exactly four HeadRMSNorm
  weights, and never add norms to the audio blocks.
- fail-closed order: with time_rope on, a missing a_pos fails in the
  audio block before the bridge ever sees the call; a missing v_pos only
  fails once the bridge is reached.
- schedule edges: advance_to_bridge rejects out-of-range indexes with the
  exact message; layers < bridge_every yields zero bridges and the video
  tokens pass through as the same object; segments partition the blocks
  exactly once each.
- constructor coercion quirks: truthy ints become bool flags, numeric
  theta becomes float, and a non-numeric theta string fails at __init__.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from theama.model.audio_dit import (  # noqa: E402
    AudioDiT,
    AudioDiTBlock,
    CrossModalBridge,
    HeadRMSNorm,
    mha_attend,
)

DIM, VID_DIM, LATENT = 32, 48, 16


def _dit(**kw) -> AudioDiT:
    args = dict(dim=DIM, layers=2, heads=4, video_dim=VID_DIM, bridge_every=1,
                latent_dim=LATENT)
    args.update(kw)
    return AudioDiT(**args)


# ---- mha_attend guards -------------------------------------------------------


def test_mha_attend_refuses_attention_dropout_in_training():
    mha = torch.nn.MultiheadAttention(32, 4, dropout=0.3, batch_first=True)
    mha.train()
    q = torch.randn(1, 5, 32)
    with pytest.raises(NotImplementedError,
                       match="mha_attend does not implement attention dropout"):
        mha_attend(mha, q, q, q)


def test_mha_attend_dropout_module_in_eval_still_reproduces():
    torch.manual_seed(0)
    mha = torch.nn.MultiheadAttention(32, 4, dropout=0.3, batch_first=True).eval()
    q = torch.randn(1, 5, 32)
    assert torch.allclose(mha_attend(mha, q, q, q), mha(q, q, q)[0], atol=1e-6)


def test_mha_attend_rejects_non_batch_first_module():
    mha = torch.nn.MultiheadAttention(32, 4)  # batch_first defaults to False
    q = torch.randn(1, 5, 32)
    with pytest.raises(ValueError,
                       match="mha_attend expects batch_first=True attention modules"):
        mha_attend(mha, q, q, q)


def test_mha_attend_bias_free_module_reproduces():
    torch.manual_seed(1)
    mha = torch.nn.MultiheadAttention(32, 4, bias=False, batch_first=True).eval()
    assert mha.in_proj_bias is None and mha.out_proj.bias is None
    q, kv = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    assert torch.allclose(mha_attend(mha, q, kv, kv), mha(q, kv, kv)[0], atol=1e-6)


def test_mha_attend_head_dim_one_makes_positions_a_noop():
    torch.manual_seed(2)
    mha = torch.nn.MultiheadAttention(16, 16, batch_first=True).eval()  # head dim 1
    q = torch.randn(1, 6, 16)
    plain = mha_attend(mha, q, q, q)
    timed = mha_attend(mha, q, q, q,
                       q_pos=torch.arange(6.0), k_pos=torch.arange(6.0))
    assert torch.equal(plain, timed)


# ---- HeadRMSNorm -------------------------------------------------------------


def test_head_rmsnorm_init_matches_manual_rms():
    norm = HeadRMSNorm(8)
    assert torch.equal(norm.weight, torch.ones(8))
    x = torch.randn(3, 4, 8)
    manual = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.equal(norm(x), manual.to(x.dtype))


def test_head_rmsnorm_preserves_dtype_and_eps_changes_output():
    norm = HeadRMSNorm(8)
    x_bf16 = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    assert norm(x_bf16).dtype == torch.bfloat16
    x = torch.randn(3, 4, 8)
    assert not torch.allclose(norm(x), HeadRMSNorm(8, eps=1.0)(x))


# ---- qk_norm-only bridge -----------------------------------------------------


def test_qk_norm_only_bridge_uses_custom_path_but_ignores_positions():
    torch.manual_seed(3)
    bridge = CrossModalBridge(VID_DIM, DIM, heads=4, qk_norm=True).eval()
    assert bridge.uses_custom_attention
    v, a = torch.randn(1, 12, VID_DIM), torch.randn(1, 9, DIM)
    out_v, out_a = bridge(v, a)
    again_v, again_a = bridge(v, a, torch.arange(12.0), torch.arange(9.0))
    assert torch.equal(out_v, again_v) and torch.equal(out_a, again_a)


def test_qk_norm_adds_exactly_four_bridge_norms_and_never_touches_blocks():
    bridge = CrossModalBridge(VID_DIM, DIM, heads=4, qk_norm=True)
    keys = sorted(k for k in bridge.state_dict() if "q_norm" in k or "k_norm" in k)
    assert keys == ["a2v_k_norm.weight", "a2v_q_norm.weight",
                    "v2a_k_norm.weight", "v2a_q_norm.weight"]
    dit = _dit(qk_norm=True)
    assert not any("q_norm" in k or "k_norm" in k
                   for k in dit.blocks.state_dict())


# ---- fail-closed order with time_rope -----------------------------------------


def test_block_time_rope_requires_positions_and_ignores_them_when_off():
    torch.manual_seed(4)
    x, cond = torch.randn(1, 5, DIM), torch.randn(1, DIM)
    blk = AudioDiTBlock(DIM, 4, time_rope=True).eval()
    with pytest.raises(ValueError,
                       match="time_rope audio block needs audio time positions"):
        blk(x, cond)
    blk_off = AudioDiTBlock(DIM, 4, time_rope=False).eval()
    assert torch.equal(blk_off(x, cond), blk_off(x, cond, torch.arange(5.0)))


def test_forward_time_rope_missing_a_pos_fails_in_block_before_bridge():
    dit = _dit(time_rope=True).eval()
    a_lat = torch.randn(1, 5, LATENT)
    v_tok = torch.randn(1, 7, VID_DIM)
    cond = torch.randn(1, DIM)
    with pytest.raises(ValueError,
                       match="time_rope audio block needs audio time positions"):
        dit(a_lat, v_tok, cond)
    # v_pos alone is not enough: the block guard fires first, same message
    with pytest.raises(ValueError,
                       match="time_rope audio block needs audio time positions"):
        dit(a_lat, v_tok, cond, v_pos=torch.arange(7.0))
    # a_pos alone passes the blocks and fails at the bridge instead
    with pytest.raises(ValueError, match="time_rope bridge needs v_pos and a_pos"):
        dit(a_lat, v_tok, cond, a_pos=torch.arange(5.0))


def test_bridge_time_rope_rejects_a_single_missing_position():
    bridge = CrossModalBridge(VID_DIM, DIM, heads=4, time_rope=True).eval()
    v, a = torch.randn(1, 7, VID_DIM), torch.randn(1, 5, DIM)
    with pytest.raises(ValueError, match="time_rope bridge needs v_pos and a_pos"):
        bridge(v, a, torch.arange(7.0), None)
    with pytest.raises(ValueError, match="time_rope bridge needs v_pos and a_pos"):
        bridge(v, a, None, torch.arange(5.0))


# ---- schedule edges -----------------------------------------------------------


def test_advance_to_bridge_rejects_out_of_range_indexes():
    dit = _dit(layers=4, bridge_every=2)  # two bridges
    a = dit.start_stream(torch.randn(1, 6, LATENT))
    cond = torch.randn(1, DIM)
    with pytest.raises(IndexError, match="bridge index 2 out of range"):
        dit.advance_to_bridge(a, cond, 2)
    with pytest.raises(IndexError, match="bridge index -1 out of range"):
        dit.advance_to_bridge(a, cond, -1)


def test_zero_bridge_schedule_passes_video_tokens_through():
    dit = _dit(layers=1, bridge_every=3).eval()  # 1 // 3 == 0 bridges
    assert len(dit.bridges) == 0
    a_lat = torch.randn(1, 5, LATENT)
    v_tok = torch.randn(1, 7, VID_DIM)
    eps, v_out = dit(a_lat, v_tok, torch.randn(1, DIM))
    assert v_out is v_tok
    assert eps.shape == a_lat.shape


def test_advance_segments_partition_blocks_exactly_once():
    dit = _dit(layers=5, bridge_every=2)  # bridges consume blocks 0-3, block 4 trails
    calls = []
    for index, block in enumerate(dit.blocks):
        block.register_forward_hook(
            lambda m, inputs, out, index=index: calls.append(index))
    a = dit.start_stream(torch.randn(1, 4, LATENT))
    cond = torch.randn(1, DIM)
    dit.advance_to_bridge(a, cond, 0)
    assert calls == [0, 1]
    dit.advance_to_bridge(a, cond, 1)
    assert calls == [0, 1, 2, 3]
    dit.finish_stream(a, cond)
    assert calls == [0, 1, 2, 3, 4]


# ---- constructor coercion quirks ------------------------------------------------


def test_init_coerces_flag_and_theta_types():
    dit = _dit(time_rope=1, rope_theta=500)
    assert dit.time_rope is True
    assert dit.bridges[0].rope_theta == 500.0
    assert isinstance(dit.bridges[0].rope_theta, float)
    assert _dit(rope_theta="500").bridges[0].rope_theta == 500.0
    with pytest.raises(ValueError, match="could not convert string to float"):
        _dit(rope_theta="abc")


# ---- combined norm_video_kv + time_rope ------------------------------------------


def test_norm_video_kv_with_time_rope_keeps_v2a_scale_invariant():
    torch.manual_seed(5)
    bridge = CrossModalBridge(VID_DIM, DIM, heads=4,
                              norm_video_kv=True, time_rope=True).eval()
    with torch.no_grad():
        bridge.v2a.in_proj_bias.zero_()
    v, a = torch.randn(1, 7, VID_DIM), torch.randn(1, 5, DIM)
    v_pos, a_pos = torch.arange(7.0), torch.arange(5.0)
    base = bridge(v, a, v_pos, a_pos)[1]
    scaled = bridge(40.0 * v, a, v_pos, a_pos)[1]
    assert torch.allclose(base, scaled, atol=1e-4)


# ---- stream endpoints -------------------------------------------------------------


def test_start_and_finish_stream_shapes():
    dit = _dit(dim=64)
    streamed = dit.start_stream(torch.randn(2, 5, LATENT))
    assert streamed.shape == (2, 5, 64)
    assert dit.finish_stream(streamed, torch.randn(2, 64)).shape == (2, 5, LATENT)
