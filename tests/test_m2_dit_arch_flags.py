# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the opt-in audio DiT architecture flags.

All three upgrades default off and must keep the module graph and state_dict
bit-identical to the pre-flag architecture:

- ``self_qk_norm``: per-head RMSNorm on self-attention q/k (closes the
  self-attention analogue of the issue #4 bridge logit blowup risk class).
- ``adaln_zero``: zero-initialised adaLN modulation — every block starts as
  an exact identity in the residual stream (adaLN-Zero from the DiT line).
- ``swiglu``: SwiGLU MLP with hidden width 8/3·dim (parameter parity with the
  4× GELU MLP).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

from theama.model.audio_dit import AudioDiT, AudioDiTBlock, SwiGLUMLP, mha_attend
from theama.model.wan_adapter import WanAdapterSpec, WanVideoAdapter
from theama.train.joint_av_runner import audio_dit_kwargs
from theama.train.real_weight_smoke import run_wan_smoke

ROOT = Path(__file__).resolve().parents[1]

DIM = 64
HEADS = 4
LATENT = 16
VIDEO_DIM = 12
LAYERS = 2

# Golden parameter count for the tiny default model below (pins the pre-flag
# architecture: any accidental default-on flag changes this number).
GOLDEN_PARAMS = 175520


def _tiny_dit(**kw) -> AudioDiT:
    return AudioDiT(dim=DIM, layers=LAYERS, heads=HEADS, video_dim=VIDEO_DIM,
                    bridge_every=1, latent_dim=LATENT, **kw)


def test_default_graph_matches_pre_flag_architecture():
    block = AudioDiTBlock(DIM, HEADS)
    assert sorted(name for name, _ in block.named_parameters()) == sorted([
        "attn.in_proj_weight", "attn.in_proj_bias",
        "attn.out_proj.weight", "attn.out_proj.bias",
        "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        "adaln.weight", "adaln.bias",
    ])
    assert sum(p.numel() for p in _tiny_dit().parameters()) == GOLDEN_PARAMS
    flagged = _tiny_dit(self_qk_norm=True, adaln_zero=True, swiglu=True)
    keys = {name for name, _ in flagged.named_parameters()}
    assert "blocks.0.q_norm.weight" in keys
    assert "blocks.0.k_norm.weight" in keys
    assert "blocks.0.mlp.w12.weight" in keys
    assert "blocks.0.mlp.w3.weight" in keys


def test_self_qk_norm_params_grad_and_scale_invariance():
    torch.manual_seed(2)
    block = AudioDiTBlock(DIM, HEADS, qk_norm=True)
    x = torch.randn(1, 9, DIM)
    cond = torch.randn(1, DIM)
    out = block(x, cond)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert block.q_norm.weight.grad is not None
    assert block.k_norm.weight.grad is not None
    assert block.q_norm.weight.grad.abs().sum() > 0

    # same scale-invariance contract as the bridge qk_norm (issue #4 class)
    query = torch.randn(1, 9, DIM)
    keys, values = torch.randn(1, 9, DIM), torch.randn(1, 9, DIM)
    norms = {"q_norm": block.q_norm, "k_norm": block.k_norm}
    base = mha_attend(block.attn, query, keys, values, **norms)
    scaled = mha_attend(block.attn, query, 40.0 * keys, values, **norms)
    assert torch.allclose(base, scaled, atol=1e-4)
    raw = mha_attend(block.attn, query, 40.0 * keys, values)
    assert not torch.allclose(mha_attend(block.attn, query, keys, values), raw, atol=1e-3)


def test_self_qk_norm_composes_with_time_rope():
    torch.manual_seed(3)
    block = AudioDiTBlock(DIM, HEADS, qk_norm=True, time_rope=True)
    x = torch.randn(1, 9, DIM)
    cond = torch.randn(1, DIM)
    pos = torch.arange(9, dtype=torch.float32)
    out = block(x, cond, pos)
    assert torch.isfinite(out).all()


def test_adaln_zero_block_is_exact_identity_at_init_and_learns():
    torch.manual_seed(1)
    block = AudioDiTBlock(DIM, HEADS, adaln_zero=True)
    assert block.adaln.weight.abs().sum() == 0
    assert block.adaln.bias.abs().sum() == 0
    x = torch.randn(2, 7, DIM)
    cond = torch.randn(2, DIM)
    assert torch.equal(block(x, cond), x)  # zero gates → exact residual identity
    out = block(x, cond)
    out.sum().backward()
    assert block.adaln.weight.grad is not None
    assert block.adaln.weight.grad.abs().sum() > 0  # gates receive gradient


def test_swiglu_parameter_parity_and_finite_forward():
    torch.manual_seed(0)
    gelu = AudioDiTBlock(DIM, HEADS)
    torch.manual_seed(0)
    glu = AudioDiTBlock(DIM, HEADS, swiglu=True)
    assert isinstance(glu.mlp, SwiGLUMLP)
    n_gelu = sum(p.numel() for p in gelu.mlp.parameters())
    n_glu = sum(p.numel() for p in glu.mlp.parameters())
    assert abs(n_glu - n_gelu) / n_gelu < 0.02  # 8/3·dim ≈ parity (exact iff 3 | dim)
    x = torch.randn(1, 9, DIM)
    cond = torch.randn(1, DIM)
    out = glu(x, cond)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert glu.mlp.w12.weight.grad is not None and glu.mlp.w3.weight.grad is not None


def test_all_flags_end_to_end_forward_backward():
    torch.manual_seed(7)
    dit = _tiny_dit(self_qk_norm=True, adaln_zero=True, swiglu=True)
    a = torch.randn(1, 5, LATENT)
    v = torch.randn(1, 6, VIDEO_DIM)
    cond = torch.randn(1, DIM)
    audio_eps, v_out = dit(a, v, cond)
    assert audio_eps.shape == a.shape and v_out.shape == v.shape
    assert torch.isfinite(audio_eps).all() and torch.isfinite(v_out).all()
    (audio_eps.sum() + v_out.sum()).backward()
    assert dit.blocks[0].q_norm.weight.grad is not None
    assert dit.blocks[0].adaln.weight.grad is not None
    assert dit.blocks[0].mlp.w3.weight.grad is not None


# ---- wiring: YAML kwargs, smoke runner report, CLI -------------------------------


class _LatentWan(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.25))

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_hidden_states_image=None, return_dict=True):
        tv = timestep.to(hidden_states.dtype)[:, None, None, None, None] / 1000.0
        return (hidden_states * self.gain + tv,)


def _spec(name: str) -> WanAdapterSpec:
    return WanAdapterSpec(name, f"example/{name}", latent_channels=VIDEO_DIM, text_dim=32)


def test_yaml_kwargs_and_smoke_cli_expose_the_arch_flags():
    kwargs = audio_dit_kwargs({
        "dim": DIM, "layers": LAYERS, "heads": HEADS, "video_dim": VIDEO_DIM,
        "bridge_every": 1, "latent_dim": LATENT,
        "self_qk_norm": True, "adaln_zero": True, "swiglu": True,
    })
    assert kwargs["self_qk_norm"] is True
    assert kwargs["adaln_zero"] is True
    assert kwargs["swiglu"] is True
    defaults = audio_dit_kwargs({
        "dim": DIM, "layers": LAYERS, "heads": HEADS, "video_dim": VIDEO_DIM,
        "bridge_every": 1, "latent_dim": LATENT,
    })
    assert defaults["self_qk_norm"] is False
    assert defaults["adaln_zero"] is False
    assert defaults["swiglu"] is False

    report = run_wan_smoke(
        WanVideoAdapter(_LatentWan(), _spec("tiny-arch")),
        device="cpu", dtype=torch.float32, audio_latent_dim=LATENT, audio_dim=DIM,
        audio_frames=5, text_length=3, latent_frames=2, learning_rate=0.01,
        self_qk_norm=True, adaln_zero=True, swiglu=True,
    )
    assert report["self_qk_norm"] is True
    assert report["adaln_zero"] is True
    assert report["swiglu"] is True
    assert report["updated_bridge_tensors"] > 0
    assert all(math.isfinite(v) for v in report["metrics"].values())

    path = ROOT / "scripts" / "smoke_m2_real_weights.py"
    spec = importlib.util.spec_from_file_location("smoke_m2_real_weights_arch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args(
        ["wan", "--out", "x", "--self-qk-norm", "--adaln-zero", "--swiglu"]
    )
    assert args.self_qk_norm is True and args.adaln_zero is True and args.swiglu is True
    default = module.build_parser().parse_args(["wan", "--out", "x"])
    assert default.self_qk_norm is False
    assert default.adaln_zero is False
    assert default.swiglu is False
