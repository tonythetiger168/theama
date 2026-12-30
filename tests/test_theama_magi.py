# SPDX-License-Identifier: Apache-2.0
"""Theama-MAGI: single-stream A/V MoE model, Muon optimizer, trainer, CLI."""

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from theama.model.magi_moe import MultiHeadMoE
from theama.model.theama_magi import (
    AUDIO,
    MODALITIES,
    REF,
    TEXT,
    VIDEO,
    TheamaMagi,
    build_coords,
    rope_3axis,
)
from theama.train.muon import MuonAdamW, newton_schulz, split_param_groups
from theama.train.train_theama_magi import (
    UPSCALE_TASK,
    TheamaMagiTrainer,
    _masked_mse,
    normalize_task_mix,
    sample_euler,
)

ROOT = Path(__file__).resolve().parents[1]

TINY = dict(
    dim=64, layers=4, heads=4, dense_boundary=1, ffn_hidden=128, moe_heads=4,
    moe_head_dim=16, moe_experts=8, moe_top_k=2, moe_hidden=32, video_channels=8,
    audio_channels=12, text_dim=24, time_embed_dim=32,
)


def _batch(b=2, f=3, ta=10, lt=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "video_tokens": torch.randn(b, 8, f, 4, 4, generator=g),
        "audio_latent": torch.randn(b, ta, 12, generator=g),
        "video_cond": torch.randn(b, lt, 24, generator=g),
        "text_mask": torch.tensor([[True] * lt] + [[True] * (lt // 2) + [False] * (lt - lt // 2)] * (b - 1)),
    }


def _open_heads(model):
    """Output heads are zero-initialised; open them so outputs depend on inputs."""
    for head in (model.video_out, model.audio_out):
        torch.nn.init.normal_(head.weight, std=0.1)
    torch.nn.init.normal_(model.time_mod[-1].weight, std=0.02)


# ---- MoE ----------------------------------------------------------------------


def test_moe_sparse_path_matches_dense_oracle():
    torch.manual_seed(0)
    moe = MultiHeadMoE(32, heads=4, head_dim=8, experts=6, top_k=2, hidden=16)
    x = torch.randn(3, 7, 32)
    torch.testing.assert_close(moe(x), moe.forward_dense_reference(x), atol=1e-5, rtol=1e-4)


def test_moe_gradients_reach_router_and_experts():
    torch.manual_seed(0)
    moe = MultiHeadMoE(32, heads=2, head_dim=8, experts=4, top_k=2, hidden=16)
    moe(torch.randn(5, 32)).sum().backward()
    for p in (moe.router, moe.w_gate_up, moe.w_down, moe.w_in.weight, moe.w_out.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_moe_gates_normalised_and_bias_only_changes_selection():
    torch.manual_seed(0)
    moe = MultiHeadMoE(16, heads=2, head_dim=8, experts=4, top_k=2, hidden=8)
    h = torch.randn(10, 2, 8)
    _, gates = moe.route(h)
    torch.testing.assert_close(gates.sum(-1), torch.ones(10, 2))
    moe.expert_bias[:, 3] = 100.0  # force expert 3 into every top-k
    idx2, _ = moe.route(h)
    assert (idx2 == 3).any(-1).all()


def test_moe_aux_free_bias_update_moves_toward_balance():
    moe = MultiHeadMoE(16, heads=1, head_dim=8, experts=4, top_k=1, hidden=8,
                       bias_update_rate=0.1)
    moe.load_counts.copy_(torch.tensor([[10.0, 0.0, 2.0, 0.0]]))
    stats = moe.update_bias()
    assert moe.expert_bias[0, 0] < 0 < moe.expert_bias[0, 1]
    assert moe.load_counts.sum() == 0
    assert stats["moe_dead_frac"] == pytest.approx(0.5)


def test_moe_training_counts_loads():
    moe = MultiHeadMoE(16, heads=2, head_dim=8, experts=4, top_k=2, hidden=8).train()
    moe(torch.randn(5, 16))
    assert moe.load_counts.sum() == 5 * 2 * 2


def test_magi2_reference_size_matches_published_scale():
    """Our layout at MAGI-2's published dims lands near 114B total / 6B active."""
    ref = dict(dim=3072, layers=40, heads=24, dense_boundary=2, ffn_hidden=12288,
               moe_heads=12, moe_head_dim=256, moe_experts=256, moe_top_k=6, moe_hidden=1280)
    with torch.device("meta"):
        r = TheamaMagi(ref).param_report()
    assert r["moe_layers"] == 36 and r["dense_layers"] == 4
    assert 100e9 < r["total_params"] < 120e9
    assert 4.5e9 < r["active_params_per_token"] < 7e9


# ---- coordinates --------------------------------------------------------------


def test_coords_layout_text_negative_audio_endpoint_aligned():
    coords, mod = build_coords(3, (4, 2, 2), 9)
    assert mod.tolist() == [TEXT] * 3 + [VIDEO] * 16 + [AUDIO] * 9
    assert coords[:3, 0].tolist() == [-3.0, -2.0, -1.0]
    video_t = coords[3:19, 0]
    audio_t = coords[19:, 0]
    assert video_t.min() == 0 and video_t.max() == 3
    assert audio_t[0] == 0 and audio_t[-1] == pytest.approx(3.0)
    # h/w are centred, t is not.
    assert coords[3:19, 1].mean() == pytest.approx(0.0)


def test_rope_3axis_shape_and_validation():
    coords, _ = build_coords(2, (2, 2, 2), 3)
    assert rope_3axis(coords, 16).shape == (coords.shape[0], 8)
    with pytest.raises(ValueError):
        rope_3axis(coords, 12)


# ---- model --------------------------------------------------------------------


def test_forward_shapes_and_zero_init_output():
    model = TheamaMagi(TINY)
    b = _batch()
    v, a = model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"],
                 torch.rand(2), torch.rand(2))
    assert v.shape == b["video_tokens"].shape and a.shape == b["audio_latent"].shape
    assert v.abs().max() == 0 and a.abs().max() == 0


def test_padded_text_tokens_are_ignored():
    torch.manual_seed(0)
    model = TheamaMagi(TINY).eval()
    _open_heads(model)
    b = _batch()
    t = torch.full((2,), 0.5)
    v1, a1 = model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
    text2 = b["video_cond"].clone()
    text2[~b["text_mask"]] = 123.0
    v2, a2 = model(b["video_tokens"], b["audio_latent"], text2, b["text_mask"], t, t)
    torch.testing.assert_close(v1, v2)
    torch.testing.assert_close(a1, a2)


def test_audio_output_depends_on_video_frame_order():
    """Unlike the pre-PR#9 bridge, the shared timeline makes A/V order-aware."""
    torch.manual_seed(0)
    model = TheamaMagi(TINY).eval()
    _open_heads(model)
    b = _batch(b=1, f=4)
    t = torch.full((1,), 0.5)
    _, a1 = model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
    shuffled = b["video_tokens"][:, :, [2, 0, 3, 1]]
    _, a2 = model(shuffled, b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
    assert (a1 - a2).abs().max() > 1e-4


def test_per_frame_video_time_accepted():
    model = TheamaMagi(TINY)
    b = _batch(f=3)
    tv = torch.tensor([[0.0, 0.5, 0.5], [0.0, 0.3, 0.3]])
    v, _ = model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"],
                 tv, torch.rand(2))
    assert v.shape == b["video_tokens"].shape
    with pytest.raises(ValueError):
        model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"],
              torch.rand(2, 5), torch.rand(2))


def test_per_modality_qk_norm_has_one_scale_per_modality():
    model = TheamaMagi(TINY)
    assert len(model.blocks[0].q_norm.norms) == len(MODALITIES) == 4


def test_patchify_roundtrip():
    model = TheamaMagi(TINY)
    x = torch.randn(2, 8, 3, 4, 6)
    tok, grid = model.patchify(x)
    assert grid == (3, 2, 3)
    torch.testing.assert_close(model.unpatchify(tok, grid), x)


# ---- Muon ---------------------------------------------------------------------


def test_newton_schulz_orthogonalises_batched_and_tall():
    g = torch.randn(3, 5, 16, 8)
    o = newton_schulz(g)
    assert o.shape == g.shape
    s = torch.linalg.svdvals(o.reshape(-1, 16, 8))
    assert s.min() > 0.5 and s.max() < 1.5


def test_param_split_routes_experts_to_muon_and_adapters_to_adam():
    model = TheamaMagi(TINY)
    _, _, muon, adam = split_param_groups(model.named_parameters())
    assert any(n.endswith("ffn.w_gate_up") for n in muon)
    assert any(n.endswith("ffn.router") for n in muon)
    assert any(n.startswith("video_in.") for n in adam)
    assert all(p.ndim >= 2 for n, p in model.named_parameters() if n in set(muon))
    assert "modality_embed" in adam


def test_muon_step_changes_matrix_params():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 2))
    opt = MuonAdamW(model, lr=1e-2)
    before = model[0].weight.detach().clone()
    model(torch.randn(4, 8)).sum().backward()
    opt.step()
    assert not torch.equal(before, model[0].weight)


# ---- trainer --------------------------------------------------------------------


def test_task_mix_validation():
    assert sum(normalize_task_mix(None).values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalize_task_mix({"t2v": 1.0})
    with pytest.raises(ValueError):
        normalize_task_mix({"t2va": 0.0})


def test_masked_mse_ignores_clean_tokens():
    pred = torch.zeros(1, 1, 2, 1, 1)
    target = torch.tensor([100.0, 1.0]).view(1, 1, 2, 1, 1)
    mask = torch.tensor([0.0, 1.0]).view(1, 1, 2, 1, 1)
    assert _masked_mse(pred, target, mask, None) == pytest.approx(1.0)


@pytest.mark.parametrize("task,zero", [("v2a", "loss_video"), ("a2v", "loss_audio")])
def test_conditioning_modality_gets_no_loss(task, zero):
    torch.manual_seed(0)
    tr = TheamaMagiTrainer(TheamaMagi(TINY), {"cfg_dropout": 0.0})
    out = tr.train_step(_batch(), task=task)
    assert out[zero] == 0.0 and out["loss"] > 0


def test_trainer_overfits_one_batch_and_balances():
    torch.manual_seed(0)
    tr = TheamaMagiTrainer(TheamaMagi(TINY), {"lr": 3e-3, "cfg_dropout": 0.0})
    b = _batch()
    torch.manual_seed(1)
    first = [tr.train_step(b, task="t2va")["loss"] for _ in range(3)]
    for _ in range(40):
        last = tr.train_step(b, task="t2va")
    assert last["loss"] < sum(first) / 3
    assert "moe_max_over_mean" in last
    assert any(m.expert_bias.abs().sum() > 0 for m in tr.model.moe_layers())


def test_trainer_state_roundtrip():
    torch.manual_seed(0)
    tr = TheamaMagiTrainer(TheamaMagi(TINY), {})
    tr.train_step(_batch())
    state = tr.state_dict()
    tr2 = TheamaMagiTrainer(TheamaMagi(TINY), {})
    tr2.load_state_dict(state)
    assert tr2.step_count == 1
    for (n, p), (_, q) in zip(tr.model.state_dict().items(), tr2.model.state_dict().items()):
        assert torch.equal(p, q), n


def test_sampler_shapes():
    model = TheamaMagi(TINY)
    b = _batch()
    v, a = sample_euler(model, b["video_cond"], b["text_mask"], (2, 8, 3, 4, 4), (2, 10, 12),
                        steps=2)
    assert v.shape == (2, 8, 3, 4, 4) and a.shape == (2, 10, 12)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()


# ---- configs & CLI ------------------------------------------------------------


@pytest.mark.parametrize("name,max_total", [("theama_magi_xs", 0.4e9), ("theama_magi_s", 2.2e9)])
def test_configs_build_within_single_gpu_budget(name, max_total):
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    with torch.device("meta"):
        model = TheamaMagi(cfg["model"])
    r = model.param_report()
    assert r["total_params"] < max_total
    # fp32 weights + grads + one optimizer state must fit an A40 (48 GB) with room.
    assert r["total_params"] * 12 < 30e9
    normalize_task_mix(cfg["training"]["task_mix"])


def test_cli_smoke(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("train_theama_magi_cli",
                                                  ROOT / "scripts" / "train_theama_magi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--smoke", "--out", str(tmp_path / "run")]) == 0
    assert "THEAMA_MAGI_SMOKE_OK" in capsys.readouterr().out
    assert (tmp_path / "run" / "summary.json").exists()


def _cli(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "train_theama_magi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("extra", [
    [],
    ["--av-cache", "a", "--text-cache", "t"],
    ["--av-cache", "a", "--text-cache", "t", "--manifest", "m.jsonl"],
])
def test_cli_real_training_blocked_before_loading(tmp_path, monkeypatch, extra):
    mod = _cli("train_theama_magi_cli_block")
    import theama.data.joint_latent_loader as jl

    def boom(*a, **k):
        raise AssertionError("nothing may be loaded while real training is blocked")

    monkeypatch.setattr(jl, "load_joint_latent_records", boom)
    monkeypatch.setattr(mod, "_build", boom)
    with pytest.raises(SystemExit, match="real-cache training is blocked"):
        mod.main(["--out", str(tmp_path / "r"), *extra])
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("approval", [b"", b"not json", b"{}", b'{"approved": false}',
                                      b'{"approved": true, "assets": []}'])
def test_cli_rejects_rights_flags_of_removed_integrity_gate(tmp_path, approval):
    """The removed approval-file flags must not quietly unlock anything."""
    mod = _cli("train_theama_magi_cli_flags")
    f = tmp_path / "approval.json"
    f.write_bytes(approval)
    with pytest.raises(SystemExit):
        mod.main(["--out", str(tmp_path / "r"), "--av-cache", "a", "--text-cache", "t",
                  "--rights-approval", str(f), "--rights-sha256", "0" * 64])
    assert not (tmp_path / "r").exists()


def test_grad_checkpoint_matches_plain_backward():
    torch.manual_seed(0)
    plain = TheamaMagi(TINY).train()
    _open_heads(plain)
    ckpt = TheamaMagi({**TINY, "grad_checkpoint": True}).train()
    ckpt.load_state_dict(plain.state_dict())
    b = _batch()
    t = torch.full((2,), 0.5)
    grads = []
    for m in (plain, ckpt):
        v, a = m(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
        (v.square().mean() + a.square().mean()).backward()
        grads.append(m.blocks[1].ffn.w_gate_up.grad.clone())
    torch.testing.assert_close(grads[0], grads[1], atol=1e-5, rtol=1e-4)


def test_moe_handles_unused_experts_and_single_token():
    torch.manual_seed(0)
    moe = MultiHeadMoE(16, heads=2, head_dim=8, experts=16, top_k=1, hidden=8)
    x = torch.randn(1, 16)
    torch.testing.assert_close(moe(x), moe.forward_dense_reference(x), atol=1e-5, rtol=1e-4)


# ---- MAGI-2 full release: reference images + latent upscaler -------------------


def _refs(b=2, r=3, seed=5):
    return torch.randn(b, r, 8, 4, 6, generator=torch.Generator().manual_seed(seed))


def test_coords_place_references_before_text_with_own_grid():
    coords, mod = build_coords(4, (2, 2, 2), 3, ref_count=2, ref_grid=(2, 3))
    assert mod.tolist() == [TEXT] * 4 + [REF] * 12 + [VIDEO] * 8 + [AUDIO] * 3
    ref_t = coords[4:16, 0].view(2, 6)
    assert ref_t[:, 0].tolist() == [-6.0, -5.0]  # one slot per reference, before text
    assert (ref_t == ref_t[:, :1]).all()
    assert coords[4:10, 2].tolist() == [-1.0, 0.0, 1.0] * 2  # centred w grid
    with pytest.raises(ValueError):
        build_coords(4, (2, 2, 2), 3, ref_count=2)


def test_references_change_output_and_padded_refs_are_ignored():
    torch.manual_seed(0)
    model = TheamaMagi(TINY).eval()
    _open_heads(model)
    b = _batch()
    t = torch.full((2,), 0.5)
    args = (b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
    v0, a0 = model(*args)
    refs = _refs()
    v1, _ = model(*args, refs=refs)
    assert (v0 - v1).abs().max() > 1e-4
    # A reference slot masked out is ignored, whatever it holds.
    mask = torch.tensor([[True, True, False], [True, False, False]])
    v2, a2 = model(*args, refs=refs, ref_mask=mask)
    junk = refs.clone()
    junk[~mask] = 77.0
    v3, a3 = model(*args, refs=junk, ref_mask=mask)
    torch.testing.assert_close(v2, v3)
    torch.testing.assert_close(a2, a3)
    # All references masked == no references.
    v4, a4 = model(*args, refs=refs, ref_mask=torch.zeros(2, 3, dtype=torch.bool))
    torch.testing.assert_close(v4, v0)
    torch.testing.assert_close(a4, a0)


def test_reference_count_limit_and_shape_checks():
    model = TheamaMagi(dict(TINY, max_refs=2))
    b = _batch()
    t = torch.rand(2)
    with pytest.raises(ValueError, match="max_refs"):
        model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t,
              refs=_refs(r=3))
    with pytest.raises(ValueError, match="channels"):
        model(b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t,
              refs=torch.randn(2, 1, 7, 4, 4))
    assert TheamaMagi(TINY).cfg.max_refs == 20  # MAGI-2 full: up to 20 references


def test_trainer_with_references_and_ref_dropout():
    torch.manual_seed(0)
    tr = TheamaMagiTrainer(TheamaMagi(TINY), {"lr": 3e-3, "ref_dropout": 0.5})
    b = dict(_batch(), ref_latents=_refs(), ref_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]).bool())
    out = tr.train_step(b, task="i2va")
    assert out["task"] == "i2va" and torch.isfinite(torch.tensor(out["loss"]))


def test_upscaler_requires_lowres_and_starts_as_base_model():
    up = TheamaMagi(dict(TINY, lowres_cond=True)).eval()
    _open_heads(up)
    base = TheamaMagi(TINY).eval()
    base.load_state_dict({k: v for k, v in up.state_dict().items() if not k.startswith("lowres_in")})
    b = _batch()
    t = torch.full((2,), 0.5)
    args = (b["video_tokens"], b["audio_latent"], b["video_cond"], b["text_mask"], t, t)
    low = torch.randn(2, 8, 2, 2, 2)
    with pytest.raises(ValueError, match="lowres"):
        up(*args)
    with pytest.raises(ValueError, match="lowres_cond"):
        base(*args, lowres=low)
    # lowres_in is zero-initialised: the upscaler starts exactly as the base model.
    v_up, a_up = up(*args, lowres=low)
    v_b, a_b = base(*args)
    torch.testing.assert_close(v_up, v_b)
    torch.testing.assert_close(a_up, a_b)


def test_upscaler_trainer_learns_from_lowres_and_keeps_audio_clean():
    torch.manual_seed(0)
    tr = TheamaMagiTrainer(TheamaMagi(dict(TINY, lowres_cond=True)),
                           {"lr": 3e-3, "cfg_dropout": 0.0, "upscale_factor": [2, 2]})
    b = dict(_batch(f=4), ref_latents=_refs())
    low = tr.make_lowres(b["video_tokens"])
    assert low.shape == (2, 8, 2, 2, 2)
    first = tr.train_step(b)
    assert first["task"] == UPSCALE_TASK
    assert first["loss_audio"] == 0.0  # audio is clean conditioning
    for _ in range(30):
        last = tr.train_step(b)
    assert last["loss"] < first["loss"]
    assert tr.model.lowres_in.weight.abs().sum() > 0  # the low-res path opened
    with pytest.raises(ValueError, match="upscale"):
        tr.train_step(b, task="t2va")


def test_sampler_with_references_and_upscaler_keeps_audio():
    base = TheamaMagi(TINY)
    b = _batch()
    refs = _refs()
    v, a = sample_euler(base, b["video_cond"], b["text_mask"], (2, 8, 2, 2, 2), (2, 10, 12),
                        steps=2, refs=refs)
    up = TheamaMagi(dict(TINY, lowres_cond=True))
    v2, a2 = sample_euler(up, b["video_cond"], b["text_mask"], (2, 8, 4, 4, 4), (2, 10, 12),
                          steps=2, refs=refs, lowres=v, audio_cond=a)
    assert v2.shape == (2, 8, 4, 4, 4) and torch.isfinite(v2).all()
    torch.testing.assert_close(a2, a)


def test_upscaler_config_builds():
    cfg = yaml.safe_load((ROOT / "configs" / "theama_magi_upscaler_xs.yaml").read_text())
    with torch.device("meta"):
        model = TheamaMagi(cfg["model"])
    assert model.cfg.lowres_cond and model.lowres_in is not None
    assert model.param_report()["total_params"] < 0.4e9
