# SPDX-License-Identifier: Apache-2.0
"""P1a training on CPU with a real (tiny, random) Wan transformer and real PEFT:
the loop, the preference direction, and the ComfyUI export used by Aevum."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
diffusers = pytest.importorskip("diffusers")

from theama.model.comfy_lora import export_lora, to_comfy  # noqa: E402
from theama.train.dpo import pair_loss, shift_timestep, train_lora_dpo  # noqa: E402

CFG = {
    "lora": {"rank": 4, "alpha": 8, "target_modules": ["to_q", "to_k", "to_v", "to_out.0"]},
    "train": {"lr": 3e-3, "beta": 50, "steps": 12, "grad_accum": 2, "save_every": 6,
              "timestep_shift": 5.0, "seed": 0},
}


def _tiny_wan(seed=0):
    torch.manual_seed(seed)
    return diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12,
        in_channels=4, out_channels=4, text_dim=16, freq_dim=32, ffn_dim=32,
        num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
        rope_max_seq_len=32,
    )


def _pairs(tmp_path, n=2):
    g = torch.Generator().manual_seed(1)
    pairs = []
    for i in range(n):
        row = {"prompt": f"p{i}"}
        for k, scale in (("win_latent", 0.3), ("lose_latent", 1.5)):
            path = tmp_path / f"{i}_{k}.pt"
            torch.save(torch.randn(1, 4, 2, 4, 4, generator=g) * scale, path)
            row[k] = str(path)
        pairs.append(row)
    return pairs, {f"p{i}": torch.randn(1, 6, 16, generator=g) for i in range(n)}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dpo")
    pairs, embeds = _pairs(tmp)
    metrics = train_lora_dpo(_tiny_wan(), embeds, pairs, CFG, tmp / "run")
    return tmp / "run", metrics


def test_training_learns_the_preference(trained):
    out, metrics = trained
    curve = metrics["curve"]
    assert len(curve) == 12
    # Zero-init LoRA: policy == reference, so the first loss is exactly ln 2.
    assert curve[0]["loss"] == pytest.approx(0.6931, abs=1e-3)
    assert curve[0]["win_err_change"] == pytest.approx(0, abs=1e-6)
    assert curve[-1]["loss"] < curve[0]["loss"]
    assert curve[-1]["win_err_change"] < curve[-1]["lose_err_change"]
    assert (out / "lora_step00006").is_dir() and (out / "lora_step00012").is_dir()
    assert json.loads((out / "dpo_metrics.json").read_text())["steps"] == 12


def test_same_noise_and_timestep_for_both_clips(tmp_path):
    """Identical clips must give no preference signal, whatever the LoRA does."""
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(_tiny_wan(), LoraConfig(
        r=4, target_modules=["to_q"], init_lora_weights="gaussian"))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    x = torch.randn(1, 4, 2, 4, 4)
    loss, stats = pair_loss(model, x, x.clone(), torch.randn(1, 6, 16), 500.0,
                            torch.Generator().manual_seed(0))
    assert abs(stats["win_err_change"]) > 1e-6  # the LoRA does something
    assert stats["win_err_change"] == pytest.approx(stats["lose_err_change"], abs=1e-6)
    assert float(loss.detach()) == pytest.approx(0.6931, abs=1e-2)


def test_shift_timestep():
    u = torch.tensor([0.0, 0.5, 1.0])
    assert shift_timestep(u, 1.0).tolist() == u.tolist()
    assert shift_timestep(u, 5.0).tolist() == pytest.approx([0.0, 2.5 / 3.0, 1.0])


def test_export_reads_back_as_the_trained_model(trained, tmp_path):
    """The shipped file, loaded by an independent reader, must reproduce the
    trained adapter's output — names and alpha scaling included."""
    from diffusers.loaders.lora_conversion_utils import (
        _convert_non_diffusers_wan_lora_to_diffusers as read_comfy,
    )
    from peft import PeftModel
    from safetensors import safe_open
    from safetensors.torch import load_file

    adapter = Path(trained[1]["final_adapter"])
    dest = tmp_path / "theama.safetensors"
    assert export_lora(adapter, dest, {"license": "Apache-2.0"}) == 2 * 2 * 4
    with safe_open(dest, "pt") as f:
        assert f.metadata()["license"] == "Apache-2.0"
        assert "diffusion_model.blocks.0.self_attn.q.lora_down.weight" in f.keys()
        assert "diffusion_model.blocks.1.cross_attn.o.lora_up.weight" in f.keys()

    x = dict(hidden_states=torch.randn(1, 4, 2, 4, 4), timestep=torch.tensor([500.0]),
             encoder_hidden_states=torch.randn(1, 6, 16), return_dict=False)
    base = _tiny_wan().eval()
    with torch.no_grad():
        before = base(**x)[0]
        want = PeftModel.from_pretrained(_tiny_wan(), adapter).eval()(**x)[0]
        comfy = load_file(dest)
        merged = _tiny_wan().eval()
        # ComfyUI's rule: weight += up @ down * alpha / rank
        names = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}
        for key in [k for k in comfy if k.endswith(".alpha")]:
            stem = key[: -len(".alpha")]
            _, _, block, attn, proj = stem.split(".")
            path = f"blocks.{block}.{'attn1' if attn == 'self_attn' else 'attn2'}.{names[proj]}"
            down, up = comfy[f"{stem}.lora_down.weight"], comfy[f"{stem}.lora_up.weight"]
            merged.get_submodule(path).weight += up @ down * comfy[key] / down.shape[0]
        got = merged(**x)[0]
    assert not torch.allclose(before, want, atol=1e-4)
    assert torch.allclose(got, want, atol=1e-5)
    # Diffusers' own converter must accept every key too (used for evaluation).
    assert len(read_comfy(dict(comfy))) == 2 * 2 * 4 * 2


def test_export_rejects_unknown_or_half_pairs():
    w = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="not a Wan attention"):
        to_comfy({"base_model.model.blocks.0.ffn.net.0.proj.lora_A.weight": w}, 1)
    with pytest.raises(ValueError, match="incomplete"):
        to_comfy({"base_model.model.blocks.0.attn1.to_q.lora_A.weight": w}, 1)
