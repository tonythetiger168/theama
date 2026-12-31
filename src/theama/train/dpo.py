# SPDX-License-Identifier: Apache-2.0
"""P1a: LoRA-DPO on Wan 2.2 TI2V-5B with VideoReward preference pairs.

Formulation: Diffusion-DPO adapted to flow matching (same family as
T2V-Turbo v2 / ViPO video DPO). For a preference pair (x_win, x_lose) sharing
a prompt, at a sampled timestep t:

    x_t    = (1 - t) * x + t * noise        (flow interpolation)
    v_true = noise - x                       (velocity target)

The policy's implicit reward advantage over the frozen reference model is
approximated by the difference of velocity-prediction errors:

    advantage = -(mse(v_theta, v_true) - mse(v_ref, v_true))

and the DPO loss is the logistic preference objective on
advantage_win - advantage_lose. The pure-torch pieces (flow_match_pair,
velocity_mse, dpo_loss) are CPU-testable; the trainer lazily loads
diffusers/peft on GPU.
"""

from __future__ import annotations

import random
import time
from pathlib import Path


def flow_match_pair(x, noise, t):
    """Build flow-matching (x_t, v_target) for clean latent x.

    x, noise: tensors of equal shape. t: scalar in [0, 1] or per-sample
    tensor broadcastable to x. Returns (x_t, v_target).
    """
    x_t = (1.0 - t) * x + t * noise
    v_target = noise - x
    return x_t, v_target


def velocity_mse(pred, target):
    """Per-sample MSE of velocity predictions, shape (batch,)."""
    return (pred.float() - target.float()).pow(2).flatten(1).mean(dim=1)


def dpo_loss(model_err_w, ref_err_w, model_err_l, ref_err_l, beta: float):
    """Diffusion-DPO logistic loss from velocity-MSE errors.

    Inputs are scalar tensors (batch-mean squared errors). Lower when the
    policy improves on the win sample and degrades on the lose sample,
    relative to the frozen reference.
    """
    import torch

    advantage_w = -(model_err_w - ref_err_w)
    advantage_l = -(model_err_l - ref_err_l)
    logits = beta * (advantage_w - advantage_l)
    return -torch.nn.functional.logsigmoid(logits).mean()


def shift_timestep(u, shift: float):
    """Map uniform u in [0, 1] onto the sampler's flow-shifted timesteps."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def pair_loss(policy, x_w, x_l, prompt_embeds, beta: float, gen, shift: float = 1.0):
    """DPO loss for one (win, lose) latent pair. Returns (loss, stats).

    ``policy`` is a PEFT model: with its adapter disabled it *is* the frozen
    reference, so no second copy of the backbone is needed. Both clips get the
    same noise and timestep (as in Diffusion-DPO), otherwise the preference
    signal drowns in the difference between two random draws.
    """
    import torch

    x = torch.cat([x_w, x_l], dim=0)
    noise = torch.randn(x_w.shape, generator=gen, device=x.device, dtype=torch.float32)
    noise = noise.expand_as(x)
    t = shift_timestep(torch.rand(1, generator=gen, device=x.device), shift).expand(2)
    x_t, v_true = flow_match_pair(x.float(), noise, t.view(2, 1, 1, 1, 1))
    dtype = prompt_embeds.dtype
    kwargs = dict(
        hidden_states=x_t.to(dtype),
        timestep=t * 1000.0,
        encoder_hidden_states=prompt_embeds.expand(2, -1, -1),
        return_dict=False,
    )
    with torch.no_grad(), policy.disable_adapter():
        err_ref = velocity_mse(policy(**kwargs)[0], v_true)
    err = velocity_mse(policy(**kwargs)[0], v_true)
    loss = dpo_loss(err[0], err_ref[0], err[1], err_ref[1], beta)
    delta = (err - err_ref).detach()
    return loss, {
        "win_err_change": float(delta[0]),
        "lose_err_change": float(delta[1]),
        "prefers_win": float(delta[0] < delta[1]),
    }


def train_lora_dpo(transformer, prompt_embeds: dict, pairs: list[dict], cfg: dict,
                   out_dir: str | Path) -> dict:
    """Train a LoRA on ``transformer`` (any device) and save it.

    prompt_embeds maps prompt -> (1, L, D) embeddings. Writes
    ``lora_stepNNNNN/`` PEFT adapters and ``dpo_metrics.json``. In the metrics,
    ``win_err_change`` rising together with ``lose_err_change`` means the model
    is getting worse at everything, not learning the preference.
    """
    import json

    import torch
    from peft import LoraConfig, get_peft_model

    lcfg, tcfg = cfg["lora"], cfg["train"]
    device = next(transformer.parameters()).device
    seed = int(tcfg.get("seed", 42))
    torch.manual_seed(seed)  # LoRA init
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()
    policy = get_peft_model(
        transformer,
        LoraConfig(
            r=lcfg["rank"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=lcfg.get("dropout", 0.0),
            target_modules=list(lcfg["target_modules"]),
        ),
    )
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]))

    beta, accum = float(tcfg["beta"]), int(tcfg["grad_accum"])
    max_steps = int(tcfg["steps"])
    save_every = int(tcfg.get("save_every", 100))
    shift = float(tcfg.get("timestep_shift", 1.0))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    order_rng = random.Random(seed)

    def endless():
        while True:
            epoch = pairs[:]
            order_rng.shuffle(epoch)
            yield from epoch

    stream = endless()
    curve = []
    for step in range(1, max_steps + 1):
        started = time.monotonic()
        sums = {"loss": 0.0, "win_err_change": 0.0, "lose_err_change": 0.0, "prefers_win": 0.0}
        for _ in range(accum):
            pair = next(stream)
            x_w, x_l = (
                torch.load(pair[k], map_location=device, weights_only=True)
                for k in ("win_latent", "lose_latent")
            )
            loss, stats = pair_loss(
                policy, x_w, x_l, prompt_embeds[pair["prompt"]].to(device), beta, gen, shift
            )
            if not torch.isfinite(loss):  # also a bad latent: NaN in, NaN out
                raise RuntimeError(f"non-finite loss at step {step}")
            (loss / accum).backward()
            for key, value in {"loss": float(loss.detach()), **stats}.items():
                sums[key] += value / accum
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not (grad_norm < float("inf")):  # also catches NaN
            raise RuntimeError(f"non-finite gradient at step {step}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        if not all(torch.isfinite(p).all() for p in params):
            raise RuntimeError(f"non-finite weights after step {step}")
        curve.append({"step": step, "grad_norm": grad_norm, **sums,
                      "seconds": round(time.monotonic() - started, 2)})
        print(json.dumps(curve[-1]), flush=True)
        if step % save_every == 0 or step == max_steps:
            policy.save_pretrained(out / f"lora_step{step:05d}")
    metrics = {
        "steps": max_steps,
        "pairs": len(pairs),
        "beta": beta,
        "mean_loss": sum(c["loss"] for c in curve) / max(len(curve), 1),
        "final_adapter": str(out / f"lora_step{max_steps:05d}"),
        "curve": curve,
    }
    (out / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


class DPOWanTrainer:
    """GPU entry point: loads Wan TI2V-5B, then runs :func:`train_lora_dpo`.

    Latents are pre-encoded by scripts/encode_pairs.py and prompts are encoded
    once up front, so neither the VAE nor umT5 stays in memory during training.
    ``cfg["model_path"]`` points at a local Diffusers checkout.
    """

    def __init__(self, cfg: dict):
        from ..inference.config import MODELS

        self.cfg = cfg
        self.source = cfg.get("model_path") or MODELS[cfg["base_model"]].repo_id

    def encode_prompts(self, prompts: list[str], max_length: int = 512) -> dict:
        """umT5 embeddings with padding zeroed (Wan pipeline recipe), on CPU."""
        import torch
        from transformers import AutoTokenizer, UMT5EncoderModel

        tokenizer = AutoTokenizer.from_pretrained(self.source, subfolder="tokenizer")
        encoder = UMT5EncoderModel.from_pretrained(
            self.source, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ).to("cuda")
        # Some transformers releases fail to tie this weight and leave it empty,
        # which would silently train on meaningless prompts.
        if not encoder.get_input_embeddings().weight.any():
            raise RuntimeError("umT5 token embeddings are all zero; check transformers version")
        embeds = {}
        for prompt in prompts:
            tokens = tokenizer(
                [prompt], padding="max_length", max_length=max_length,
                truncation=True, return_attention_mask=True, return_tensors="pt",
            )
            mask = tokens.attention_mask.to("cuda")
            with torch.no_grad():
                hidden = encoder(tokens.input_ids.to("cuda"), attention_mask=mask)[0]
            embeds[prompt] = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).cpu()
        del encoder
        torch.cuda.empty_cache()
        return embeds

    def train(self, pairs: list[dict], out_dir: str) -> dict:
        """pairs: [{prompt, win_latent, lose_latent}, ...] from encode_pairs.py."""
        import torch
        from diffusers import WanTransformer3DModel

        embeds = self.encode_prompts(sorted({p["prompt"] for p in pairs}))
        transformer = WanTransformer3DModel.from_pretrained(
            self.source, subfolder="transformer", torch_dtype=torch.bfloat16
        ).to("cuda")
        return train_lora_dpo(transformer, embeds, pairs, self.cfg, out_dir)
