# SPDX-License-Identifier: Apache-2.0
"""PEFT adapter on Diffusers' WanTransformer3DModel -> one ComfyUI LoRA file.

Aevum renders through ComfyUI, whose ``LoraLoaderModelOnly`` expects the
original Wan module names (``self_attn.q``), not the Diffusers ones
(``attn1.to_q``). Diffusers can read the same file back, so the file that is
evaluated is the file that ships.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ATTN = {"attn1": "self_attn", "attn2": "cross_attn"}
_PROJ = {"to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "o"}
_KEY = re.compile(
    r"(?:base_model\.model\.)?(blocks\.\d+)\.(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)"
    r"\.lora_([AB])(?:\.default)?\.weight"
)


def to_comfy(state_dict: dict, alpha: float) -> dict:
    """Rename every key; an unknown key is an error, never silently dropped."""
    import torch

    out = {}
    for key, tensor in state_dict.items():
        m = _KEY.fullmatch(key)
        if not m:
            raise ValueError(f"not a Wan attention LoRA key: {key}")
        block, attn, proj, side = m.groups()
        name = f"diffusion_model.{block}.{_ATTN[attn]}.{_PROJ[proj]}"
        half = "lora_down" if side == "A" else "lora_up"
        out[f"{name}.{half}.weight"] = tensor.detach().contiguous().cpu()
        out[f"{name}.alpha"] = torch.tensor(float(alpha))
    for name in {k.rsplit(".alpha", 1)[0] for k in out if k.endswith(".alpha")}:
        if f"{name}.lora_down.weight" not in out or f"{name}.lora_up.weight" not in out:
            raise ValueError(f"incomplete LoRA pair for {name}")
    if not out:
        raise ValueError("adapter holds no LoRA weights")
    return out


def export_lora(adapter_dir: str | Path, dest: str | Path, metadata: dict[str, str]) -> int:
    """Convert a PEFT adapter directory; returns the number of LoRA modules."""
    from safetensors.torch import load_file, save_file

    adapter_dir, dest = Path(adapter_dir), Path(dest)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("rsLoRA/DoRA adapters use a different scale; not supported")
    state = to_comfy(load_file(adapter_dir / "adapter_model.safetensors"), config["lora_alpha"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, dest, metadata={"format": "pt", **metadata})
    return sum(k.endswith(".alpha") for k in state)
