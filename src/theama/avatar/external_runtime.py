"""Isolated permissive-only Avatar worker candidate and Wan S2V CLI builder.
The custom Vidu S3 license is intentionally excluded from Theama.
"""
from pathlib import Path
from types import MappingProxyType

CANDIDATES = MappingProxyType({
    "longcat-avatar-1.6": "MIT",
    "soulx-flashhead-pro": "Apache-2.0",
    "wan22-s2v": "Apache-2.0",
    "wan22-animate": "Apache-2.0",
    "infinitetalk": "Apache-2.0",
    "soulx-flashtalk": "Apache-2.0",
})

def approved_candidate(model, reviewed):
    if model not in CANDIDATES or model not in reviewed:
        raise ValueError("unapproved external avatar model")
    return CANDIDATES[model]

def wan_s2v_command(*, python, checkout, checkpoint, image, audio, output, prompt, reviewed):
    approved_candidate("wan22-s2v", reviewed)
    paths = [Path(p) for p in (python, checkout, checkpoint, image, audio, output)]
    if not all(p.is_absolute() for p in paths):
        raise ValueError("resolved absolute paths required")
    if not isinstance(prompt, str) or len(prompt) > 2000 or prompt.startswith("-"):
        raise ValueError("invalid prompt")
    interpreter, root, weights, portrait, speech, out = paths
    return [str(interpreter), str(root / "generate.py"), "--task", "s2v-14B",
            "--size", "1024*704", "--ckpt_dir", str(weights),
            "--offload_model", "True", "--convert_model_dtype", "--image",
            str(portrait), "--audio", str(speech), "--prompt", prompt,
            "--save_file", str(out)]
