# SPDX-License-Identifier: Apache-2.0
"""V-JEPA 2.1 predictive-surprise scorer (diagnostic until validated).

The frozen encoder sees the first frames of a window, the frozen predictor
guesses the features of the following frames, and the guess is compared with
what the encoder reports when it sees the whole window:

    surprise = mean(1 - cos(predicted, observed))      lower = more expected

``overall`` is ``-surprise`` so that higher is better, like every other scorer.
This is an independent implementation of the published formula on top of the
official MIT code (facebookresearch/vjepa2, cloned separately). WMReward is
CC BY-NC 4.0 and is not used.

Only ViT-g and ViT-G are supported. The distilled ViT-B/L predictors emit
features in the ViT-G teacher's 1664-d space, so their own encoder cannot
provide the comparison target.

Surprise is NOT a proven quality score: see docs/vjepa-evaluation.md. Rows are
tagged ``vjepa...`` and scripts/make_pref_pairs.py refuses them until it has
re-run the human-pair validation (reward/human_pairs.py) itself and it passes.
The tag ends in a fingerprint of the weights and the scoring code, so changing
either invalidates earlier validation.

Module import is CPU-safe (torch is imported inside functions).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .score import ScoreResult

VJEPA_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
TAG_PREFIX = "vjepa"
CROP = 384
PATCH = 16
TUBELET = 2
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

# name -> (hub constructor, checkpoint file name, encoder width)
VARIANTS = {
    "giant": ("vjepa2_1_vit_giant_384", "vjepa2_1_vitg_384.pt", 1408),
    "gigantic": ("vjepa2_1_vit_gigantic_384", "vjepa2_1_vitG_384.pt", 1664),
}


@dataclass(frozen=True)
class VJEPAConfig:
    """Scoring settings. All of them are part of ``tag``: scores made with
    different settings are not comparable and must never be mixed."""

    variant: str = "giant"
    fps: int = 4  # the rate V-JEPA 2.1 was trained at
    context_frames: int = 8
    target_frames: int = 4
    stride: int = 2

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(
                f"unsupported V-JEPA 2.1 variant {self.variant!r}; use one of "
                f"{sorted(VARIANTS)} (distilled base/large predict ViT-G features, "
                "so they cannot score against their own encoder)"
            )
        if self.fps < 1 or self.stride < 1:
            raise ValueError("fps and stride must be >= 1")
        for name in ("context_frames", "target_frames"):
            value = getattr(self, name)
            if value < TUBELET or value % TUBELET:
                raise ValueError(f"{name} must be a positive multiple of {TUBELET}")

    @property
    def window(self) -> int:
        return self.context_frames + self.target_frames

    @property
    def tag(self) -> str:
        return (
            f"{TAG_PREFIX}21_{self.variant}_fps{self.fps}"
            f"_c{self.context_frames}_t{self.target_frames}_s{self.stride}"
        )


def window_starts(n_frames: int, window: int, stride: int) -> list[int]:
    """Start index of every full window; raises when the clip is too short."""
    if n_frames < window:
        raise ValueError(f"clip has {n_frames} sampled frames, need at least {window}")
    return list(range(0, n_frames - window + 1, stride))


def motion_amount(frames: np.ndarray) -> float:
    """Mean absolute change between sampled frames, 0..1.

    A control variable: surprise may simply reward clips where little moves.
    """
    if len(frames) < 2:
        return 0.0
    diffs = [
        np.abs(b.astype(np.int16) - a.astype(np.int16)).mean()
        for a, b in zip(frames[:-1], frames[1:])
    ]
    return float(np.mean(diffs)) / 255.0


def load_frames(path: str | Path, fps: int) -> np.ndarray:
    """Decode the whole clip to ``(T, CROP, CROP, 3)`` uint8, centre-cropped.

    A 16:9 clip loses its left and right edges.
    """
    from ..data.decode import MediaDecodeError, decode_video, probe_media

    info = probe_media(path)
    if not info.has_video or not info.width or not info.height:
        raise MediaDecodeError(f"no video stream in {path}")
    scale = CROP / min(info.width, info.height)
    height = max(CROP, round(info.height * scale))
    width = max(CROP, round(info.width * scale))
    # Floor, so that a trailing partial frame is dropped rather than padded with
    # a repeated frame, which would distort the score.
    count = int(info.duration_seconds * fps + 1e-6)
    if count < 1:
        raise MediaDecodeError(f"clip too short: {path}")
    frames = decode_video(path, fps=fps, seconds=count / fps, height=height, width=width)
    top, left = (height - CROP) // 2, (width - CROP) // 2
    return frames[:, top : top + CROP, left : left + CROP]


def _check_repo(repo: Path) -> None:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    head = proc.stdout.strip()
    if proc.returncode or head != VJEPA_COMMIT:
        raise RuntimeError(
            f"{repo} must be a clone of facebookresearch/vjepa2 at {VJEPA_COMMIT} "
            f"(found {head or 'no git checkout'})"
        )


def fingerprint(checkpoint: str | Path) -> str:
    """Digest of everything besides the config that can change a score: the
    weights, the pinned model code, and our scoring and decoding source."""
    from ..data import decode

    digest = hashlib.sha256(VJEPA_COMMIT.encode())
    for path in (checkpoint, __file__, decode.__file__):
        with open(path, "rb") as fh:
            part = hashlib.sha256()
            while chunk := fh.read(1 << 20):
                part.update(chunk)
            digest.update(part.digest())
    return digest.hexdigest()[:16]


def reward_tag(config: VJEPAConfig, checkpoint: str | Path) -> str:
    return f"{config.tag}_{fingerprint(checkpoint)}"


def _clean(state: dict) -> dict:
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}


class VJEPAScorer:
    """Scores clips with a frozen V-JEPA 2.1 encoder and predictor."""

    def __init__(
        self,
        repo: str | Path,
        checkpoint: str | Path,
        config: VJEPAConfig | None = None,
        device: str = "cuda",
    ):
        self.repo = Path(repo).resolve()
        self.checkpoint = Path(checkpoint)
        self.config = config or VJEPAConfig()
        self.device = device
        self._encoder = None
        self._predictor = None

    def build(self):
        """Construct the official modules without weights."""
        import importlib

        _check_repo(self.repo)
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        hub = importlib.import_module("src.hub.backbones")
        ctor = getattr(hub, VARIANTS[self.config.variant][0])
        # pretrained=False: the pinned commit points its downloads at localhost.
        return ctor(pretrained=False, num_frames=self.config.window)

    def load(self) -> None:
        import torch

        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"V-JEPA checkpoint not found: {self.checkpoint}")
        encoder, predictor = self.build()
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        encoder.load_state_dict(_clean(state["target_encoder"]), strict=True)
        predictor.load_state_dict(_clean(state["predictor"]), strict=True)
        del state
        self.set_models(encoder, predictor)

    def set_models(self, encoder, predictor) -> None:
        import torch

        dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        self._encoder = encoder.to(self.device, dtype).eval().requires_grad_(False)
        self._predictor = predictor.to(self.device, dtype).eval().requires_grad_(False)

    def surprise(self, frames: np.ndarray) -> float:
        """Surprise of one window ``(window, H, W, 3)`` uint8."""
        import torch
        import torch.nn.functional as F

        cfg = self.config
        dtype = next(self._encoder.parameters()).dtype
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device).float() / 255.0
        x = (x - x.new_tensor(_MEAN)) / x.new_tensor(_STD)
        x = x.permute(3, 0, 1, 2).unsqueeze(0).to(dtype)

        per_step = (frames.shape[1] // PATCH) * (frames.shape[2] // PATCH)
        n_context = cfg.context_frames // TUBELET * per_step
        n_total = cfg.window // TUBELET * per_step
        ids = torch.arange(n_total, device=self.device).unsqueeze(0)
        context, target = ids[:, :n_context], ids[:, n_context:]

        with torch.inference_mode():
            # training=True only selects the four-level output the predictor expects.
            observed = self._encoder(x, training=True)[:, n_context:]
            seen = self._encoder(x, masks=[context], training=True)
            predicted, _ = self._predictor(seen, [context], [target], mod="video", mask_index=0)
            if predicted.shape != observed.shape:
                raise RuntimeError(
                    f"predictor output {tuple(predicted.shape)} does not match "
                    f"encoder target {tuple(observed.shape)}"
                )
            # Per-level normalisation of the target, as in V-JEPA 2.1 training.
            width = VARIANTS[cfg.variant][2]
            sims = [
                F.cosine_similarity(p.float(), F.layer_norm(o.float(), (width,)), dim=-1).mean()
                for p, o in zip(predicted.split(width, -1), observed.split(width, -1))
            ]
        return 1.0 - float(torch.stack(sims).mean())

    def score_frames(self, frames: np.ndarray) -> ScoreResult:
        cfg = self.config
        starts = window_starts(len(frames), cfg.window, cfg.stride)
        values = [self.surprise(frames[s : s + cfg.window]) for s in starts]
        mean = float(np.mean(values))
        if not np.isfinite(mean):
            raise RuntimeError("non-finite V-JEPA surprise")
        return ScoreResult(
            overall=-mean,
            dims={
                "surprise": mean,
                "surprise_max": float(np.max(values)),
                "motion": motion_amount(frames),
            },
        )

    def score(self, video_path: str, prompt: str = "") -> ScoreResult:
        """``prompt`` is accepted for interface parity and ignored."""
        if self._encoder is None:
            self.load()
        return self.score_frames(load_frames(video_path, self.config.fps))
