# SPDX-License-Identifier: Apache-2.0
"""VideoReward scorer.

KlingTeam/VideoReward on Hugging Face is only a state dict plus a config, so
``AutoModel.from_pretrained`` cannot load it. The model class and the prompt
template live in the authors' repo, KwaiVGI/VideoAlign (MIT), which is used
from a local checkout and not copied here:

    THEAMA_VIDEOALIGN_REPO    checkout of github.com/KwaiVGI/VideoAlign
    THEAMA_VIDEOREWARD_PATH   download of KlingTeam/VideoReward
    THEAMA_QWEN2VL_PATH       optional download of Qwen/Qwen2-VL-2B-Instruct

It needs an old transformers release, so run scripts/score_eval_set.py from
its own environment: requirements/videoreward.txt. Importing this module needs
neither torch nor transformers.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import RewardSpec, get_reward_spec


@dataclass
class ScoreResult:
    """Scores for one (video, prompt) pair. dims may be empty if the backend
    only exposes a scalar overall reward."""

    overall: float
    dims: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"overall": self.overall, "dims": self.dims}


# VideoAlign's reward keys -> names used in scores.jsonl.
_DIMS = {"VQ": "visual_quality", "MQ": "motion_quality", "TA": "text_alignment"}


def _env_dir(name: str) -> str:
    path = os.environ.get(name, "")
    if not path or not Path(path).is_dir():
        raise RuntimeError(f"{name} must point to a local directory (got {path!r})")
    return path


class VideoRewardScorer:
    """Scores videos with a registered reward model."""

    def __init__(self, spec_name: str = "videoreward", device: str = "cuda"):
        self.spec: RewardSpec = get_reward_spec(spec_name)
        self.device = device
        self._model = None

    def load(self) -> None:
        repo = _env_dir("THEAMA_VIDEOALIGN_REPO")
        checkpoint = _env_dir("THEAMA_VIDEOREWARD_PATH")
        base = os.environ.get("THEAMA_QWEN2VL_PATH")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import inference as videoalign

        # Upstream hard-codes flash_attention_2; use PyTorch's own attention so
        # flash-attn does not have to be compiled.
        training_config = videoalign.TrainingConfig
        load_configs = videoalign.load_configs_from_json

        def sdpa_config(**kwargs):
            return training_config(**{**kwargs, "disable_flash_attn2": True})

        def local_base_configs(path):
            data, train, model, lora, norm = load_configs(path)
            if base:
                model["model_name_or_path"] = base
            return data, train, model, lora, norm

        videoalign.TrainingConfig = sdpa_config
        videoalign.load_configs_from_json = local_base_configs
        try:
            self._model = videoalign.VideoVLMRewardInference(checkpoint, device=self.device)
        finally:
            videoalign.TrainingConfig = training_config
            videoalign.load_configs_from_json = load_configs

    def score(self, video_path: str, prompt: str) -> ScoreResult:
        """``overall`` is the sum of the three normalised dimensions."""
        if self._model is None:
            self.load()
        import torch

        with torch.inference_mode():
            reward = self._model.reward([str(Path(video_path).resolve())], [prompt])[0]
        return ScoreResult(
            overall=float(reward["Overall"]),
            dims={name: float(reward[key]) for key, name in _DIMS.items()},
        )


def score_videos(
    items: list[tuple[str, str]], spec_name: str = "videoreward", device: str = "cuda"
) -> list[ScoreResult]:
    """Score a list of (video_path, prompt) pairs with one loaded model."""
    scorer = VideoRewardScorer(spec_name, device)
    scorer.load()
    return [scorer.score(v, p) for v, p in items]


# ---- scores.jsonl resume / summary helpers (pure logic, CPU-safe) ----------


def load_successful_scores(path: str | Path, reward: str | None = None) -> dict[str, dict]:
    """Read an existing scores.jsonl into {video_path: row} for resume.

    Only rows carrying a numeric ``overall`` are kept; error rows are dropped
    so a re-run retries them. When ``reward`` is given, rows recorded with a
    different reward model are dropped too (makes resume safe across scorer
    changes); rows with no ``reward`` key predate per-row tagging and are
    treated as the historical default "videoreward". On duplicate video
    paths the later row wins. Missing file / malformed lines are skipped.
    """
    kept: dict[str, dict] = {}
    p = Path(path)
    if not p.exists():
        return kept
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row.get("overall"), (int, float)):
            continue
        row_reward = row.get("reward", "videoreward")
        if reward is not None and row_reward != reward:
            continue
        video = row.get("video")
        if isinstance(video, str) and video:
            kept[video] = row
    return kept


def summarize_scores(rows: list[dict]) -> dict:
    """Aggregate score rows: scored/failed counts, mean overall, per-dim means.

    Rows with an ``error`` key (or no numeric ``overall``) count as failed and
    are excluded from the means. Returns ``mean_overall: None`` when nothing
    was scored.
    """
    scored = [r for r in rows if isinstance(r.get("overall"), (int, float))]
    failed = len(rows) - len(scored)
    dim_sums: dict[str, float] = {}
    dim_counts: dict[str, int] = {}
    for r in scored:
        dims = r.get("dims") or {}
        for name, value in dims.items():
            if isinstance(value, (int, float)):
                dim_sums[name] = dim_sums.get(name, 0.0) + float(value)
                dim_counts[name] = dim_counts.get(name, 0) + 1
    return {
        "scored": len(scored),
        "failed": failed,
        "mean_overall": (
            sum(float(r["overall"]) for r in scored) / len(scored) if scored else None
        ),
        "dims": {name: dim_sums[name] / dim_counts[name] for name in sorted(dim_sums)},
    }
