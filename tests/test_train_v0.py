# SPDX-License-Identifier: Apache-2.0
"""The first-model run: prompts, planning, comparison, reward wiring, and the
pod script's promise to delete its own pod. Nothing here leaves the host."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "runpod_train_v0.sh"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_training_prompts_are_unique_and_held_out_from_eval():
    train = _rows(ROOT / "eval" / "dpo_train_v0.jsonl")
    held_out = _rows(ROOT / "eval" / "t2v_v1.jsonl")
    assert len(train) == len({r["id"] for r in train}) == len({r["prompt"] for r in train}) == 40
    assert not {r["prompt"] for r in train} & {r["prompt"] for r in held_out}
    assert not {r["id"] for r in train} & {r["id"] for r in held_out}


def test_plan_fits_prompts_into_the_time_left():
    plan = _script("plan_v0_run").prompts_that_fit
    kw = dict(candidates=4, eval_prompts=12, micro_steps=600, max_prompts=40)
    assert plan(120, 18, 13 * 3600, **kw) == 40            # capped
    n = plan(200, 25, 13 * 3600, **kw)
    assert 0 < n < 40
    assert (n * 4 + 24) * 215 + 600 * 25 <= 13 * 3600 * 0.85
    assert plan(900, 90, 13 * 3600, **kw) == 0             # hopelessly slow


def test_compare_scores():
    compare = _script("compare_scores").compare
    row = lambda v: {"overall": v, "dims": {"motion_quality": v / 2}}  # noqa: E731
    out = compare({"a": row(1.0), "b": row(2.0), "x": row(0)}, {"a": row(3.0), "b": row(1.0)})
    assert (out["prompts"], out["after_wins"], out["unmatched"]) == (2, 1, ["x"])
    assert out["mean_overall_change"] == pytest.approx(0.5)
    assert out["mean_dim_change"] == {"motion_quality": pytest.approx(0.25)}
    with pytest.raises(ValueError):
        compare({"a": row(1)}, {"b": row(1)})


def test_scorer_uses_videoalign_checkout(monkeypatch, tmp_path):
    """Loading goes through VideoAlign's own class, without flash-attn and with
    the local base model; upstream's module is left unpatched afterwards."""
    pytest.importorskip("torch")
    from theama.reward.score import VideoRewardScorer

    seen = {}
    mod = types.ModuleType("inference")
    mod.TrainingConfig = lambda **kw: kw
    mod.load_configs_from_json = lambda path: ({}, None, {"model_name_or_path": "hub"}, {}, {})
    originals = (mod.TrainingConfig, mod.load_configs_from_json)

    class VideoVLMRewardInference:
        def __init__(self, checkpoint, device):
            seen["training"] = mod.TrainingConfig(disable_flash_attn2=False, bf16=True)
            seen["base"] = mod.load_configs_from_json("x")[2]["model_name_or_path"]
            seen["args"] = (checkpoint, device)

        def reward(self, videos, prompts):
            seen["call"] = (videos, prompts)
            return [{"VQ": 1.0, "MQ": 2.0, "TA": 3.0, "Overall": 6.0}]

    mod.VideoVLMRewardInference = VideoVLMRewardInference
    monkeypatch.setitem(sys.modules, "inference", mod)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("THEAMA_VIDEOALIGN_REPO", "THEAMA_VIDEOREWARD_PATH", "THEAMA_QWEN2VL_PATH"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)

    res = VideoRewardScorer(device="cpu").score("clip.mp4", "a cat")
    assert res.overall == 6.0
    assert res.dims == {"visual_quality": 1.0, "motion_quality": 2.0, "text_alignment": 3.0}
    assert seen["training"] == {"disable_flash_attn2": True, "bf16": True}
    assert seen["base"] == str(tmp_path)
    assert seen["args"] == (str(tmp_path), "cpu")
    assert seen["call"] == ([str(tmp_path / "clip.mp4")], ["a cat"])  # absolute path
    assert (mod.TrainingConfig, mod.load_configs_from_json) == originals


def test_scorer_names_the_missing_setting(monkeypatch):
    from theama.reward.score import VideoRewardScorer

    monkeypatch.delenv("THEAMA_VIDEOALIGN_REPO", raising=False)
    with pytest.raises(RuntimeError, match="THEAMA_VIDEOALIGN_REPO"):
        VideoRewardScorer().load()


# ---- pod script -------------------------------------------------------------

needs_bash = pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason="needs bash"
)


def _run(tmp_path, *, python3, **env):
    """Run the script with stubbed commands until it asks RunPod to delete the pod."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    sleep = shutil.which("sleep")
    for name, body in {
        "python3": python3.replace("SLEEP", sleep),
        "runpodctl": f'echo "$*" >> {calls}',
        "sleep": f"exec {sleep} 0.05",
        "ffmpeg": "exit 0", "ffprobe": "exit 0", "apt-get": "exit 0", "git": "exit 0",
        "curl": "exit 0", "sync": "exit 0",
    }.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), str(tmp_path / "ws")], start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path),
             "THEAMA_REWARD_DIR": str(tmp_path / "reward"), "THEAMA_ENV_DIR": str(tmp_path / "envs"),
             "THEAMA_TRAIN_APPROVED": "1", "RUNPOD_POD_ID": "pod123", **env},
    )
    try:
        for _ in range(200):
            if calls.exists() or proc.poll() is not None:
                break
            time.sleep(0.05)
        time.sleep(0.1)
        return calls.read_text() if calls.exists() else ""
    finally:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        proc.wait()


def _lifecycle(tmp_path):
    return (tmp_path / "ws" / "theama_v0" / "logs" / "lifecycle.log").read_text()


@needs_bash
def test_pod_is_deleted_when_a_step_fails(tmp_path):
    assert "remove pod pod123" in _run(tmp_path, python3="exit 1")
    assert "THEAMA_V0_FAILED" in _lifecycle(tmp_path)
    assert (tmp_path / "ws" / "theama_v0_pub" / "theama_v0.tgz").stat().st_size > 0  # logs saved first


@needs_bash
def test_pod_is_deleted_at_the_time_limit_even_if_install_hangs(tmp_path):
    calls = _run(tmp_path, python3="exec SLEEP 60", THEAMA_MAX_MINUTES="0")
    assert "remove pod pod123" in calls
    assert "time limit" in _lifecycle(tmp_path)


@needs_bash
def test_time_limit_survives_a_container_restart(tmp_path):
    out = tmp_path / "ws" / "theama_v0"
    out.mkdir(parents=True)
    (out / ".started-pod123").write_text(str(int(time.time()) - 781 * 60))
    assert "remove pod pod123" in _run(tmp_path, python3="exec SLEEP 60")


@needs_bash
def test_refuses_to_start_without_approval(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "THEAMA_TRAIN_APPROVED"}
    r = subprocess.run(["bash", str(SCRIPT), str(tmp_path / "ws")], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert not (tmp_path / "ws").exists()
