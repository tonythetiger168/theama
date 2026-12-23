# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for ``theama.train.joint_av_runner``.

The base runner tests exercise the complete CPU training loop.  This file
pins the module's public surface and small edge semantics: exact signatures,
dataclass defaults, config coercion, task-mix errors, checkpoint naming and
runner-local device/cond plumbing.  All tests are CPU-only and use the tiny
``StubVideoBackbone``; no weights, GPU, network, or media decoder is touched.
"""

import dataclasses
import inspect
import json
import time

import pytest
import torch

from theama.model.audio_dit import AudioDiT
from theama.train import joint_av_runner as jr
from theama.train.train_joint_av import JointAVTrainer


EXPECTED_ALL = [
    "JointAVRunnerError",
    "RunnerConfig",
    "StubVideoBackbone",
    "audio_dit_kwargs",
    "trainer_config",
    "text_dim_from_config",
    "build_cond_pooler",
    "normalize_task_mix",
    "sample_task",
    "save_checkpoint",
    "load_checkpoint",
    "latest_checkpoint",
    "JointAVRunner",
]
DIMS = dict(dim=8, layers=1, heads=2, video_dim=2, bridge_every=1, latent_dim=4)
TEXT_DIM = 6


def _audio():
    return AudioDiT(**DIMS)


def _trainer():
    audio = _audio()
    jr.build_cond_pooler(audio, TEXT_DIM)
    return JointAVTrainer(jr.StubVideoBackbone(), audio, {"phase": "bridge", "lr": 1e-3})


def _runner(tmp_path, *, batches=(), dtype="fp32", task_mix=None):
    cfg = jr.RunnerConfig(out_dir=str(tmp_path), max_steps=1, dtype=dtype, task_mix=task_mix)
    return jr.JointAVRunner(_trainer(), batches, cfg)


def _text_batch():
    return {
        "video_cond": torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]]),
        "text_mask": torch.tensor([[True, True]]),
    }


# ---------------------------------------------------------------- module face


def test_all_is_exact_and_ordered():
    assert jr.__all__ == EXPECTED_ALL
    assert type(jr.__all__) is list
    assert jr.__name__ == "theama.train.joint_av_runner"


def test_module_eager_torch_and_checkpoint_format_constant():
    assert jr.torch is torch
    assert jr.nn is torch.nn
    assert jr.CHECKPOINT_FORMAT == 1
    assert type(jr.CHECKPOINT_FORMAT) is int


@pytest.mark.parametrize("name", EXPECTED_ALL)
def test_public_members_are_defined_in_module(name):
    assert getattr(jr, name).__module__ == jr.__name__


def test_runner_error_is_runtime_error_with_exact_doc():
    assert issubclass(jr.JointAVRunnerError, RuntimeError)
    assert jr.JointAVRunnerError.__doc__ == (
        "Non-finite metrics, missing pooler, or a corrupt checkpoint."
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("audio_dit_kwargs", "(audio_cfg: 'dict') -> 'dict'"),
        ("trainer_config", "(cfg: 'dict') -> 'dict'"),
        ("text_dim_from_config", "(cfg: 'dict') -> 'int'"),
        ("build_cond_pooler", "(audio_dit: 'AudioDiT', text_dim: 'int') -> 'nn.Linear'"),
        ("normalize_task_mix", "(spec: 'dict | None') -> 'dict[str, dict[str, float]] | None'"),
        ("sample_task", "(mix: 'dict[str, float]', step: 'int', seed: 'int' = 0) -> 'str'"),
        ("latest_checkpoint", "(out_dir: 'str | Path') -> 'Path | None'"),
    ],
)
def test_helper_signatures_stringify_under_future_annotations(name, expected):
    assert str(inspect.signature(getattr(jr, name))) == expected


def test_checkpoint_function_signatures_are_exact():
    assert str(inspect.signature(jr.save_checkpoint)) == (
        "(trainer: 'JointAVTrainer', out_dir: 'str | Path', step: 'int', "
        "*, tag: 'str | None' = None) -> 'Path'"
    )
    assert str(inspect.signature(jr.load_checkpoint)) == (
        "(trainer: 'JointAVTrainer', path: 'str | Path') -> 'int'"
    )


# ------------------------------------------------------------ config plumbing


def test_audio_dit_kwargs_casts_and_defaults():
    kwargs = jr.audio_dit_kwargs({
        "dim": "32", "layers": 2.9, "heads": True, "video_dim": 4,
        "bridge_every": 2, "latent_dim": 16,
        "norm_video_kv": "False", "time_rope": 1, "qk_norm": None,
        "ignored": object(),
    })
    assert kwargs == {
        "dim": 32, "layers": 2, "heads": 1, "video_dim": 4,
        "bridge_every": 2, "latent_dim": 16,
        "norm_video_kv": True, "time_rope": True, "qk_norm": False,
    }


def test_audio_dit_kwargs_defaults_flags_off_and_missing_key_is_keyerror():
    kwargs = jr.audio_dit_kwargs({
        "dim": 8, "layers": 1, "heads": 2, "video_dim": 2,
        "bridge_every": 1, "latent_dim": 4,
    })
    assert kwargs["norm_video_kv"] is False
    assert kwargs["time_rope"] is False
    assert kwargs["qk_norm"] is False
    with pytest.raises(KeyError) as excinfo:
        jr.audio_dit_kwargs({})
    assert excinfo.value.args == ("dim",)


def test_trainer_config_copies_training_and_injects_bridge_location():
    training = {"lr": 1e-4, "cfg_dropout": 0.1}
    cfg = {"training": training, "model": {"video": {"bridge_location": "wan_blocks"}}}
    out = jr.trainer_config(cfg)
    assert out == {"lr": 1e-4, "cfg_dropout": 0.1, "bridge_location": "wan_blocks"}
    assert out is not training
    out["lr"] = 99
    assert training["lr"] == 1e-4


@pytest.mark.parametrize("bridge_location", [None, False])
def test_trainer_config_omits_none_but_preserves_false_bridge_location(bridge_location):
    cfg = {"training": {"lr": 1}, "model": {"video": {"bridge_location": bridge_location}}}
    out = jr.trainer_config(cfg)
    if bridge_location is None:
        assert "bridge_location" not in out
    else:
        assert out["bridge_location"] is False


def test_trainer_config_missing_training_and_text_dim_cast():
    with pytest.raises(KeyError) as excinfo:
        jr.trainer_config({})
    assert excinfo.value.args == ("training",)
    assert jr.text_dim_from_config({"model": {"video": {"text_dim": "4096"}}}) == 4096
    with pytest.raises(KeyError) as text_exc:
        jr.text_dim_from_config({})
    assert text_exc.value.args == ("model",)


# -------------------------------------------------------------- cond pooler


def test_build_cond_pooler_attaches_linear_module():
    audio = _audio()
    pooler = jr.build_cond_pooler(audio, TEXT_DIM)
    assert type(pooler) is torch.nn.Linear
    assert (pooler.in_features, pooler.out_features) == (TEXT_DIM, DIMS["dim"])
    assert pooler.bias is not None
    assert audio.cond_pooler is pooler
    assert dict(audio.named_children())["cond_pooler"] is pooler


def test_build_cond_pooler_casts_text_dim_and_rejects_double_attach():
    audio = _audio()
    pooler = jr.build_cond_pooler(audio, "6")
    assert pooler.in_features == 6
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.build_cond_pooler(audio, TEXT_DIM)
    assert str(excinfo.value) == "audio DiT already has a cond_pooler attached"


def test_build_cond_pooler_bad_text_dim_uses_int_constructor_error():
    with pytest.raises(ValueError) as excinfo:
        jr.build_cond_pooler(_audio(), "six")
    assert "invalid literal for int()" in str(excinfo.value)


# ---------------------------------------------------------------- task mix


def test_normalize_task_mix_none_passthrough():
    assert jr.normalize_task_mix(None) is None


def test_normalize_task_mix_flat_normalizes_in_task_order_and_copies_full():
    mix = jr.normalize_task_mix({"v2a": 3, "t2va": 1, "i2va": 0})
    assert mix == {"bridge": {"t2va": 0.25, "v2a": 0.75}, "full": {"t2va": 0.25, "v2a": 0.75}}
    assert list(mix["bridge"]) == ["t2va", "v2a"]
    assert mix["full"] == mix["bridge"]
    assert mix["full"] is not mix["bridge"]


def test_normalize_task_mix_per_phase_and_missing_phase_default():
    assert jr.normalize_task_mix({"bridge": {"v2a": 1.0}}) == {
        "bridge": {"v2a": 1.0}, "full": {"t2va": 1.0},
    }
    assert jr.normalize_task_mix({"full": {"i2va": 2}}) == {
        "bridge": {"t2va": 1.0}, "full": {"i2va": 1.0},
    }


@pytest.mark.parametrize("spec", [{}, [], 0, "mix"])
def test_normalize_task_mix_rejects_non_mapping_or_empty(spec):
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.normalize_task_mix(spec)
    assert str(excinfo.value) == "task_mix must be a non-empty mapping"


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"wat": 1}, "task_mix: unknown task 'wat'; expected one of ('t2va', 'i2va', 'v2a')"),
        ({"t2va": True}, "task_mix.t2va must be a number"),
        ({"t2va": "1"}, "task_mix.t2va must be a number"),
        ({"t2va": float("nan")}, "task_mix.t2va must be finite and >= 0"),
        ({"t2va": float("inf")}, "task_mix.t2va must be finite and >= 0"),
        ({"t2va": -1}, "task_mix.t2va must be finite and >= 0"),
        ({"t2va": 0, "v2a": 0}, "task_mix weights must sum to > 0"),
        ({"bridge": {}}, "task_mix.bridge must be a non-empty mapping"),
    ],
)
def test_normalize_task_mix_error_messages_are_exact(spec, message):
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.normalize_task_mix(spec)
    assert str(excinfo.value) == message
    assert excinfo.value.args == (message,)


def test_normalize_task_mix_unknown_extra_phase_is_treated_as_flat_task_error():
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.normalize_task_mix({"bridge": {"v2a": 1}, "zzz": 2})
    assert str(excinfo.value) == "task_mix: unknown task 'bridge'; expected one of ('t2va', 'i2va', 'v2a')"


def test_sample_task_single_entry_short_circuits_even_zero_probability():
    assert jr.sample_task({"i2va": 0.0}, 123, seed=999) == "i2va"


def test_sample_task_golden_seed_and_string_coercion():
    mix = {"t2va": 0.8, "v2a": 0.2}
    assert jr.sample_task(mix, 5, seed=3) == "v2a"
    assert jr.sample_task(mix, "5", seed="3") == "v2a"


def test_sample_task_is_replayable_and_does_not_consume_global_rng():
    mix = {"t2va": 0.8, "v2a": 0.2}
    before = torch.get_rng_state()
    first = [jr.sample_task(mix, step, seed=3) for step in range(32)]
    second = [jr.sample_task(mix, step, seed=3) for step in range(32)]
    after = torch.get_rng_state()
    assert first == second
    assert torch.equal(before, after)


def test_sample_task_empty_mix_surfaces_torch_multinomial_error():
    with pytest.raises(RuntimeError) as excinfo:
        jr.sample_task({}, 0)
    assert "cannot sample n_sample" in str(excinfo.value)


# ------------------------------------------------------------- Stub backbone


def test_stub_backbone_is_module_with_trainable_scale_by_default():
    stub = jr.StubVideoBackbone()
    assert isinstance(stub, torch.nn.Module)
    assert type(stub.scale) is torch.nn.Parameter
    assert stub.scale.requires_grad is True
    assert stub.scale.item() == pytest.approx(0.9)
    assert str(inspect.signature(jr.StubVideoBackbone.__init__)) == "(self, scale: 'float' = 0.9)"


def test_stub_predict_velocity_3d_and_ignores_cond_object():
    stub = jr.StubVideoBackbone(scale=0.5)
    tokens = torch.ones(2, 3, 4)
    out = stub.predict_velocity(tokens, torch.tensor([1.0, 2.0]), cond=object())
    assert out.shape == tokens.shape
    assert torch.equal(out[0], torch.full((3, 4), 1.5))
    assert torch.equal(out[1], torch.full((3, 4), 2.5))


def test_stub_predict_velocity_5d_broadcasts_time_and_preserves_dtype():
    stub = jr.StubVideoBackbone(scale=0.25)
    tokens = torch.ones(2, 2, 2, 2, 2, dtype=torch.float64)
    out = stub.predict_velocity(tokens, torch.tensor([0, 1]), cond=torch.zeros(2, 8))
    assert out.dtype == torch.float64
    assert torch.equal(out[0], torch.full((2, 2, 2, 2), 0.25, dtype=torch.float64))
    assert torch.equal(out[1], torch.full((2, 2, 2, 2), 1.25, dtype=torch.float64))


# --------------------------------------------------------------- RunnerConfig


def test_runner_config_dataclass_surface_and_defaults():
    assert dataclasses.is_dataclass(jr.RunnerConfig)
    params = jr.RunnerConfig.__dataclass_params__
    assert (params.frozen, params.kw_only, params.slots) == (False, False, False)
    assert jr.RunnerConfig.__match_args__ == (
        "out_dir", "max_steps", "bridge_steps", "log_every", "save_every",
        "device", "dtype", "resume", "task_mix", "task_seed",
    )
    cfg = jr.RunnerConfig("out")
    assert dataclasses.astuple(cfg) == (
        "out", 1000, None, 10, 100, "cpu", "fp32", None, None, 0,
    )


def test_runner_config_field_types_defaults_and_repr():
    fields = dataclasses.fields(jr.RunnerConfig)
    assert [f.type for f in fields] == [
        "str", "int", "int | None", "int", "int", "str", "str",
        "str | None", "dict | None", "int",
    ]
    assert [f.default for f in fields[1:]] == [1000, None, 10, 100, "cpu", "fp32", None, None, 0]
    assert repr(jr.RunnerConfig("x")) == (
        "RunnerConfig(out_dir='x', max_steps=1000, bridge_steps=None, log_every=10, "
        "save_every=100, device='cpu', dtype='fp32', resume=None, task_mix=None, task_seed=0)"
    )


def test_runner_config_is_mutable_and_unhashable():
    cfg = jr.RunnerConfig("x")
    cfg.max_steps = 2
    assert cfg.max_steps == 2
    with pytest.raises(TypeError) as excinfo:
        hash(cfg)
    assert str(excinfo.value) == "unhashable type: 'RunnerConfig'"


# -------------------------------------------------------------- checkpoints


def test_latest_checkpoint_missing_empty_numeric_and_latest_preference(tmp_path):
    assert jr.latest_checkpoint(tmp_path / "missing") is None
    assert jr.latest_checkpoint(tmp_path) is None
    first = tmp_path / "ckpt_step_000002.pt"
    second = tmp_path / "ckpt_step_000010.pt"
    first.write_bytes(b"old")
    second.write_bytes(b"new")
    assert jr.latest_checkpoint(tmp_path) == second
    latest = tmp_path / "ckpt_latest.pt"
    latest.write_bytes(b"latest")
    assert jr.latest_checkpoint(tmp_path) == latest


def test_save_checkpoint_requires_optimizer_before_writing(tmp_path):
    trainer = _trainer()
    trainer.optimizer = None
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.save_checkpoint(trainer, tmp_path, 0)
    assert str(excinfo.value) == "cannot checkpoint before the optimizer exists"
    assert list(tmp_path.iterdir()) == []


def test_save_checkpoint_names_payload_and_refreshes_latest(tmp_path):
    trainer = _trainer()
    path = jr.save_checkpoint(trainer, tmp_path, 7, tag="smoke")
    assert path == tmp_path / "ckpt_smoke_step_000007.pt"
    assert path.is_file()
    assert (tmp_path / "ckpt_latest.pt").is_file()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["format"] == 1
    assert payload["step"] == 7
    assert payload["phase"] == "bridge"
    assert payload["trainer_config"]["lr"] == 1e-3
    assert payload["trainer_config"] is not trainer.config
    assert set(payload["audio_state"]) == set(trainer.audio.state_dict())
    assert payload["optimizer_state"]["state"] == {}
    assert payload["cuda_rng_state"] is None
    assert isinstance(payload["torch_rng_state"], torch.ByteTensor)
    time.strptime(payload["saved_at"], "%Y-%m-%dT%H:%M:%SZ")


def test_save_checkpoint_no_tag_and_empty_tag_use_plain_name(tmp_path):
    trainer = _trainer()
    plain = jr.save_checkpoint(trainer, tmp_path, 3)
    empty = jr.save_checkpoint(trainer, tmp_path, 3, tag="")
    assert plain.name == "ckpt_step_000003.pt"
    assert empty.name == "ckpt_step_000003.pt"


def test_save_checkpoint_string_step_fails_at_filename_format(tmp_path):
    with pytest.raises(ValueError) as excinfo:
        jr.save_checkpoint(_trainer(), tmp_path, "7")
    assert str(excinfo.value) == "Unknown format code 'd' for object of type 'str'"
    assert list(tmp_path.iterdir()) == []


def test_load_checkpoint_rejects_bad_format_before_touching_trainer(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"format": 999}, bad)
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.load_checkpoint(object(), bad)
    assert str(excinfo.value) == f"unsupported checkpoint format in {bad}: 999"


# ------------------------------------------------------------- runner init/IO


def test_runner_init_requires_pooler_with_exact_message(tmp_path):
    audio = _audio()
    trainer = JointAVTrainer(jr.StubVideoBackbone(), audio, {"phase": "bridge"})
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.JointAVRunner(trainer, [], jr.RunnerConfig(out_dir=str(tmp_path)))
    assert str(excinfo.value) == (
        "build_cond_pooler must attach audio.cond_pooler before the runner starts"
    )


@pytest.mark.parametrize("dtype", ["fp16", "", None])
def test_runner_init_rejects_unsupported_dtype_exactly(tmp_path, dtype):
    cfg = jr.RunnerConfig(out_dir=str(tmp_path), dtype=dtype)
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        jr.JointAVRunner(_trainer(), [], cfg)
    assert str(excinfo.value) == f"unsupported dtype: {dtype}"


def test_runner_init_moves_models_and_normalizes_task_mix(tmp_path):
    task_mix = {"v2a": 3, "t2va": 1}
    runner = _runner(tmp_path / "run", dtype="bf16", task_mix=task_mix)
    assert runner.device == torch.device("cpu")
    assert runner.dtype is torch.bfloat16
    assert runner.pooler.weight.dtype is torch.bfloat16
    assert next(runner.trainer.video.parameters()).device == torch.device("cpu")
    assert runner.task_mix["bridge"] == {"t2va": 0.25, "v2a": 0.75}
    assert runner._epoch == 0
    assert runner._metrics_path == tmp_path / "run" / "metrics.jsonl"
    assert (tmp_path / "run").is_dir()


def test_cycle_replays_batches_and_counts_epochs(tmp_path):
    batches = [{"n": 1}, {"n": 2}]
    runner = _runner(tmp_path, batches=batches)
    cycle = runner._cycle()
    assert [next(cycle)["n"] for _ in range(5)] == [1, 2, 1, 2, 1]
    assert runner._epoch == 2


def test_to_device_converts_only_floating_tensors_to_runner_dtype(tmp_path):
    runner = _runner(tmp_path, dtype="bf16")
    marker = object()
    batch = {
        "float": torch.ones(2, dtype=torch.float32),
        "int": torch.ones(2, dtype=torch.int64),
        "bool": torch.ones(2, dtype=torch.bool),
        "object": marker,
    }
    moved = runner._to_device(batch)
    assert moved["float"].dtype is torch.bfloat16
    assert moved["int"].dtype is torch.int64
    assert moved["bool"].dtype is torch.bool
    assert moved["object"] is marker
    assert moved is not batch


def test_add_cond_video_branch_pools_mask_then_projects(tmp_path):
    runner = _runner(tmp_path)
    batch = _text_batch()
    runner._add_cond(batch)
    expected_pooled = batch["video_cond"].mean(dim=1)
    expected = runner.pooler(expected_pooled.to(runner.pooler.weight.dtype))
    assert batch["cond"].shape == (1, DIMS["dim"])
    assert torch.equal(batch["cond"], expected)


def test_add_cond_audio_branch_takes_priority_and_requires_audio_mask(tmp_path):
    runner = _runner(tmp_path)
    audio_text = torch.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]]])
    batch = _text_batch() | {"audio_cond_text": audio_text, "audio_text_mask": torch.tensor([[True, False]])}
    runner._add_cond(batch)
    expected = runner.pooler(audio_text[:, :1].mean(dim=1).to(runner.pooler.weight.dtype))
    assert torch.equal(batch["cond"], expected)
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        runner._add_cond({"audio_cond_text": audio_text})
    assert str(excinfo.value) == "audio_cond_text needs audio_text_mask"


def test_add_cond_missing_video_inputs_has_exact_message(tmp_path):
    runner = _runner(tmp_path)
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        runner._add_cond({})
    assert str(excinfo.value) == (
        "runner batches need video_cond + text_mask to derive cond "
        "(build the dataloader with cond_pooler=None)"
    )


def test_log_writes_sorted_json_lines_without_truncating(tmp_path):
    runner = _runner(tmp_path)
    runner._log({"z": 1, "a": True})
    runner._log({"m": None})
    lines = runner._metrics_path.read_text().splitlines()
    assert lines == ['{"a": true, "z": 1}', '{"m": null}']
    assert [json.loads(line) for line in lines] == [{"a": True, "z": 1}, {"m": None}]


def test_train_auto_resume_without_checkpoint_is_exact(tmp_path):
    runner = _runner(tmp_path)
    runner.config.resume = "auto"
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        runner.train()
    assert str(excinfo.value) == f"resume requested but no checkpoint found in {tmp_path}"


def test_train_resume_at_or_past_max_steps_is_exact(tmp_path):
    trainer = _trainer()
    ckpt = jr.save_checkpoint(trainer, tmp_path, 2)
    cfg = jr.RunnerConfig(out_dir=str(tmp_path), max_steps=2, resume=str(ckpt))
    runner = jr.JointAVRunner(_trainer(), [], cfg)
    with pytest.raises(jr.JointAVRunnerError) as excinfo:
        runner.train()
    assert str(excinfo.value) == "checkpoint step 2 already >= max_steps 2"
    resume_record = json.loads(runner._metrics_path.read_text().splitlines()[0])
    assert resume_record == {"event": "resume", "path": str(ckpt), "step": 2}
