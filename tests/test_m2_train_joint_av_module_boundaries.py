# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for ``theama.train.train_joint_av`` (M2/P1b training core).

Behavioral coverage already lives across the base suite (test_m2.py,
test_m2_av_time_alignment.py, test_m2_bridge_video_norm.py,
test_m2_cfg_dropout.py, test_m2_down_weight.py, test_m2_internal_bridge.py,
test_m2_lora.py) and the CLI boundary suite pins scripts/train_joint_av.py.
This file pins the module boundary itself: module face, TASKS, the
timestep/embedding/CFG helpers, and the JointAVTrainer config/phase/
validation edges — every value probed against the real module first
(probe-then-write discipline). All CPU with tiny tensors; no GPU, no
network, no weights.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch import nn

import theama.model.lora as lora
import theama.model.wan_adapter as wan_adapter
import theama.train.train_joint_av as tj


# --------------------------------------------------------------------------
# shape-true fakes (audio routes through its bridges so bridge-phase grads flow)
# --------------------------------------------------------------------------


class FakeAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.bridges = nn.ModuleDict(
            {"a2v": nn.Linear(4, 4), "v2a": nn.Linear(4, 4)}
        )
        self.body = nn.Linear(4, 4)

    def forward(self, audio_t, joint_tokens, cond):
        a = audio_t + self.bridges["a2v"](audio_t.mean(dim=1)).unsqueeze(1)
        return a, joint_tokens + self.bridges["v2a"](joint_tokens)


class FakeVideo(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def predict_velocity(self, tokens, t, cond):
        self.calls += 1
        return tokens + self.scale * tokens


class BareVideo(nn.Module):
    """Video backbone with neither predict_velocity nor predict_joint_velocity."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))


class JointVideo(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))
        self.joint_calls = 0

    def predict_joint_velocity(
        self, video_t, t_v, video_cond, *, audio_dit, audio_latent, audio_cond
    ):
        self.joint_calls += 1
        audio_pred = audio_latent + audio_dit.bridges["a2v"](
            audio_latent.mean(dim=1)
        ).unsqueeze(1)
        return video_t + self.scale * video_t, audio_pred


def _trainer(config=None):
    video, audio = FakeVideo(), FakeAudio()
    return tj.JointAVTrainer(video, audio, config), video, audio


def _batch(batch_size=2):
    g = torch.Generator().manual_seed(0)
    return {
        "audio_latent": torch.randn(batch_size, 3, 4, generator=g),
        "video_tokens": torch.randn(batch_size, 5, 4, generator=g),
        "cond": torch.randn(batch_size, 4, generator=g),
    }


# --------------------------------------------------------------------------
# module face
# --------------------------------------------------------------------------


def test_no_dunder_all_quirk():
    assert not hasattr(tj, "__all__")


def test_module_name_verbatim():
    assert tj.__name__ == "theama.train.train_joint_av"


def test_tasks_golden_tuple_and_type():
    assert tj.TASKS == ("t2va", "i2va", "v2a")
    assert type(tj.TASKS) is tuple


def test_eager_torch_identity():
    assert tj.torch is torch


def test_math_reexport_identity():
    assert tj.math is math


def test_functional_reexport_identity():
    assert tj.F is torch.nn.functional


@pytest.mark.parametrize(
    "name",
    [
        "inject_lora_into_audio_dit",
        "iter_lora_modules",
        "lora_parameters",
        "merge_lora",
    ],
)
def test_lora_reexport_identity(name):
    assert getattr(tj, name) is getattr(lora, name)


@pytest.mark.parametrize(
    "name",
    ["flatten_video_latents", "shared_av_time_positions", "unflatten_video_tokens"],
)
def test_wan_adapter_reexport_identity(name):
    assert getattr(tj, name) is getattr(wan_adapter, name)


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "logit_normal_sample",
            "(batch: 'int', mu: 'float' = 0.0, sigma: 'float' = 1.0, device=None, generator: 'torch.Generator | None' = None) -> 'torch.Tensor'",
        ),
        ("_time_view", "(t: 'torch.Tensor', x: 'torch.Tensor') -> 'torch.Tensor'"),
        (
            "flow_match_pair",
            "(x: 'torch.Tensor', noise: 'torch.Tensor', t: 'torch.Tensor') -> 'tuple[torch.Tensor, torch.Tensor]'",
        ),
        (
            "flow_matching_loss",
            "(model_velocity: 'torch.Tensor', x1: 'torch.Tensor', x0_noise: 'torch.Tensor', t: 'torch.Tensor') -> 'torch.Tensor'",
        ),
        (
            "sinusoidal_time_embedding",
            "(t: 'torch.Tensor', dim: 'int', scale: 'float' = 1000.0) -> 'torch.Tensor'",
        ),
        (
            "sample_cfg_drop_mask",
            "(batch: 'int', drop_prob: 'float', device=None, generator: 'torch.Generator | None' = None) -> 'torch.Tensor'",
        ),
        (
            "apply_cfg_dropout",
            "(cond: 'torch.Tensor', drop_mask: 'torch.Tensor', null_cond: 'torch.Tensor | None' = None) -> 'torch.Tensor'",
        ),
    ],
)
def test_function_signatures_verbatim(name, expected):
    assert str(inspect.signature(getattr(tj, name))) == expected


def test_trainer_method_signatures_verbatim():
    assert (
        str(inspect.signature(tj.JointAVTrainer.__init__))
        == "(self, video_backbone, audio_dit, config: 'dict | None' = None)"
    )
    assert (
        str(inspect.signature(tj.JointAVTrainer.set_phase))
        == "(self, phase: 'str') -> 'None'"
    )
    assert (
        str(inspect.signature(tj.JointAVTrainer.train_step))
        == "(self, batch: 'dict[str, torch.Tensor]') -> 'dict[str, float]'"
    )
    assert (
        str(inspect.signature(tj.JointAVTrainer._condition))
        == "(self, cond: 'torch.Tensor', t: 'torch.Tensor') -> 'torch.Tensor'"
    )


# --------------------------------------------------------------------------
# logit_normal_sample
# --------------------------------------------------------------------------


def test_logit_normal_seeded_golden():
    g = torch.Generator().manual_seed(42)
    out = tj.logit_normal_sample(4, generator=g)
    assert out.shape == (4,)
    assert out.dtype == torch.float32
    assert bool(((out > 0) & (out < 1)).all())
    torch.testing.assert_close(
        out,
        torch.tensor(
            [
                0.5833863615989685,
                0.5321578979492188,
                0.5583485364913940,
                0.5573300123214722,
            ]
        ),
    )


def test_logit_normal_generator_reproducible():
    a = tj.logit_normal_sample(4, generator=torch.Generator().manual_seed(42))
    b = tj.logit_normal_sample(4, generator=torch.Generator().manual_seed(42))
    assert torch.equal(a, b)


@pytest.mark.parametrize(
    "mu, expected",
    [(0.0, 0.5), (2.0, 0.8807970285415649)],
)
def test_logit_normal_sigma_zero_collapses_to_sigmoid_mu(mu, expected):
    out = tj.logit_normal_sample(3, mu=mu, sigma=0.0)
    torch.testing.assert_close(out, torch.full((3,), expected))


def test_logit_normal_batch_zero_empty():
    out = tj.logit_normal_sample(0)
    assert out.shape == (0,)


# --------------------------------------------------------------------------
# _time_view / flow_match_pair / flow_matching_loss
# --------------------------------------------------------------------------


def test_time_view_reshapes_and_casts():
    t = torch.tensor([0.1, 0.2], dtype=torch.float64)
    x3 = torch.zeros(2, 3, 4)
    x5 = torch.zeros(2, 3, 4, 5, 6, dtype=torch.float64)
    v3 = tj._time_view(t, x3)
    v5 = tj._time_view(t, x5)
    assert v3.shape == (2, 1, 1)
    assert v3.dtype == torch.float32
    assert v5.shape == (2, 1, 1, 1, 1)
    assert v5.dtype == torch.float64


def test_flow_match_pair_golden():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    noise = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    t = torch.tensor([0.0, 1.0])
    x_t, v = tj.flow_match_pair(x, noise, t)
    assert x_t.tolist() == [[1.0, 2.0], [1.0, 1.0]]
    assert v.tolist() == [[-1.0, -2.0], [-2.0, -3.0]]


def test_flow_match_pair_endpoints():
    x = torch.full((2, 2), 3.0)
    noise = torch.full((2, 2), 7.0)
    x_t0, _ = tj.flow_match_pair(x, noise, torch.zeros(2))
    x_t1, _ = tj.flow_match_pair(x, noise, torch.ones(2))
    assert torch.equal(x_t0, x)
    assert torch.equal(x_t1, noise)


def test_flow_match_pair_shape_mismatch_verbatim():
    with pytest.raises(ValueError) as excinfo:
        tj.flow_match_pair(torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2))
    assert (
        str(excinfo.value)
        == "data/noise shape mismatch: torch.Size([2, 3]) vs torch.Size([2, 4])"
    )


@pytest.mark.parametrize(
    "t_shape, expected",
    [
        ((3,), "t must have shape (2,), got (3,)"),
        ((2, 1), "t must have shape (2,), got (2, 1)"),
    ],
)
def test_flow_match_pair_bad_t_verbatim(t_shape, expected):
    with pytest.raises(ValueError) as excinfo:
        tj.flow_match_pair(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(*t_shape))
    assert str(excinfo.value) == expected


def test_flow_matching_loss_perfect_prediction_is_zero():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    noise = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    t = torch.tensor([0.0, 1.0])
    loss = tj.flow_matching_loss(noise - x, x, noise, t)
    assert loss.item() == 0.0


# --------------------------------------------------------------------------
# sinusoidal_time_embedding
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [0, 1, -4])
def test_sinusoidal_dim_floor_verbatim(dim):
    with pytest.raises(ValueError) as excinfo:
        tj.sinusoidal_time_embedding(torch.zeros(1), dim)
    assert str(excinfo.value) == "time embedding dim must be >= 2"


def test_sinusoidal_dim_two_golden():
    emb = tj.sinusoidal_time_embedding(torch.tensor([0.0, 1.0]), 2)
    assert emb.shape == (2, 2)
    assert emb.dtype == torch.float32
    assert emb[0].tolist() == [0.0, 1.0]
    torch.testing.assert_close(
        emb[1], torch.tensor([math.sin(1000.0), math.cos(1000.0)])
    )


def test_sinusoidal_odd_dim_zero_padded():
    emb = tj.sinusoidal_time_embedding(torch.tensor([0.5]), 3)
    assert emb.shape == (1, 3)
    assert emb[0, 2].item() == 0.0
    torch.testing.assert_close(
        emb[0, :2],
        torch.tensor([math.sin(500.0), math.cos(500.0)]),
    )


def test_sinusoidal_frequency_ladder_golden():
    emb = tj.sinusoidal_time_embedding(torch.tensor([1.0]), 4)
    freq1 = math.exp(-math.log(10000.0) / 2)
    torch.testing.assert_close(
        emb[0],
        torch.tensor(
            [
                math.sin(1000.0),
                math.sin(1000.0 * freq1),
                math.cos(1000.0),
                math.cos(1000.0 * freq1),
            ]
        ),
    )


def test_sinusoidal_detaches_input():
    t = torch.tensor([0.5], requires_grad=True)
    emb = tj.sinusoidal_time_embedding(t, 4)
    assert emb.requires_grad is False


def test_sinusoidal_output_always_float32():
    emb = tj.sinusoidal_time_embedding(
        torch.tensor([0.25], dtype=torch.float64), 4
    )
    assert emb.dtype == torch.float32


def test_sinusoidal_scale_override_golden():
    emb = tj.sinusoidal_time_embedding(torch.tensor([1.0]), 2, scale=1.0)
    torch.testing.assert_close(emb[0], torch.tensor([math.sin(1.0), math.cos(1.0)]))


# --------------------------------------------------------------------------
# sample_cfg_drop_mask
# --------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [0, -2])
def test_drop_mask_batch_floor_verbatim(batch):
    with pytest.raises(ValueError) as excinfo:
        tj.sample_cfg_drop_mask(batch, 0.5)
    assert str(excinfo.value) == f"batch must be >= 1, got {batch}"


@pytest.mark.parametrize("p", [-0.1, 1.5])
def test_drop_mask_probability_range_verbatim(p):
    with pytest.raises(ValueError) as excinfo:
        tj.sample_cfg_drop_mask(2, p)
    assert (
        str(excinfo.value)
        == f"cfg drop probability must be in [0, 1], got {p}"
    )


def test_drop_mask_probability_message_echoes_original_repr():
    with pytest.raises(ValueError) as excinfo:
        tj.sample_cfg_drop_mask(2, "1.5")
    assert str(excinfo.value) == "cfg drop probability must be in [0, 1], got 1.5"


@pytest.mark.parametrize(
    "p, expected",
    [(0, [False] * 5), (1, [True] * 5), (True, [True] * 3)],
)
def test_drop_mask_short_circuits(p, expected):
    mask = tj.sample_cfg_drop_mask(len(expected), p)
    assert mask.dtype == torch.bool
    assert mask.tolist() == expected


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_drop_mask_short_circuits_do_not_touch_rng(p):
    probe = torch.rand(3, generator=torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(7)
    tj.sample_cfg_drop_mask(10, p, generator=g)
    after = torch.rand(3, generator=g)
    assert torch.equal(probe, after)


def test_drop_mask_seeded_golden_matches_rand_lt_p():
    mask = tj.sample_cfg_drop_mask(8, 0.5, generator=torch.Generator().manual_seed(123))
    raw = torch.rand(8, generator=torch.Generator().manual_seed(123))
    assert mask.tolist() == [True, False, True, False, True, False, True, True]
    assert mask.tolist() == (raw < 0.5).tolist()


# --------------------------------------------------------------------------
# apply_cfg_dropout
# --------------------------------------------------------------------------


_COND = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
_MASK = torch.tensor([False, True, False])


def test_apply_dropout_default_null_zeroes_rows():
    out = tj.apply_cfg_dropout(_COND, _MASK)
    assert out.tolist() == [[1.0, 2.0], [0.0, 0.0], [5.0, 6.0]]


def test_apply_dropout_all_false_returns_identity_no_copy():
    out = tj.apply_cfg_dropout(_COND, torch.tensor([False, False, False]))
    assert out is _COND


@pytest.mark.parametrize(
    "null, row",
    [
        (torch.tensor([9.0, 8.0]), [9.0, 8.0]),
        (torch.tensor([[7.0, 6.0]]), [7.0, 6.0]),
    ],
)
def test_apply_dropout_null_cond_shapes(null, row):
    out = tj.apply_cfg_dropout(_COND, _MASK, null_cond=null)
    assert out[1].tolist() == row
    assert out[0].tolist() == [1.0, 2.0]


def test_apply_dropout_multi_row_expand():
    out = tj.apply_cfg_dropout(_COND, torch.tensor([True, True, False]))
    assert out.tolist() == [[0.0, 0.0], [0.0, 0.0], [5.0, 6.0]]


def test_apply_dropout_clone_isolation():
    cond = _COND.clone()
    out = tj.apply_cfg_dropout(cond, _MASK)
    out[0, 0] = 999.0
    assert cond[0, 0].item() == 1.0


def test_apply_dropout_null_cond_dtype_cast():
    out = tj.apply_cfg_dropout(
        _COND, _MASK, null_cond=torch.tensor([1.5, 2.5], dtype=torch.float64)
    )
    assert out.dtype == torch.float32
    assert out[1].tolist() == [1.5, 2.5]


@pytest.mark.parametrize(
    "cond, expected",
    [
        (torch.zeros(3), "cond must be 2-D, got (3,)"),
        (torch.zeros(2, 3, 4), "cond must be 2-D, got (2, 3, 4)"),
    ],
)
def test_apply_dropout_cond_ndim_verbatim(cond, expected):
    with pytest.raises(ValueError) as excinfo:
        tj.apply_cfg_dropout(cond, torch.zeros(cond.shape[0], dtype=torch.bool))
    assert str(excinfo.value) == expected


@pytest.mark.parametrize(
    "mask",
    [[True, False, True], torch.tensor([0, 1, 0])],
)
def test_apply_dropout_non_bool_mask_type_error(mask):
    with pytest.raises(TypeError) as excinfo:
        tj.apply_cfg_dropout(_COND, mask)
    assert str(excinfo.value) == "drop mask must be a bool tensor"


@pytest.mark.parametrize(
    "mask, expected",
    [
        (
            torch.tensor([[True, False, True]]),
            "drop mask must have shape (3,), got (1, 3)",
        ),
        (torch.tensor([True, False]), "drop mask must have shape (3,), got (2,)"),
    ],
)
def test_apply_dropout_mask_shape_verbatim(mask, expected):
    with pytest.raises(ValueError) as excinfo:
        tj.apply_cfg_dropout(_COND, mask)
    assert str(excinfo.value) == expected


@pytest.mark.parametrize(
    "null, expected",
    [
        (
            torch.zeros(3),
            "null_cond must have shape (D,) or (1,D) with D=2, got (3,)",
        ),
        (
            torch.zeros(1, 1, 2),
            "null_cond must have shape (D,) or (1,D) with D=2, got (1, 1, 2)",
        ),
    ],
)
def test_apply_dropout_null_cond_shape_verbatim(null, expected):
    with pytest.raises(ValueError) as excinfo:
        tj.apply_cfg_dropout(_COND, _MASK, null_cond=null)
    assert str(excinfo.value) == expected


def test_apply_dropout_null_cond_2xD_slips_validation_then_torch_runtime_error():
    # (2, D) passes the ndim/last-dim gate, then reshape(1, -1) -> (1, 2D)
    # breaks the indexed assignment — pinned as observed torch RuntimeError.
    with pytest.raises(RuntimeError, match="shape mismatch"):
        tj.apply_cfg_dropout(_COND, _MASK, null_cond=torch.zeros(2, 2))


# --------------------------------------------------------------------------
# JointAVTrainer: config / phases / optimizer
# --------------------------------------------------------------------------


def test_trainer_default_config_golden():
    trainer, _, _ = _trainer()
    assert trainer.config == {
        "phase": "bridge",
        "lr": 1e-4,
        "weight_decay": 0.01,
        "audio_loss_weight": 1.0,
        "video_loss_weight": 1.0,
        "max_grad_norm": 1.0,
        "mu": 0.0,
        "sigma": 1.0,
        "time_scale": 1000.0,
        "bridge_lora_rank": 0,
        "bridge_lora_alpha": None,
        "bridge_location": "latent_pre_backbone",
        "cfg_dropout": 0.0,
    }
    assert trainer.phase == "bridge"


def test_trainer_config_override_and_passthrough():
    trainer, _, _ = _trainer({"lr": 1e-3, "weight_decay": 0.5, "custom_key": "x"})
    assert trainer.config["lr"] == 1e-3
    assert trainer.config["weight_decay"] == 0.5
    assert trainer.config["custom_key"] == "x"


def test_trainer_optimizer_adamw_hyperparams_float_coerced():
    trainer, _, _ = _trainer()
    group = trainer.optimizer.param_groups[0]
    assert type(trainer.optimizer).__name__ == "AdamW"
    assert group["lr"] == 1e-4
    assert group["weight_decay"] == 0.01
    assert type(group["lr"]) is float


def test_trainer_unknown_bridge_location_verbatim():
    with pytest.raises(ValueError) as excinfo:
        _trainer({"bridge_location": "nope"})
    assert str(excinfo.value) == "unknown M2 bridge_location: nope"


@pytest.mark.parametrize("value", [-0.5, 1.5])
def test_trainer_cfg_dropout_range_verbatim(value):
    with pytest.raises(ValueError) as excinfo:
        _trainer({"cfg_dropout": value})
    assert str(excinfo.value) == f"cfg_dropout must be in [0, 1], got {value}"


def test_trainer_unknown_phase_verbatim():
    with pytest.raises(ValueError) as excinfo:
        _trainer({"phase": "weird"})
    assert str(excinfo.value) == "unknown M2 training phase: weird"


def test_set_phase_unknown_verbatim():
    trainer, _, _ = _trainer()
    with pytest.raises(ValueError) as excinfo:
        trainer.set_phase("sideways")
    assert str(excinfo.value) == "unknown M2 training phase: sideways"


def test_bridge_phase_freezes_video_and_audio_body():
    trainer, video, audio = _trainer()
    assert all(not p.requires_grad for p in video.parameters())
    assert all(not p.requires_grad for p in audio.body.parameters())
    assert all(p.requires_grad for p in audio.bridges.parameters())
    bridge_ptrs = {p.data_ptr() for p in audio.bridges.parameters()}
    assert {p.data_ptr() for p in trainer._trainable_params} == bridge_ptrs


def test_full_phase_trains_all_audio_params():
    trainer, _, audio = _trainer()
    trainer.set_phase("full")
    assert trainer.phase == "full"
    assert trainer.config["phase"] == "full"
    assert all(p.requires_grad for p in audio.parameters())
    assert all(not p.requires_grad for p in trainer.video.parameters())
    assert {p.data_ptr() for p in trainer._trainable_params} == {
        p.data_ptr() for p in audio.parameters()
    }


def test_phase_switch_rebuilds_optimizer():
    trainer, _, _ = _trainer()
    first = trainer.optimizer
    trainer.set_phase("full")
    assert trainer.optimizer is not first
    assert type(trainer.optimizer).__name__ == "AdamW"
    trainer.set_phase("bridge")
    assert trainer.optimizer is not first


def test_empty_bridges_no_trainable_params_verbatim():
    class EmptyAudio(nn.Module):
        def __init__(self):
            super().__init__()
            self.bridges = nn.ModuleDict({})

    with pytest.raises(ValueError) as excinfo:
        tj.JointAVTrainer(FakeVideo(), EmptyAudio())
    assert (
        str(excinfo.value)
        == "bridge phase has no trainable parameters; check bridge schedule"
    )


# --------------------------------------------------------------------------
# JointAVTrainer.train_step edges
# --------------------------------------------------------------------------


def test_train_step_return_contract_golden():
    trainer, video, _ = _trainer()
    out = trainer.train_step(_batch())
    assert list(out) == [
        "loss",
        "audio_loss",
        "video_loss",
        "grad_norm",
        "t_audio_mean",
        "t_video_mean",
        "cfg_dropped",
        "task_id",
    ]
    assert all(type(v) is float for v in out.values())
    assert out["task_id"] == 0.0
    assert video.calls == 1


@pytest.mark.parametrize(
    "batch, expected",
    [
        (
            {"video_tokens": torch.randn(2, 5, 4), "cond": torch.randn(2, 4)},
            "missing M2 batch keys: ['audio_latent']",
        ),
        (
            {},
            "missing M2 batch keys: ['audio_latent', 'cond', 'video_tokens']",
        ),
        (
            {"cond": torch.randn(2, 4)},
            "missing M2 batch keys: ['audio_latent', 'video_tokens']",
        ),
    ],
)
def test_train_step_missing_keys_sorted_verbatim(batch, expected):
    trainer, _, _ = _trainer()
    with pytest.raises(KeyError) as excinfo:
        trainer.train_step(batch)
    assert excinfo.value.args[0] == expected


def test_train_step_optimizer_none_runtime_error():
    trainer, _, _ = _trainer()
    trainer.optimizer = None
    with pytest.raises(RuntimeError) as excinfo:
        trainer.train_step(_batch())
    assert str(excinfo.value) == "optimizer is not initialized"


def test_train_step_batch_size_mismatch_verbatim():
    trainer, _, _ = _trainer()
    batch = _batch()
    batch["video_tokens"] = torch.randn(3, 5, 4)
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step(batch)
    assert str(excinfo.value) == "audio, video and cond batch sizes must match"


_NDIM_MSG = "expected audio tokens to be 3-D, video to be 3-D/5-D and cond to be 2-D"


@pytest.mark.parametrize(
    "key, value",
    [
        ("audio_latent", torch.randn(2, 4)),
        ("video_tokens", torch.randn(2, 4)),
        ("cond", torch.randn(2, 4, 1)),
    ],
)
def test_train_step_ndim_verbatim(key, value):
    trainer, _, _ = _trainer()
    batch = {**_batch(), key: value}
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step(batch)
    assert str(excinfo.value) == _NDIM_MSG


@pytest.mark.parametrize(
    "video_cond",
    [torch.randn(2, 7), torch.randn(3, 7, 4)],
)
def test_train_step_video_cond_shape_verbatim(video_cond):
    trainer, _, _ = _trainer()
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step({**_batch(), "video_cond": video_cond})
    assert str(excinfo.value) == "expected video_cond to have shape (B,L,D)"


def test_train_step_unknown_task_verbatim():
    trainer, _, _ = _trainer()
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step({**_batch(), "task": "nope"})
    assert (
        str(excinfo.value)
        == "unknown M2 task 'nope'; expected one of ('t2va', 'i2va', 'v2a')"
    )


@pytest.mark.parametrize(
    "video",
    [
        torch.randn(2, 5, 4),  # 3-D tokens
        torch.randn(2, 4, 1, 3, 3),  # F < 2
    ],
)
def test_train_step_i2va_requires_5d_f2_verbatim(video):
    trainer, _, _ = _trainer()
    batch = {**_batch(), "task": "i2va", "video_tokens": video}
    if video.ndim == 5:
        batch["video_noise"] = torch.randn_like(video)
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step(batch)
    assert (
        str(excinfo.value) == "i2va needs Wan latents (B,C,F,H,W) with F >= 2"
    )


def test_train_step_v2a_skips_frozen_backbone():
    trainer, video, _ = _trainer()
    out = trainer.train_step({**_batch(), "task": "v2a"})
    assert out["task_id"] == 2.0
    assert out["video_loss"] == 0.0
    assert out["t_video_mean"] == 0.0
    assert video.calls == 0


def test_train_step_i2va_5d_task_id():
    trainer, video, _ = _trainer()
    batch = {
        "audio_latent": torch.randn(2, 3, 4),
        "video_tokens": torch.randn(2, 4, 4, 2, 2),
        "cond": torch.randn(2, 4),
        "task": "i2va",
    }
    out = trainer.train_step(batch)
    assert out["task_id"] == 1.0
    assert video.calls == 1


@pytest.mark.parametrize(
    "weight",
    [[1.0, 1.0], torch.ones(3), torch.ones(2, 1)],
)
def test_train_step_weight_shape_verbatim(weight):
    trainer, _, _ = _trainer()
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step({**_batch(), "weight": weight})
    assert str(excinfo.value) == "expected weight to be a (B,) tensor"


@pytest.mark.parametrize(
    "weight",
    [
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.5, 1.0]),
        torch.tensor([-0.5, 1.0]),
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([float("inf"), 1.0]),
    ],
)
def test_train_step_weight_range_verbatim(weight):
    trainer, _, _ = _trainer()
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step({**_batch(), "weight": weight})
    assert str(excinfo.value) == "weight values must be finite and in (0, 1]"


def test_train_step_weight_valid_keeps_return_contract():
    trainer, _, _ = _trainer()
    out = trainer.train_step({**_batch(), "weight": torch.tensor([0.5, 1.0])})
    assert list(out) == [
        "loss",
        "audio_loss",
        "video_loss",
        "grad_norm",
        "t_audio_mean",
        "t_video_mean",
        "cfg_dropped",
        "task_id",
    ]


def test_train_step_cfg_drop_mask_override_counted():
    trainer, _, _ = _trainer()
    out = trainer.train_step(
        {**_batch(), "cfg_drop_mask": torch.tensor([True, False])}
    )
    assert out["cfg_dropped"] == 1.0


def test_train_step_wan_blocks_requires_5d_verbatim():
    trainer = tj.JointAVTrainer(
        FakeVideo(), FakeAudio(), {"bridge_location": "wan_blocks"}
    )
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step(_batch())
    assert (
        str(excinfo.value) == "wan_blocks bridging requires Wan latents (B,C,F,H,W)"
    )


def test_train_step_wan_blocks_requires_adapter_type_error():
    trainer = tj.JointAVTrainer(
        BareVideo(), FakeAudio(), {"bridge_location": "wan_blocks"}
    )
    batch = {
        "audio_latent": torch.randn(2, 3, 4),
        "video_tokens": torch.randn(2, 4, 3, 2, 2),
        "cond": torch.randn(2, 4),
    }
    with pytest.raises(TypeError) as excinfo:
        trainer.train_step(batch)
    assert (
        str(excinfo.value) == "wan_blocks requires a WanVideoAdapter video backbone"
    )


def test_train_step_wan_blocks_happy_path_calls_joint_velocity():
    video = JointVideo()
    trainer = tj.JointAVTrainer(
        video, FakeAudio(), {"bridge_location": "wan_blocks"}
    )
    batch = {
        "audio_latent": torch.randn(2, 3, 4),
        "video_tokens": torch.randn(2, 4, 4, 2, 2),
        "cond": torch.randn(2, 4),
    }
    out = trainer.train_step(batch)
    assert video.joint_calls == 1
    assert list(out) == [
        "loss",
        "audio_loss",
        "video_loss",
        "grad_norm",
        "t_audio_mean",
        "t_video_mean",
        "cfg_dropped",
        "task_id",
    ]


def test_train_step_missing_predict_velocity_type_error():
    trainer = tj.JointAVTrainer(BareVideo(), FakeAudio())
    with pytest.raises(TypeError) as excinfo:
        trainer.train_step(_batch())
    assert (
        str(excinfo.value)
        == "video backbone must implement predict_velocity(tokens, t, cond)"
    )


def test_train_step_time_rope_requires_5d_verbatim():
    audio = FakeAudio()
    audio.time_rope = True
    trainer = tj.JointAVTrainer(FakeVideo(), audio)
    with pytest.raises(ValueError) as excinfo:
        trainer.train_step(_batch())
    assert (
        str(excinfo.value)
        == "time_rope needs Wan latents (B,C,F,H,W) to build the A/V timeline"
    )
