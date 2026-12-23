# SPDX-License-Identifier: Apache-2.0
"""Boundary contract tests for theama.model.wan_adapter (M2 joint A/V line).

Pure CPU, stdlib + torch only: no diffusers import, no weight download, no
network, no ffmpeg. All expected values were probed against the real module
before drafting (first-measure-then-write discipline). Doubles are shape-true
fakes; the frozen-backbone and hook-lifecycle contracts are pinned verbatim.
"""

import dataclasses
import inspect
from types import SimpleNamespace

import pytest
import torch

from theama.inference import config as inference_config
from theama.model import rope3d
from theama.model import wan_adapter as m
from theama.model.wan_adapter import (
    WAN_ADAPTER_SPECS,
    WanAdapterSpec,
    WanVideoAdapter,
    flatten_video_latents,
    get_wan_adapter_spec,
    scale_wan_timestep,
    select_wan_bridge_blocks,
    shared_av_time_positions,
    unflatten_video_tokens,
)


def _spec(image_conditioned: bool = False) -> WanAdapterSpec:
    return WanAdapterSpec(
        "tiny", "x/tiny", latent_channels=2, text_dim=4,
        image_conditioned=image_conditioned,
    )


def _h(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, 2, 3, 2, 2)


def _tx(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, 5, 4)


# ---------------------------------------------------------------- module face


def test_module_all_golden_list():
    assert m.__all__ == [
        "WanAdapterSpec",
        "WAN_ADAPTER_SPECS",
        "WanVideoAdapter",
        "flatten_video_latents",
        "shared_av_time_positions",
        "get_wan_adapter_spec",
        "scale_wan_timestep",
        "select_wan_bridge_blocks",
        "unflatten_video_tokens",
    ]
    assert type(m.__all__) is list


def test_module_name():
    assert m.__name__ == "theama.model.wan_adapter"


def test_module_eager_torch_import():
    assert m.torch is torch


def test_rope3d_reexport_identity():
    assert m.audio_token_time_positions is rope3d.audio_token_time_positions
    assert m.video_token_time_positions is rope3d.video_token_time_positions


def test_config_reexport_identity():
    assert m.T2V_A14B is inference_config.T2V_A14B
    assert m.I2V_A14B is inference_config.I2V_A14B
    assert m.TI2V_5B is inference_config.TI2V_5B


def test_dataclass_reexport_identity():
    assert m.dataclass is dataclasses.dataclass


@pytest.mark.parametrize(
    "name",
    [
        "WanAdapterSpec",
        "WanVideoAdapter",
        "flatten_video_latents",
        "shared_av_time_positions",
        "get_wan_adapter_spec",
        "scale_wan_timestep",
        "select_wan_bridge_blocks",
        "unflatten_video_tokens",
    ],
)
def test_module_members_module_attr(name):
    assert getattr(m, name).__module__ == "theama.model.wan_adapter"


# ---------------------------------------------------------------- spec record


def test_spec_is_frozen_dataclass():
    assert dataclasses.is_dataclass(WanAdapterSpec)
    assert WanAdapterSpec.__dataclass_params__.frozen is True


def test_spec_field_names_and_order():
    assert [f.name for f in dataclasses.fields(WanAdapterSpec)] == [
        "name",
        "repo_id",
        "latent_channels",
        "text_dim",
        "timestep_scale",
        "image_conditioned",
        "subfolder",
    ]


@pytest.mark.parametrize(
    "field_name,type_repr",
    [
        ("name", "str"),
        ("repo_id", "str"),
        ("latent_channels", "int"),
        ("text_dim", "int"),
        ("timestep_scale", "int"),
        ("image_conditioned", "bool"),
        ("subfolder", "str"),
    ],
)
def test_spec_field_types_stringified(field_name, type_repr):
    fields = {f.name: f for f in dataclasses.fields(WanAdapterSpec)}
    assert fields[field_name].type == type_repr


def test_spec_required_fields_have_no_default():
    fields = {f.name: f for f in dataclasses.fields(WanAdapterSpec)}
    for name in ("name", "repo_id", "latent_channels"):
        assert fields[name].default is dataclasses.MISSING
        assert fields[name].default_factory is dataclasses.MISSING


def test_spec_default_values_golden():
    spec = WanAdapterSpec("a", "b", 16)
    assert spec.text_dim == 4096
    assert spec.timestep_scale == 1000
    assert spec.image_conditioned is False
    assert spec.subfolder == "transformer"


def test_spec_init_signature_stringified():
    assert str(inspect.signature(WanAdapterSpec.__init__)) == (
        "(self, name: 'str', repo_id: 'str', latent_channels: 'int', "
        "text_dim: 'int' = 4096, timestep_scale: 'int' = 1000, "
        "image_conditioned: 'bool' = False, subfolder: 'str' = 'transformer')"
        " -> None"
    )


def test_spec_missing_args_typeerror_verbatim():
    with pytest.raises(TypeError) as excinfo:
        WanAdapterSpec("x")
    assert str(excinfo.value) == (
        "WanAdapterSpec.__init__() missing 2 required positional arguments: "
        "'repo_id' and 'latent_channels'"
    )


def test_spec_frozen_assignment_verbatim():
    spec = WanAdapterSpec("a", "b", 16)
    with pytest.raises(dataclasses.FrozenInstanceError) as excinfo:
        spec.name = "z"
    assert str(excinfo.value) == "cannot assign to field 'name'"


def test_spec_equality_and_hash_by_value():
    a = WanAdapterSpec("a", "b", 16)
    b = WanAdapterSpec("a", "b", 16)
    assert a == b
    assert hash(a) == hash(b)
    assert a != WanAdapterSpec("a", "b", 17)


def test_spec_positional_construction_order():
    spec = WanAdapterSpec("n", "r", 48, 8, 7, True, "sub")
    assert (spec.name, spec.repo_id, spec.latent_channels) == ("n", "r", 48)
    assert (spec.text_dim, spec.timestep_scale) == (8, 7)
    assert (spec.image_conditioned, spec.subfolder) == (True, "sub")


# ---------------------------------------------------------------- registry


def test_registry_type_and_key_order():
    assert type(WAN_ADAPTER_SPECS) is dict
    assert list(WAN_ADAPTER_SPECS.keys()) == ["t2v-a14b", "i2v-a14b", "ti2v-5b"]


@pytest.mark.parametrize(
    "name,repo_id,channels,image_conditioned",
    [
        ("t2v-a14b", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", 16, False),
        ("i2v-a14b", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", 16, True),
        ("ti2v-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", 48, False),
    ],
)
def test_registry_specs_golden(name, repo_id, channels, image_conditioned):
    spec = WAN_ADAPTER_SPECS[name]
    assert (spec.name, spec.repo_id) == (name, repo_id)
    assert spec.latent_channels == channels
    assert spec.text_dim == 4096
    assert spec.timestep_scale == 1000
    assert spec.image_conditioned is image_conditioned
    assert spec.subfolder == "transformer"


def test_registry_key_matches_spec_name():
    assert all(key == spec.name for key, spec in WAN_ADAPTER_SPECS.items())


def test_get_spec_identity_passthrough():
    assert get_wan_adapter_spec("t2v-a14b") is WAN_ADAPTER_SPECS["t2v-a14b"]


def test_get_spec_signature_stringified():
    assert str(inspect.signature(get_wan_adapter_spec)) == (
        "(name: 'str') -> 'WanAdapterSpec'"
    )


def test_get_spec_unknown_verbatim_and_suppressed():
    with pytest.raises(ValueError) as excinfo:
        get_wan_adapter_spec("nope")
    assert str(excinfo.value) == (
        "unknown Wan adapter 'nope'; "
        "registered: ['i2v-a14b', 't2v-a14b', 'ti2v-5b']"
    )
    assert excinfo.value.__suppress_context__ is True


def test_get_spec_case_sensitive():
    with pytest.raises(ValueError) as excinfo:
        get_wan_adapter_spec("T2V-A14B")
    assert "unknown Wan adapter 'T2V-A14B'" in str(excinfo.value)


def test_get_spec_int_input_repr_echo():
    with pytest.raises(ValueError) as excinfo:
        get_wan_adapter_spec(42)
    assert str(excinfo.value).startswith("unknown Wan adapter 42; registered:")


# ---------------------------------------------------------------- flatten


def test_flatten_output_shape():
    assert tuple(flatten_video_latents(torch.zeros(2, 3, 4, 5, 6)).shape) == (2, 120, 3)


def test_flatten_token_order_golden():
    x = torch.arange(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2, 2)
    tokens = flatten_video_latents(x)
    assert tokens.shape[1] == 8
    assert tokens[0, 0, :].tolist() == [0.0, 8.0, 16.0]
    assert tokens[0, 1, :].tolist() == [1.0, 9.0, 17.0]
    assert tokens[1, -1, :].tolist() == [31.0, 39.0, 47.0]


def test_flatten_preserves_grad():
    tokens = flatten_video_latents(torch.zeros(1, 2, 1, 1, 1, requires_grad=True))
    assert tokens.requires_grad is True


def test_flatten_output_not_contiguous():
    x = torch.zeros(2, 3, 2, 2, 2)
    assert flatten_video_latents(x).is_contiguous() is False


@pytest.mark.parametrize(
    "shape",
    [(2, 3, 4, 5), (2, 3), (2, 3, 4, 5, 6, 7)],
)
def test_flatten_rejects_non_5d_verbatim(shape):
    with pytest.raises(ValueError) as excinfo:
        flatten_video_latents(torch.zeros(*shape))
    assert str(excinfo.value) == (
        f"expected Wan latents (B,C,F,H,W), got {tuple(shape)}"
    )


def test_flatten_signature_stringified():
    assert str(inspect.signature(flatten_video_latents)) == (
        "(hidden_states: 'torch.Tensor') -> 'torch.Tensor'"
    )


# ---------------------------------------------------------------- unflatten


def test_unflatten_roundtrip_identity():
    x = torch.arange(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2, 2)
    restored = unflatten_video_tokens(flatten_video_latents(x), (2, 3, 2, 2, 2))
    assert torch.equal(restored, x)


def test_unflatten_preserves_grad():
    out = unflatten_video_tokens(torch.zeros(1, 1, 1, requires_grad=True), (1, 1, 1, 1, 1))
    assert out.requires_grad is True


@pytest.mark.parametrize("latent_shape", [(2, 3, 2, 2), (2, 3, 2, 2, 2, 1)])
def test_unflatten_rejects_bad_latent_shape_verbatim(latent_shape):
    with pytest.raises(ValueError) as excinfo:
        unflatten_video_tokens(torch.zeros(1, 1, 1), latent_shape)
    assert str(excinfo.value) == (
        f"latent_shape must have five dims, got {latent_shape}"
    )


def test_unflatten_rejects_token_mismatch_verbatim():
    with pytest.raises(ValueError) as excinfo:
        unflatten_video_tokens(torch.zeros(2, 7, 3), (2, 3, 2, 2, 2))
    assert str(excinfo.value) == (
        "tokens (2, 7, 3) do not match latent shape (2, 3, 2, 2, 2)"
    )


def test_unflatten_rejects_2d_tokens_verbatim():
    with pytest.raises(ValueError) as excinfo:
        unflatten_video_tokens(torch.zeros(8, 3), (2, 3, 2, 2, 2))
    assert str(excinfo.value) == (
        "tokens (8, 3) do not match latent shape (2, 3, 2, 2, 2)"
    )


def test_unflatten_signature_stringified():
    assert str(inspect.signature(unflatten_video_tokens)) == (
        "(tokens: 'torch.Tensor', "
        "latent_shape: 'tuple[int, int, int, int, int]') -> 'torch.Tensor'"
    )


# ---------------------------------------------------------------- shared A/V time


def test_shared_positions_shapes_and_dtype():
    v_pos, a_pos = shared_av_time_positions((4, 2, 2), 10)
    assert tuple(v_pos.shape) == (16,)
    assert tuple(a_pos.shape) == (10,)
    assert v_pos.dtype == torch.float32
    assert a_pos.dtype == torch.float32


def test_shared_positions_video_values_golden():
    v_pos, _ = shared_av_time_positions((4, 2, 2), 10)
    assert v_pos.tolist() == [
        0.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 2.0, 2.0,
        3.0, 3.0, 3.0, 3.0,
    ]


def test_shared_positions_audio_endpoint_aligned():
    _, a_pos = shared_av_time_positions((4, 2, 2), 10)
    assert a_pos[0].item() == 0.0
    assert a_pos[-1].item() == 3.0
    assert a_pos[3].item() == pytest.approx(1.0)


def test_shared_positions_single_frame():
    v_pos, a_pos = shared_av_time_positions((1, 1, 1), 1)
    assert v_pos.tolist() == [0.0]
    assert a_pos.tolist() == [0.0]


def test_shared_positions_float_coercion():
    v_pos, a_pos = shared_av_time_positions((2.0, 1.0, 1.0), 3.7)
    assert v_pos.tolist() == [0.0, 1.0]
    assert a_pos.tolist() == [0.0, 0.5, 1.0]


def test_shared_positions_signature_stringified():
    assert str(inspect.signature(shared_av_time_positions)) == (
        "(video_grid: 'tuple[int, int, int]', audio_t: 'int', device=None)"
        " -> 'tuple[torch.Tensor, torch.Tensor]'"
    )


# ---------------------------------------------------------------- timestep


def test_scale_timestep_basic_golden():
    assert scale_wan_timestep(torch.tensor([0.0, 0.5, 1.0])).tolist() == [0, 500, 1000]


def test_scale_timestep_clamps_to_bounds():
    assert scale_wan_timestep(torch.tensor([-0.3, 1.7])).tolist() == [0, 1000]


def test_scale_timestep_bankers_rounding_quirk():
    assert scale_wan_timestep(torch.tensor([0.0005, 0.0015, 0.0025])).tolist() == [0, 2, 2]


def test_scale_timestep_dtype_long():
    assert scale_wan_timestep(torch.tensor([0.1])).dtype == torch.int64


def test_scale_timestep_custom_scale():
    assert scale_wan_timestep(torch.tensor([0.25, 1.0]), scale=100).tolist() == [25, 100]


def test_scale_timestep_default_scale_golden():
    assert scale_wan_timestep(torch.tensor([0.251])).tolist() == [251]


def test_scale_timestep_int_input_passthrough():
    assert scale_wan_timestep(torch.tensor([0, 1], dtype=torch.long)).tolist() == [0, 1000]


def test_scale_timestep_detaches_quirk():
    out = scale_wan_timestep(torch.tensor([0.5], requires_grad=True))
    assert out.requires_grad is False


@pytest.mark.parametrize(
    "tensor,shape_repr",
    [(torch.zeros(2, 2), "(2, 2)"), (torch.tensor(0.5), "()")],
)
def test_scale_timestep_rejects_non_1d_verbatim(tensor, shape_repr):
    with pytest.raises(ValueError) as excinfo:
        scale_wan_timestep(tensor)
    assert str(excinfo.value) == f"t must have shape (batch,), got {shape_repr}"


def test_scale_timestep_signature_stringified():
    assert str(inspect.signature(scale_wan_timestep)) == (
        "(t: 'torch.Tensor', scale: 'int' = 1000) -> 'torch.Tensor'"
    )


# ---------------------------------------------------------------- bridge blocks


@pytest.mark.parametrize(
    "num_blocks,num_bridges,expected",
    [
        (1, 1, [0]),
        (2, 1, [1]),
        (2, 2, [0, 1]),
        (4, 2, [1, 3]),
        (30, 2, [14, 29]),
        (30, 3, [9, 19, 29]),
        (40, 4, [9, 19, 29, 39]),
        (10, 3, [2, 5, 9]),
        (5, 5, [0, 1, 2, 3, 4]),
        (7, 3, [1, 3, 6]),
    ],
)
def test_select_bridge_blocks_golden(num_blocks, num_bridges, expected):
    assert select_wan_bridge_blocks(num_blocks, num_bridges) == expected


def test_select_bridge_blocks_returns_list():
    assert type(select_wan_bridge_blocks(4, 2)) is list


@pytest.mark.parametrize(
    "num_blocks,num_bridges",
    [(0, 1), (4, 0), (-1, -2)],
)
def test_select_bridge_blocks_requires_one_of_each_verbatim(num_blocks, num_bridges):
    with pytest.raises(ValueError) as excinfo:
        select_wan_bridge_blocks(num_blocks, num_bridges)
    assert str(excinfo.value) == (
        "Wan internal bridging requires at least one block and one bridge"
    )


def test_select_bridge_blocks_more_bridges_than_blocks_verbatim():
    with pytest.raises(ValueError) as excinfo:
        select_wan_bridge_blocks(2, 3)
    assert str(excinfo.value) == "cannot place 3 bridges on only 2 Wan blocks"


def test_select_bridge_blocks_signature_stringified():
    assert str(inspect.signature(select_wan_bridge_blocks)) == (
        "(num_blocks: 'int', num_bridges: 'int') -> 'list[int]'"
    )


# ---------------------------------------------------------------- adapter class


class _GainTransformer(torch.nn.Module):
    """Shape-true Wan double returning a tuple; no diffusers import."""

    def __init__(self, inner: int = 2, nblocks: int = 4, kernel=(1, 1, 1)):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.25))
        self.patch_embedding = SimpleNamespace(out_channels=inner, kernel_size=kernel)
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(nblocks)]
        )
        self.seen = {}

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        return_dict=True,
    ):
        self.seen = {
            "hidden_states": hidden_states,
            "timestep": timestep,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_image": encoder_hidden_states_image,
            "return_dict": return_dict,
        }
        return (hidden_states * self.gain,)


def test_adapter_is_nn_module():
    assert issubclass(WanVideoAdapter, torch.nn.Module)


def test_adapter_init_signature_stringified():
    assert str(inspect.signature(WanVideoAdapter.__init__)) == (
        "(self, transformer: 'torch.nn.Module', spec: 'WanAdapterSpec')"
    )


def test_adapter_from_pretrained_signature_stringified():
    assert str(inspect.signature(WanVideoAdapter.from_pretrained)) == (
        "(name: 'str', model_path: 'str | None' = None, "
        "device: 'str | torch.device | None' = None, "
        "dtype: 'torch.dtype' = torch.bfloat16) -> \"'WanVideoAdapter'\""
    )


def test_adapter_predict_velocity_signature_stringified():
    assert str(inspect.signature(WanVideoAdapter.predict_velocity)) == (
        "(self, hidden_states: 'torch.Tensor', t: 'torch.Tensor', "
        "encoder_hidden_states: 'torch.Tensor', "
        "encoder_hidden_states_image: 'torch.Tensor | None' = None)"
        " -> 'torch.Tensor'"
    )


def test_adapter_predict_joint_signature_stringified():
    assert str(inspect.signature(WanVideoAdapter.predict_joint_velocity)) == (
        "(self, hidden_states: 'torch.Tensor', t: 'torch.Tensor', "
        "encoder_hidden_states: 'torch.Tensor', *, "
        "audio_dit: 'torch.nn.Module', audio_latent: 'torch.Tensor', "
        "audio_cond: 'torch.Tensor', "
        "encoder_hidden_states_image: 'torch.Tensor | None' = None)"
        " -> 'tuple[torch.Tensor, torch.Tensor]'"
    )


def test_adapter_train_signature_stringified():
    assert str(inspect.signature(WanVideoAdapter.train)) == (
        "(self, mode: 'bool' = True) -> \"'WanVideoAdapter'\""
    )


def test_inner_dim_is_property():
    assert isinstance(
        inspect.getattr_static(WanVideoAdapter, "inner_dim"), property
    )


def test_adapter_init_freezes_and_stores_identity():
    transformer = _GainTransformer()
    transformer.train()
    adapter = WanVideoAdapter(transformer, _spec())
    assert adapter.transformer is transformer
    assert adapter.spec is not None and adapter.spec.name == "tiny"
    assert all(not p.requires_grad for p in transformer.parameters())
    assert transformer.training is False


def test_adapter_train_override_keeps_backbone_frozen_eval():
    transformer = _GainTransformer()
    adapter = WanVideoAdapter(transformer, _spec())
    assert adapter.train(True) is adapter
    assert adapter.training is True
    assert transformer.training is False
    assert adapter.train(False) is adapter
    assert transformer.training is False


def test_adapter_parameters_are_frozen_backbone_params():
    transformer = _GainTransformer()
    adapter = WanVideoAdapter(transformer, _spec())
    params = list(adapter.parameters())
    assert len(params) > 0
    assert all(not p.requires_grad for p in params)


# ---------------------------------------------------------------- inner_dim


def _pe_transformer(**patch_kwargs):
    class _T(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if patch_kwargs:
                self.patch_embedding = SimpleNamespace(**patch_kwargs)

    return _T()


def test_inner_dim_reads_out_channels():
    adapter = WanVideoAdapter(
        _pe_transformer(out_channels=8, kernel_size=(1, 2, 2)), _spec()
    )
    assert adapter.inner_dim == 8


@pytest.mark.parametrize(
    "patch_kwargs",
    [
        {},
        {"kernel_size": (1, 2, 2)},
        {"out_channels": 8.0},
        {"out_channels": 0},
        {"out_channels": -5},
    ],
)
def test_inner_dim_rejects_bad_patch_embedding_verbatim(patch_kwargs):
    adapter = WanVideoAdapter(_pe_transformer(**patch_kwargs), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.inner_dim
    assert str(excinfo.value) == (
        "Wan transformer must expose patch_embedding.out_channels"
    )


def test_inner_dim_bool_accepted_quirk():
    adapter = WanVideoAdapter(_pe_transformer(out_channels=True), _spec())
    assert adapter.inner_dim is True


# ---------------------------------------------------------------- token_grid


def test_token_grid_golden():
    adapter = WanVideoAdapter(
        _pe_transformer(out_channels=4, kernel_size=(1, 2, 2)), _spec()
    )
    grid = adapter.token_grid((1, 16, 3, 4, 6))
    assert grid == (3, 2, 3)
    assert type(grid) is tuple


def test_token_grid_float_kernel_coercion_quirk():
    adapter = WanVideoAdapter(
        _pe_transformer(out_channels=4, kernel_size=(1.0, 2.0, 2.0)), _spec()
    )
    assert adapter.token_grid((1, 16, 3, 4, 6)) == (3, 2, 3)


@pytest.mark.parametrize("latent_shape", [(1, 16, 3, 4), (1, 16, 3, 4, 6, 1)])
def test_token_grid_rejects_bad_latent_shape_verbatim(latent_shape):
    adapter = WanVideoAdapter(
        _pe_transformer(out_channels=4, kernel_size=(1, 2, 2)), _spec()
    )
    with pytest.raises(ValueError) as excinfo:
        adapter.token_grid(latent_shape)
    assert str(excinfo.value) == (
        f"expected Wan latent shape (B,C,F,H,W), got {latent_shape}"
    )


@pytest.mark.parametrize(
    "kernel,latent_shape,message",
    [
        ((1, 2, 2), (1, 16, 3, 5, 6), "latent grid (3, 5, 6) not divisible by patch (1, 2, 2)"),
        ((2, 1, 1), (1, 16, 3, 4, 6), "latent grid (3, 4, 6) not divisible by patch (2, 1, 1)"),
    ],
)
def test_token_grid_indivisible_verbatim(kernel, latent_shape, message):
    adapter = WanVideoAdapter(
        _pe_transformer(out_channels=4, kernel_size=kernel), _spec()
    )
    with pytest.raises(ValueError) as excinfo:
        adapter.token_grid(latent_shape)
    assert str(excinfo.value) == message


@pytest.mark.parametrize(
    "patch_kwargs",
    [{"out_channels": 4}, {"out_channels": 4, "kernel_size": (1, 2)}],
)
def test_token_grid_rejects_bad_kernel_verbatim(patch_kwargs):
    adapter = WanVideoAdapter(_pe_transformer(**patch_kwargs), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.token_grid((1, 16, 3, 4, 6))
    assert str(excinfo.value) == (
        "Wan transformer must expose a 3-D patch_embedding.kernel_size"
    )


# ---------------------------------------------------------------- predict_velocity


def test_predict_velocity_rejects_bad_latent_ndim_verbatim():
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(torch.zeros(1, 2, 3, 2), torch.zeros(1), _tx())
    assert str(excinfo.value) == "expected Wan latents (B,C,F,H,W), got (1, 2, 3, 2)"


def test_predict_velocity_rejects_bad_channels_verbatim():
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(torch.zeros(1, 5, 3, 2, 2), torch.zeros(1), _tx())
    assert str(excinfo.value) == "tiny expects 2 latent channels, got 5"


@pytest.mark.parametrize(
    "text,message",
    [
        (torch.zeros(1, 4), "expected text embeddings (B,L,4), got (1, 4)"),
        (torch.zeros(1, 5, 7), "expected text embeddings (B,L,4), got (1, 5, 7)"),
    ],
)
def test_predict_velocity_rejects_bad_text_verbatim(text, message):
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(_h(), torch.zeros(1), text)
    assert str(excinfo.value) == message


def test_predict_velocity_rejects_text_batch_mismatch_verbatim():
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(_h(2), torch.zeros(2), torch.zeros(3, 5, 4))
    assert str(excinfo.value) == "expected text embeddings (B,L,4), got (3, 5, 4)"


@pytest.mark.parametrize(
    "batch,t,message",
    [
        (1, torch.zeros(1, 1), "t must have shape (1,), got (1, 1)"),
        (2, torch.zeros(3), "t must have shape (2,), got (3,)"),
    ],
)
def test_predict_velocity_rejects_bad_timestep_verbatim(batch, t, message):
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(_h(batch), t, _tx(batch))
    assert str(excinfo.value) == message


def test_predict_velocity_requires_image_conditioning_verbatim():
    adapter = WanVideoAdapter(_GainTransformer(), _spec(image_conditioned=True))
    adapter.spec = WanAdapterSpec(
        "tiny-i2v", "x/tiny-i2v", latent_channels=2, text_dim=4,
        image_conditioned=True,
    )
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(_h(), torch.zeros(1), _tx())
    assert str(excinfo.value) == "tiny-i2v requires image conditioning"


def test_predict_velocity_hidden_validated_first():
    adapter = WanVideoAdapter(_GainTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(torch.zeros(1, 5), torch.zeros(9, 9), torch.zeros(1))
    assert str(excinfo.value) == "expected Wan latents (B,C,F,H,W), got (1, 5)"


def test_predict_velocity_output_values_and_forward_contract():
    transformer = _GainTransformer()
    adapter = WanVideoAdapter(transformer, _spec())
    hidden = torch.randn(2, 2, 3, 2, 2)
    text = torch.randn(2, 5, 4)
    out = adapter.predict_velocity(hidden, torch.tensor([0.0, 0.5]), text)
    assert tuple(out.shape) == (2, 2, 3, 2, 2)
    assert torch.allclose(out, hidden * 1.25)
    assert transformer.seen["timestep"].tolist() == [0, 500]
    assert transformer.seen["timestep"].dtype == torch.int64
    assert transformer.seen["return_dict"] is False
    assert transformer.seen["encoder_hidden_states"] is text
    assert transformer.seen["encoder_hidden_states_image"] is None


class _SampleAttrTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = SimpleNamespace(out_channels=2, kernel_size=(1, 1, 1))
        self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, hidden_states, **kwargs):
        return SimpleNamespace(sample=hidden_states * 2.0)


def test_run_transformer_accepts_sample_attr_output():
    adapter = WanVideoAdapter(_SampleAttrTransformer(), _spec())
    hidden = torch.randn(2, 2, 3, 2, 2)
    out = adapter.predict_velocity(hidden, torch.tensor([0.0, 0.5]), torch.randn(2, 5, 4))
    assert torch.allclose(out, hidden * 2.0)


class _ShapeDriftTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = SimpleNamespace(out_channels=2, kernel_size=(1, 1, 1))
        self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, hidden_states, **kwargs):
        return (hidden_states[:, :, :1],)


def test_run_transformer_rejects_shape_drift_verbatim():
    adapter = WanVideoAdapter(_ShapeDriftTransformer(), _spec())
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_velocity(
            torch.zeros(2, 2, 3, 2, 2), torch.zeros(2), torch.zeros(2, 5, 4)
        )
    assert str(excinfo.value) == "Wan output (2, 2, 1, 2, 2) != input (2, 2, 3, 2, 2)"


# ---------------------------------------------------------------- joint doubles


class _ScaleBlock(torch.nn.Module):
    def __init__(self, gain: float = 10.0, bad_4d: bool = False):
        super().__init__()
        self.gain = gain
        self.bad_4d = bad_4d

    def forward(self, tokens):
        return tokens.unsqueeze(0) if self.bad_4d else tokens * self.gain


class _HookTransformer(torch.nn.Module):
    """Runs real blocks over patchified tokens so forward hooks fire."""

    def __init__(self, inner: int = 2, nblocks: int = 4, bad_block=None):
        super().__init__()
        self.patch_embedding = SimpleNamespace(out_channels=inner, kernel_size=(1, 1, 1))
        self.blocks = torch.nn.ModuleList(
            [
                _ScaleBlock(bad_4d=True) if index == bad_block else _ScaleBlock()
                for index in range(nblocks)
            ]
        )

    def forward(self, hidden_states, **kwargs):
        batch, channels, frames, height, width = hidden_states.shape
        tokens = hidden_states.permute(0, 2, 3, 4, 1).reshape(
            batch, frames * height * width, channels
        )
        for block in self.blocks:
            tokens = block(tokens)
        if tokens.ndim != 3:
            return (hidden_states,)
        out = tokens.reshape(batch, frames, height, width, channels).permute(0, 4, 1, 2, 3)
        return (out,)


class _FakeBridge(torch.nn.Module):
    def __init__(self, dim: int = 2, norm_video_kv: bool = True, boom: bool = False):
        super().__init__()
        self.v_norm = SimpleNamespace(normalized_shape=(dim,))
        self.norm_video_kv = norm_video_kv
        self.boom = boom
        self.calls = []

    def forward(self, video_tokens, audio, *positions):
        self.calls.append(len(positions))
        if self.boom:
            raise RuntimeError("bridge-boom")
        return video_tokens * 2.0, audio + 0.5


class _FakeAudioDiT:
    def __init__(self, bridges, time_rope: bool = False):
        self.bridges = bridges
        self.time_rope = time_rope
        self.log = []

    def start_stream(self, audio_latent):
        self.log.append(("start", tuple(audio_latent.shape)))
        return audio_latent.clone()

    def advance_to_bridge(self, audio, audio_cond, index, a_pos):
        self.log.append(("adv", index, a_pos is not None))
        return audio

    def finish_stream(self, audio, audio_cond, *positions):
        self.log.append(("fin", len(positions)))
        return audio * 100.0


def _joint_inputs():
    return (
        torch.ones(1, 2, 3, 2, 2),
        torch.zeros(1),
        torch.zeros(1, 5, 4),
    )


def _joint_kwargs(dit):
    return {
        "audio_dit": dit,
        "audio_latent": torch.zeros(1, 7, 3),
        "audio_cond": torch.zeros(1, 3),
    }


# ---------------------------------------------------------------- joint guards


def test_joint_rejects_bad_audio_latent_verbatim():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge()])
    for bad in (torch.zeros(1, 7), torch.zeros(3, 7, 3)):
        with pytest.raises(ValueError) as excinfo:
            adapter.predict_joint_velocity(
                *_joint_inputs(),
                audio_dit=dit,
                audio_latent=bad,
                audio_cond=torch.zeros(1, 3),
            )
        assert str(excinfo.value) == (
            "audio_latent must have shape (B,Ta,Da) matching Wan batch"
        )


def test_joint_rejects_bad_audio_cond_verbatim():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge()])
    for bad in (torch.zeros(1, 1, 3), torch.zeros(2, 3)):
        with pytest.raises(ValueError) as excinfo:
            adapter.predict_joint_velocity(
                *_joint_inputs(),
                audio_dit=dit,
                audio_latent=torch.zeros(1, 7, 3),
                audio_cond=bad,
            )
        assert str(excinfo.value) == (
            "audio_cond must have shape (B,Da) matching Wan batch"
        )


def test_joint_validates_video_inputs_first():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge()])
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(
            torch.zeros(1, 9, 1, 1, 1),
            torch.zeros(1),
            torch.zeros(1, 5, 4),
            audio_dit=dit,
            audio_latent=torch.zeros(5),
            audio_cond=torch.zeros(9, 3),
        )
    assert str(excinfo.value) == "tiny expects 2 latent channels, got 9"


class _NoBlocksTransformer(torch.nn.Module):
    def forward(self, hidden_states, **kwargs):
        return (hidden_states,)


def test_joint_requires_blocks_and_bridges_verbatim():
    adapter = WanVideoAdapter(_NoBlocksTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge()])
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "Wan internal bridging requires transformer blocks and audio bridges"
    )


@pytest.mark.parametrize("bridges", [None, []])
def test_joint_requires_nonempty_bridges_verbatim(bridges):
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT(bridges) if bridges is not None else SimpleNamespace()
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "Wan internal bridging requires transformer blocks and audio bridges"
    )


def test_joint_rejects_gradient_checkpointing_verbatim():
    transformer = _HookTransformer()
    transformer.gradient_checkpointing = True
    adapter = WanVideoAdapter(transformer, _spec())
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()])
    with pytest.raises(NotImplementedError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "wan_blocks bridging does not yet support Wan gradient checkpointing; "
        "disable it for this smoke path so audio segments advance exactly once"
    )


def test_joint_gradient_checkpointing_allowed_under_no_grad_quirk():
    transformer = _HookTransformer()
    transformer.gradient_checkpointing = True
    adapter = WanVideoAdapter(transformer, _spec())
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()])
    with torch.no_grad():
        sample, _ = adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert tuple(sample.shape) == (1, 2, 3, 2, 2)


def test_joint_rejects_bridge_dim_mismatch_verbatim():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge(dim=9)])
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "audio bridge video_dim 9 != Wan inner dim 2; "
        "build AudioDiT with video_dim=video.inner_dim for wan_blocks"
    )


def test_joint_requires_norm_video_kv_verbatim():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    dit = _FakeAudioDiT([_FakeBridge(norm_video_kv=False)])
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "wan_blocks bridging feeds un-normalised Wan hidden states into the "
        "audio bridge v2a keys/values (issue #4 smoke: audio loss / grad norm "
        "~40x the latent-grid path); build AudioDiT with norm_video_kv=True"
    )


def test_joint_missing_norm_video_kv_attr_rejected():
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    bridge = _FakeBridge()
    del bridge.norm_video_kv
    dit = _FakeAudioDiT([bridge])
    with pytest.raises(ValueError, match="norm_video_kv=True"):
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))


def test_joint_rejects_excess_bridges_verbatim():
    adapter = WanVideoAdapter(_HookTransformer(nblocks=4), _spec())
    dit = _FakeAudioDiT([_FakeBridge() for _ in range(5)])
    with pytest.raises(ValueError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == "cannot place 5 bridges on only 4 Wan blocks"


# ---------------------------------------------------------------- joint happy path


def test_joint_happy_path_bridge_interleave_math():
    bridges = [_FakeBridge(), _FakeBridge()]
    dit = _FakeAudioDiT(bridges)
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    sample, audio_pred = adapter.predict_joint_velocity(
        *_joint_inputs(), **_joint_kwargs(dit)
    )
    # blocks 0..3 scale x10; bridges run after blocks 1 and 3 scaling x2.
    assert tuple(sample.shape) == (1, 2, 3, 2, 2)
    assert float(sample.flatten()[0]) == 10 * 10 * 2 * 10 * 10 * 2
    assert tuple(audio_pred.shape) == (1, 7, 3)
    assert float(audio_pred.flatten()[0]) == 100.0


def test_joint_happy_path_audio_stream_call_order():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()])
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert dit.log == [
        ("start", (1, 7, 3)),
        ("adv", 0, False),
        ("adv", 1, False),
        ("fin", 0),
    ]


def test_joint_happy_path_bridges_called_without_positions():
    bridges = [_FakeBridge(), _FakeBridge()]
    dit = _FakeAudioDiT(bridges)
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert [b.calls for b in bridges] == [[0], [0]]


def test_joint_happy_path_hooks_removed():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()])
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert [len(b._forward_hooks) for b in adapter.transformer.blocks] == [0, 0, 0, 0]


def test_joint_time_rope_path_threads_positions():
    bridges = [_FakeBridge(), _FakeBridge()]
    dit = _FakeAudioDiT(bridges, time_rope=True)
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert dit.log == [
        ("start", (1, 7, 3)),
        ("adv", 0, True),
        ("adv", 1, True),
        ("fin", 1),
    ]
    assert [b.calls for b in bridges] == [[2], [2]]


# ---------------------------------------------------------------- joint failure cleanup


def test_joint_bridge_failure_hooks_removed():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge(boom=True)])
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    with pytest.raises(RuntimeError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == "bridge-boom"
    assert [len(b._forward_hooks) for b in adapter.transformer.blocks] == [0, 0, 0, 0]


def test_joint_bridge_failure_audio_stream_left_unfinished():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge(boom=True)])
    adapter = WanVideoAdapter(_HookTransformer(), _spec())
    with pytest.raises(RuntimeError):
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert dit.log == [("start", (1, 7, 3)), ("adv", 0, False), ("adv", 1, False)]


def test_joint_rejects_non_3d_block_output_verbatim():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()])
    adapter = WanVideoAdapter(_HookTransformer(bad_block=1), _spec())
    with pytest.raises(RuntimeError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == "Wan block output must be a (B,T,inner_dim) tensor"


class _ShrinkBlock(torch.nn.Module):
    def forward(self, tokens):
        return tokens[:, :-1, :]


class _ShrinkTransformer(_HookTransformer):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [_ScaleBlock(), _ShrinkBlock(), _ScaleBlock(), _ScaleBlock()]
        )

    def forward(self, hidden_states, **kwargs):
        batch, channels, frames, height, width = hidden_states.shape
        tokens = hidden_states.permute(0, 2, 3, 4, 1).reshape(
            batch, frames * height * width, channels
        )
        for block in self.blocks:
            tokens = block(tokens)
        return (hidden_states,)


def test_joint_time_rope_token_count_mismatch_verbatim():
    dit = _FakeAudioDiT([_FakeBridge(), _FakeBridge()], time_rope=True)
    adapter = WanVideoAdapter(_ShrinkTransformer(), _spec())
    with pytest.raises(RuntimeError) as excinfo:
        adapter.predict_joint_velocity(*_joint_inputs(), **_joint_kwargs(dit))
    assert str(excinfo.value) == (
        "Wan block emitted 11 tokens but the patch grid implies 12; "
        "cannot align A/V time"
    )
