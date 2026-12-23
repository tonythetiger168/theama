# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.inference.t2v (M1 T2V/TI2V inference glue).

All values probed against the real module first (probes in the session
workdir). CPU-only: no GPU, no network, no weights — the pipeline stub is a
plain recorder, never a model.
"""

import inspect

import numpy as np
import pytest
from PIL import Image

from theama.inference import t2v as m
from theama.inference.config import (
    DEFAULT_NEGATIVE_PROMPT,
    MODELS,
    ModelSpec,
)

SPEC_5B = MODELS["ti2v-5b"]
SPEC_A14B = MODELS["t2v-a14b"]


# ---------------------------------------------------------------- module face

def test_no_all():
    assert not hasattr(m, "__all__")


def test_module_name():
    assert m.__name__ == "theama.inference.t2v"


def test_no_toplevel_torch_or_diffusers():
    # lazy-import contract: module import stays CPU-safe
    assert not hasattr(m, "torch")
    assert not hasattr(m, "diffusers")


def test_top_level_names_golden():
    names = sorted(n for n in vars(m) if not n.startswith("_"))
    assert names == [
        "DEFAULT_NEGATIVE_PROMPT", "Image", "MODELS", "ModelSpec", "Path",
        "annotations", "generate_frames", "load_pipeline", "save_frames",
    ]


def test_config_reexport_identities():
    assert m.DEFAULT_NEGATIVE_PROMPT is DEFAULT_NEGATIVE_PROMPT
    assert m.MODELS is MODELS
    assert m.ModelSpec is ModelSpec
    assert m.ModelSpec.__module__ == "theama.inference.config"
    assert m.ModelSpec.__dataclass_params__.frozen is True


def test_image_is_pil_module():
    assert m.Image is Image


# ---------------------------------------------------------------- signatures

def test_sig_load_pipeline():
    assert str(inspect.signature(m.load_pipeline)) == (
        "(spec_name: 'str' = 'ti2v-5b', offload: 'bool' = True, "
        "model_path: 'str | Path | None' = None)"
    )


def test_sig_generate_frames():
    sig = inspect.signature(m.generate_frames)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == [
        "pipe", "spec", "prompt", "negative_prompt", "seed", "num_frames"
    ]
    assert params[3].default == DEFAULT_NEGATIVE_PROMPT
    assert params[4].default == 42
    assert params[5].default is None
    assert sig.return_annotation == "list[Image.Image]"


def test_sig__to_pil():
    assert str(inspect.signature(m._to_pil)) == "(frame) -> 'Image.Image'"


def test_sig_save_frames():
    assert str(inspect.signature(m.save_frames)) == (
        "(frames, frames_dir: 'str | Path') -> 'Path'"
    )


# ------------------------------------------------------------- load_pipeline

def test_load_pipeline_diffusers_missing_even_for_bogus_spec():
    # imports happen before MODELS lookup, so an unknown spec still raises
    # ModuleNotFoundError (not KeyError) on a diffusers-less host
    with pytest.raises(ModuleNotFoundError, match="No module named 'diffusers'"):
        m.load_pipeline("bogus-spec")


def test_load_pipeline_default_call_also_missing():
    with pytest.raises(ModuleNotFoundError, match="No module named 'diffusers'"):
        m.load_pipeline()


# ------------------------------------------------------------------- _to_pil

def test_to_pil_pil_passthrough_identity():
    img = Image.new("RGB", (4, 3), (10, 20, 30))
    assert m._to_pil(img) is img


def test_to_pil_uint8_values_preserved():
    a = np.zeros((3, 4, 3), dtype=np.uint8)
    a[:] = (1, 2, 3)
    out = m._to_pil(a)
    assert isinstance(out, Image.Image)
    assert (out.size, out.mode) == ((4, 3), "RGB")
    assert bool((np.asarray(out) == a).all())


def test_to_pil_float_unit_interval():
    out = m._to_pil(np.array([[[0.0, 0.5, 1.0]]]))
    # 0.5*255 = 127.5 -> banker's rounding to 128
    assert np.asarray(out)[0, 0].tolist() == [0, 128, 255]


def test_to_pil_float_clipped():
    out = m._to_pil(np.array([[[-0.5, 1.5, 0.25]]]))
    assert np.asarray(out)[0, 0].tolist() == [0, 255, 64]


def test_to_pil_float_rounding():
    out = m._to_pil(np.array([[[0.1, 0.9, 0.0039]]]))
    assert np.asarray(out)[0, 0].tolist() == [26, 230, 1]


def test_to_pil_rounds_half_up_case():
    out = m._to_pil(np.array([[[0.5019608] * 3]]))
    assert np.asarray(out)[0, 0].tolist() == [128, 128, 128]


def test_to_pil_float32_ok():
    out = m._to_pil(np.zeros((2, 2, 3), dtype=np.float32))
    assert np.asarray(out).shape == (2, 2, 3)


def test_to_pil_2d_gray_mode_l():
    out = m._to_pil(np.zeros((2, 2), dtype=np.float64))
    assert out.mode == "L"
    assert np.asarray(out).shape == (2, 2)


def test_to_pil_str_input_ufunc_type_error():
    with pytest.raises(TypeError, match="ufunc 'clip'"):
        m._to_pil("notimage")


def test_to_pil_1d_int_scaled_quirk():
    # 1-D non-uint8: scaled by 255 -> (1, 3) L image, every value 255
    out = m._to_pil(np.array([1, 2, 3]))
    assert (out.size, out.mode) == ((1, 3), "L")
    assert np.asarray(out).tolist() == [[255], [255], [255]]


def test_to_pil_1d_uint8_passthrough():
    out = m._to_pil(np.array([0, 255, 128], dtype=np.uint8))
    assert (out.size, out.mode) == ((1, 3), "L")
    assert np.asarray(out).tolist() == [[0], [255], [128]]


def test_to_pil_degenerate_1x1x1_type_error():
    with pytest.raises(TypeError, match=r"Cannot handle this data type"):
        m._to_pil(np.array([[[0.5]]]))


def test_to_pil_int_array_scaled():
    out = m._to_pil(np.array([[[0, 1, 2]]]))
    assert np.asarray(out)[0, 0].tolist() == [0, 255, 255]


# --------------------------------------------------------------- save_frames

def test_save_frames_returns_path_for_str_dir(tmp_path):
    d = tmp_path / "sub" / "frames"
    r = m.save_frames([Image.new("RGB", (2, 2))], str(d))
    assert isinstance(r, __import__("pathlib").Path)
    assert r == d


def test_save_frames_creates_nested_parents(tmp_path):
    d = tmp_path / "a" / "b" / "c"
    m.save_frames([Image.new("RGB", (2, 2))], d)
    assert (d / "0001.png").is_file()


def test_save_frames_names_zero_padded(tmp_path):
    m.save_frames([Image.new("RGB", (2, 2)) for _ in range(2)], tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0001.png", "0002.png"]


def test_save_frames_padding_holds_past_nine(tmp_path):
    m.save_frames([Image.new("RGB", (2, 2)) for _ in range(12)], tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 12
    assert names[0] == "0001.png"
    assert names[9] == "0010.png"
    assert names[-1] == "0012.png"


def test_save_frames_empty_list_creates_dir(tmp_path):
    d = tmp_path / "empty"
    r = m.save_frames([], d)
    assert d.is_dir()
    assert list(d.iterdir()) == []
    assert r == d


def test_save_frames_accepts_4d_array(tmp_path):
    arr = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    m.save_frames(arr, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "0001.png", "0002.png", "0003.png"
    ]


def test_save_frames_existing_file_as_dir(tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(FileExistsError, match=r"\[Errno 17\] File exists"):
        m.save_frames([Image.new("RGB", (2, 2))], f)


def test_save_frames_overwrites_existing(tmp_path):
    d = tmp_path / "f"
    m.save_frames([Image.new("RGB", (2, 2))], d)
    m.save_frames([Image.new("RGB", (4, 4))], d)
    assert Image.open(d / "0001.png").size == (4, 4)


def test_save_frames_mixed_pil_and_float_arrays(tmp_path):
    frames = [Image.new("RGB", (2, 2)), np.zeros((2, 2, 3)), np.ones((2, 2, 3))]
    m.save_frames(frames, tmp_path)
    px0 = np.asarray(Image.open(tmp_path / "0002.png"))[0, 0].tolist()
    px1 = np.asarray(Image.open(tmp_path / "0003.png"))[0, 0].tolist()
    assert px0 == [0, 0, 0]
    assert px1 == [255, 255, 255]


def test_save_frames_float_frames_are_scaled(tmp_path):
    m.save_frames([np.full((2, 2, 3), 0.5)], tmp_path)
    assert np.asarray(Image.open(tmp_path / "0001.png"))[0, 0].tolist() == [128, 128, 128]


# ------------------------------------------------------------ generate_frames

class _StubPipe:
    """Records kwargs; returns .frames[0] like a Diffusers pipeline."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kw):
        self.kwargs = kw

        class _R:
            frames = [["f0", "f1"]]

        return _R()


def test_generate_frames_returns_frames_index_zero():
    out = m.generate_frames(_StubPipe(), SPEC_5B, "hello")
    assert out == ["f0", "f1"]


def test_generate_frames_kwarg_key_order_golden():
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "hello")
    assert list(p.kwargs.keys()) == [
        "prompt", "negative_prompt", "height", "width", "num_frames",
        "num_inference_steps", "guidance_scale", "generator",
    ]


def test_generate_frames_spec_values_ti2v5b():
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "hello")
    kw = p.kwargs
    assert kw["prompt"] == "hello"
    assert kw["negative_prompt"] == DEFAULT_NEGATIVE_PROMPT
    assert kw["height"] == 704
    assert kw["width"] == 1280
    assert kw["num_frames"] == 121
    assert kw["num_inference_steps"] == 50
    assert kw["guidance_scale"] == 5.0


def test_generate_frames_generator_cpu_seeded():
    torch = pytest.importorskip("torch")
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "x")
    g = p.kwargs["generator"]
    assert isinstance(g, torch.Generator)
    assert g.device.type == "cpu"
    assert g.initial_seed() == 42


def test_generate_frames_custom_overrides():
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "x", negative_prompt="NEG", seed=7, num_frames=9)
    assert p.kwargs["negative_prompt"] == "NEG"
    assert p.kwargs["num_frames"] == 9
    assert p.kwargs["generator"].initial_seed() == 7


def test_generate_frames_num_frames_zero_falls_back():
    # falsy num_frames -> spec default (``or`` fallback, not None-check)
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "x", num_frames=0)
    assert p.kwargs["num_frames"] == 121


def test_generate_frames_a14b_adds_guidance_scale_2():
    p = _StubPipe()
    m.generate_frames(p, SPEC_A14B, "x")
    assert "guidance_scale_2" in p.kwargs
    assert p.kwargs["guidance_scale_2"] == 4.0
    assert p.kwargs["guidance_scale"] == 3.0
    assert p.kwargs["num_frames"] == 81


def test_generate_frames_ti2v5b_omits_guidance_scale_2():
    p = _StubPipe()
    m.generate_frames(p, SPEC_5B, "x")
    assert "guidance_scale_2" not in p.kwargs


def test_generate_frames_num_frames_none_uses_spec():
    p = _StubPipe()
    m.generate_frames(p, SPEC_A14B, "x", num_frames=None)
    assert p.kwargs["num_frames"] == 81
