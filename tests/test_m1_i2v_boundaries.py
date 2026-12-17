# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for theama.inference.i2v (M1 I2V entry / M7c keyframe hook).

Zero direct coverage before this file: no test module imported
``theama.inference.i2v`` (pipeline.py lazy-imports it only on --image).
All pins were probed against the real module with a fake ``diffusers``
injected into ``sys.modules`` (same convention as test_m1.py) — pure CPU,
no GPU / network / real weights. Quirks are pinned as observed.
"""

from __future__ import annotations

import sys
import types

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from theama.inference.config import DEFAULT_NEGATIVE_PROMPT, I2V_A14B, MODELS, TI2V_5B
from theama.inference.i2v import generate_frames_i2v, load_i2v_pipeline


def _fake_diffusers(record):
    """Build a fake diffusers module; `record` collects every call."""
    class _FakeVAE:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            record.append(("vae", repo, kw))
            return cls()

    class _FakePipe:
        def __init__(self):
            self.offload_called = False
            self.to_called = None

        @classmethod
        def from_pretrained(cls, repo, **kw):
            record.append(("pipe", repo, kw))
            return cls()

        def enable_model_cpu_offload(self):
            self.offload_called = True

        def to(self, device):
            self.to_called = device

        def __call__(self, **kw):
            record.append(("gen", kw))
            return types.SimpleNamespace(frames=["first", "second"])

    fake = types.ModuleType("diffusers")
    fake.AutoencoderKLWan = _FakeVAE
    fake.WanImageToVideoPipeline = _FakePipe
    return fake, _FakePipe


@pytest.fixture()
def fake_diffusers(monkeypatch):
    record = []
    fake, pipe_cls = _fake_diffusers(record)
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    return record, pipe_cls


# ---------------------------------------------------------------- load_i2v_pipeline

def test_load_unknown_spec_keyerror(fake_diffusers):
    with pytest.raises(KeyError) as ei:
        load_i2v_pipeline("bogus")
    assert str(ei.value) == "'bogus'"


def test_load_rejects_t2v_spec_exact_message(fake_diffusers):
    with pytest.raises(ValueError) as ei:
        load_i2v_pipeline("t2v-a14b")
    assert str(ei.value) == "t2v-a14b is not I2V-capable (task=t2v)"


def test_load_defaults_to_ti2v_5b_and_returns_registry_spec(fake_diffusers):
    record, pipe_cls = fake_diffusers
    pipe, spec = load_i2v_pipeline()
    assert isinstance(pipe, pipe_cls)
    assert spec is MODELS["ti2v-5b"]


def test_load_vae_float32_subfolder_and_pipe_bfloat16(fake_diffusers):
    record, _ = fake_diffusers
    load_i2v_pipeline()
    kinds = [c[0] for c in record]
    assert kinds == ["vae", "pipe"]
    _, vae_repo, vae_kw = record[0]
    assert vae_repo == TI2V_5B
    assert vae_kw == {"subfolder": "vae", "torch_dtype": torch.float32}
    _, pipe_repo, pipe_kw = record[1]
    assert pipe_repo == TI2V_5B
    assert pipe_kw["torch_dtype"] == torch.bfloat16
    assert sorted(pipe_kw) == ["torch_dtype", "vae"]


def test_load_pipe_receives_same_vae_instance(fake_diffusers):
    record, _ = fake_diffusers
    load_i2v_pipeline()
    vae_instance = record[1][2]["vae"]
    assert type(vae_instance).__name__ == "_FakeVAE"


def test_load_offload_true_enables_cpu_offload(fake_diffusers):
    _, pipe_cls = fake_diffusers
    pipe, _ = load_i2v_pipeline("ti2v-5b", offload=True)
    assert pipe.offload_called is True
    assert pipe.to_called is None


def test_load_offload_false_moves_to_cuda(fake_diffusers):
    _, pipe_cls = fake_diffusers
    pipe, _ = load_i2v_pipeline("ti2v-5b", offload=False)
    assert pipe.offload_called is False
    assert pipe.to_called == "cuda"


def test_load_accepts_i2v_a14b(fake_diffusers):
    record, _ = fake_diffusers
    _, spec = load_i2v_pipeline("i2v-a14b")
    assert spec.task == "i2v"
    assert record[0][1] == I2V_A14B
    assert record[1][1] == I2V_A14B


# ------------------------------------------------------------ generate_frames_i2v

def test_generate_pil_image_passed_through_identity(fake_diffusers):
    record, pipe_cls = fake_diffusers
    img = Image.new("RGB", (4, 4))
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], img, "p")
    assert record[-1][1]["image"] is img


def test_generate_returns_frames_first_element(fake_diffusers):
    _, _ = fake_diffusers
    out = generate_frames_i2v(
        _nested_pipe(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p"
    )
    assert out == ["f0a", "f0b"]


class _nested_pipe:
    def __call__(self, **kw):
        return types.SimpleNamespace(frames=[["f0a", "f0b"], ["f1"]])


def test_generate_string_path_opened_as_rgb(tmp_path, fake_diffusers):
    record, pipe_cls = fake_diffusers
    p = tmp_path / "rgb.png"
    Image.new("RGB", (8, 6), (255, 0, 0)).save(p)
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], str(p), "p")
    img = record[-1][1]["image"]
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (8, 6)


def test_generate_path_object_palette_converted_to_rgb(tmp_path, fake_diffusers):
    record, pipe_cls = fake_diffusers
    p = tmp_path / "pal.png"
    Image.new("P", (8, 6)).save(p)
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], p, "p")
    assert record[-1][1]["image"].mode == "RGB"


def test_generate_missing_path_raises_filenotfound(tmp_path, fake_diffusers):
    record, pipe_cls = fake_diffusers
    with pytest.raises(FileNotFoundError) as ei:
        generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], tmp_path / "nope.png", "p")
    assert ei.value.errno == 2


def test_generate_int_image_attribute_error(fake_diffusers):
    record, pipe_cls = fake_diffusers
    with pytest.raises(AttributeError) as ei:
        generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], 123, "p")
    assert str(ei.value) == "'int' object has no attribute 'read'"


def test_generate_bytes_image_treated_as_path(fake_diffusers):
    record, pipe_cls = fake_diffusers
    with pytest.raises(FileNotFoundError) as ei:
        generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], b"bytes", "p")
    assert ei.value.errno == 2


def test_generate_kwargs_exact_key_set_ti2v(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p")
    kw = record[-1][1]
    assert sorted(kw) == [
        "generator", "guidance_scale", "height", "image", "negative_prompt",
        "num_frames", "num_inference_steps", "prompt", "width",
    ]
    assert "guidance_scale_2" not in kw  # dense TI2V-5B: gs2 is None -> omitted


def test_generate_kwargs_values_ti2v(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p")
    kw = record[-1][1]
    assert (kw["width"], kw["height"]) == (1280, 704)
    assert kw["num_frames"] == 121
    assert kw["num_inference_steps"] == 50
    assert kw["guidance_scale"] == 5.0


def test_generate_guidance_scale_2_present_only_for_moe(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["i2v-a14b"], Image.new("RGB", (2, 2)), "p")
    kw = record[-1][1]
    assert kw["guidance_scale_2"] == 4.0
    assert kw["guidance_scale"] == 3.0
    assert kw["num_frames"] == 81
    assert kw["num_inference_steps"] == 40
    assert (kw["width"], kw["height"]) == (1280, 720)


@pytest.mark.parametrize(
    "given,expected",
    [
        (None, 121),   # default -> native cadence
        (0, 121),      # quirk: 0 is falsy -> native cadence
        (-1, -1),      # quirk: negative passes straight through
        (5, 5),        # no 4k+1 snapping here (that lives in frames_for_seconds)
        (81, 81),
    ],
)
def test_generate_num_frames_falsy_and_passthrough(fake_diffusers, given, expected):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(
        pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p", num_frames=given
    )
    assert record[-1][1]["num_frames"] == expected


def test_generate_default_negative_prompt_identity(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p")
    assert record[-1][1]["negative_prompt"] is DEFAULT_NEGATIVE_PROMPT


def test_generate_custom_and_none_negative_passthrough(fake_diffusers):
    record, pipe_cls = fake_diffusers
    img = Image.new("RGB", (2, 2))
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], img, "p", negative_prompt="NEG")
    assert record[-1][1]["negative_prompt"] == "NEG"
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], img, "p", negative_prompt=None)
    assert record[-1][1]["negative_prompt"] is None  # quirk: no guard


def test_generate_empty_prompt_passthrough(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "")
    assert record[-1][1]["prompt"] == ""


def test_generate_generator_cpu_and_seeded(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p", seed=123)
    gen = record[-1][1]["generator"]
    assert isinstance(gen, torch.Generator)
    assert gen.device.type == "cpu"
    assert gen.initial_seed() == 123


def test_generate_seed_zero(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p", seed=0)
    assert record[-1][1]["generator"].initial_seed() == 0


def test_generate_negative_seed_wraps_quirk(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p", seed=-1)
    # quirk: torch manual_seed wraps negatives into uint64 space
    assert record[-1][1]["generator"].initial_seed() == 18446744073709551615


def test_generate_huge_seed_accepted(fake_diffusers):
    record, pipe_cls = fake_diffusers
    generate_frames_i2v(
        pipe_cls(), MODELS["ti2v-5b"], Image.new("RGB", (2, 2)), "p", seed=2**63
    )
    assert record[-1][1]["generator"].initial_seed() == 9223372036854775808
