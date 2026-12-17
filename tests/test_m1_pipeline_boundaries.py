# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for src/theama/inference/pipeline.py (M1 one-shot CLI).

test_m1_pipeline_cli.py covers the happy-path wiring (default T2V flow,
--seconds snap, --no-offload, --seed, --image branch select, a14b spec,
unknown-model rejection, generation-failure fail-fast, tempdir cleanup).
This suite pins the boundary layer around it: exact argparse failure text
(prog name + 3.12 message shapes), --seconds falsy/negative passthrough
quirks (``if args.seconds`` truthiness gate, not a validation gate),
empty-string --image falsy branch select, I2V-path offload/seconds/model
passthrough, seed edge values, probe-summary formatting edges (fps .0f
rounding, duration .2f rounding, audio_codec=None literal), mux-before-probe
ordering, and frames_for_seconds lazy evaluation. All values probed against
the real module first. CPU only — no GPU, torch, diffusers, or ffmpeg.
"""

import sys
import types
from pathlib import Path

import pytest

from theama.inference import pipeline
from theama.inference.config import MODELS, frames_for_seconds

TI2V = MODELS["ti2v-5b"]    # 121f @ 24fps
A14B = MODELS["t2v-a14b"]   # 81f @ 16fps
I2V_A14B = MODELS["i2v-a14b"]

PROBE_INFO = {
    "width": 1280,
    "height": 704,
    "duration": 5.04,
    "fps": 24.0,
    "audio_codec": "aac",
}

USAGE_BLOCK = (
    "usage: theama.inference.pipeline [-h] --prompt PROMPT --out OUT\n"
    "                                 [--seconds SECONDS]\n"
    "                                 [--model {i2v-a14b,t2v-a14b,ti2v-5b}]\n"
    "                                 [--image IMAGE] [--seed SEED] [--no-offload]\n"
)


def _fake_t2v(calls, order):
    mod = types.ModuleType("theama.inference.t2v")

    def load_pipeline(model, offload=True):
        calls["t2v_load"].append({"model": model, "offload": offload})
        return ("PIPE", None)

    def generate_frames(pipe, spec, prompt, seed=0, num_frames=1):
        calls["t2v_gen"].append(
            {"pipe": pipe, "spec": spec, "prompt": prompt,
             "seed": seed, "num_frames": num_frames}
        )
        return ["f1", "f2"]

    def save_frames(frames, frames_dir):
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        calls["save"].append({"frames": frames, "dir": frames_dir})
        return frames_dir

    mod.load_pipeline = load_pipeline
    mod.generate_frames = generate_frames
    mod.save_frames = save_frames
    return mod


def _fake_i2v(calls, order, *, explode_gen=False):
    mod = types.ModuleType("theama.inference.i2v")

    def load_i2v_pipeline(spec_name="ti2v-5b", offload=True):
        calls["i2v_load"].append({"model": spec_name, "offload": offload})
        return ("I2V_PIPE", None)

    def generate_frames_i2v(pipe, spec, image, prompt, seed=0, num_frames=1):
        calls["i2v_gen"].append(
            {"pipe": pipe, "spec": spec, "image": image, "prompt": prompt,
             "seed": seed, "num_frames": num_frames}
        )
        if explode_gen:
            raise RuntimeError("i2v boom")
        return ["g1"]

    mod.load_i2v_pipeline = load_i2v_pipeline
    mod.generate_frames_i2v = generate_frames_i2v
    return mod


def _setup(monkeypatch, *, explode_i2v=False, probe_info=None):
    calls = {"t2v_load": [], "t2v_gen": [], "i2v_load": [], "i2v_gen": [],
             "save": [], "mux": [], "probe": []}
    order = []
    monkeypatch.setitem(sys.modules, "theama.inference.t2v",
                        _fake_t2v(calls, order))
    monkeypatch.setitem(sys.modules, "theama.inference.i2v",
                        _fake_i2v(calls, order, explode_gen=explode_i2v))

    def fake_mux(frames_dir, out, fps):
        order.append("mux")
        calls["mux"].append({"frames_dir": Path(frames_dir),
                             "out": str(out), "fps": fps})
        Path(out).write_bytes(b"fake-mp4")

    def fake_probe(path):
        order.append("probe")
        calls["probe"].append(str(path))
        return dict(probe_info or PROBE_INFO)

    monkeypatch.setattr(pipeline, "mux_mp4", fake_mux)
    monkeypatch.setattr(pipeline, "probe_mp4", fake_probe)
    return calls, order


def _main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["theama.inference.pipeline"] + argv)
    return pipeline.main()


def _argparse_failure(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["theama.inference.pipeline"] + argv)
    with pytest.raises(SystemExit) as excinfo:
        pipeline.main()
    captured = capsys.readouterr()
    return excinfo.value.code, captured.out, captured.err


# ---------------------------------------------------------------- argparse


def test_missing_both_required_exact_stderr(monkeypatch, capsys):
    code, out, err = _argparse_failure(monkeypatch, capsys, ["--seconds", "2"])
    assert code == 2
    assert out == ""
    assert err == (USAGE_BLOCK + "theama.inference.pipeline: error: "
                                 "the following arguments are required: "
                                 "--prompt, --out\n")


def test_missing_out_exact_error_line(monkeypatch, capsys, tmp_path):
    code, out, err = _argparse_failure(monkeypatch, capsys, ["--prompt", "p"])
    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "theama.inference.pipeline: error: the following arguments are "
        "required: --out")


def test_missing_prompt_exact_error_line(monkeypatch, capsys, tmp_path):
    code, out, err = _argparse_failure(
        monkeypatch, capsys, ["--out", str(tmp_path / "o.mp4")])
    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "theama.inference.pipeline: error: the following arguments are "
        "required: --prompt")


def test_invalid_seconds_value(monkeypatch, capsys, tmp_path):
    code, out, err = _argparse_failure(
        monkeypatch, capsys,
        ["--prompt", "p", "--out", str(tmp_path / "o.mp4"),
         "--seconds", "abc"])
    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "theama.inference.pipeline: error: argument --seconds: "
        "invalid float value: 'abc'")


def test_invalid_seed_value(monkeypatch, capsys, tmp_path):
    code, out, err = _argparse_failure(
        monkeypatch, capsys,
        ["--prompt", "p", "--out", str(tmp_path / "o.mp4"),
         "--seed", "abc"])
    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "theama.inference.pipeline: error: argument --seed: "
        "invalid int value: 'abc'")


def test_unrecognized_argument(monkeypatch, capsys, tmp_path):
    code, out, err = _argparse_failure(
        monkeypatch, capsys,
        ["--prompt", "p", "--out", str(tmp_path / "o.mp4"), "--bogus"])
    assert code == 2
    assert out == ""
    assert err.splitlines()[-1] == (
        "theama.inference.pipeline: error: unrecognized arguments: --bogus")


# ------------------------------------------------------- --seconds quirks


def test_seconds_zero_falsy_falls_back_to_native(monkeypatch, tmp_path):
    """quirk: `if args.seconds` is a truthiness gate — 0.0 skips
    frames_for_seconds entirely and falls back to the model native."""
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "0"])
    assert rc == 0
    assert calls["t2v_gen"][0]["num_frames"] == TI2V.num_frames == 121


def test_seconds_negative_passthrough_quirk(monkeypatch, tmp_path):
    """quirk: no validation gate — negative seconds flows through
    frames_for_seconds and the negative frame count reaches generate."""
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "-1"])
    assert rc == 0
    assert frames_for_seconds(TI2V, -1.0) == -23  # probed registry value
    assert calls["t2v_gen"][0]["num_frames"] == -23


def test_seconds_tiny_snaps_up_to_five(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "0.1"])
    assert rc == 0
    assert frames_for_seconds(TI2V, 0.1) == 5
    assert calls["t2v_gen"][0]["num_frames"] == 5


def test_seconds_negative_tiny_snaps_to_one(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "-0.04"])
    assert rc == 0
    assert frames_for_seconds(TI2V, -0.04) == 1  # banker's-round path
    assert calls["t2v_gen"][0]["num_frames"] == 1


def test_seconds_with_a14b_uses_16fps_cadence(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--model", "t2v-a14b", "--seconds", "2"])
    assert rc == 0
    assert frames_for_seconds(A14B, 2.0) == 33  # 2*16+1, already 4k+1
    assert calls["t2v_gen"][0]["num_frames"] == 33


def test_frames_for_seconds_not_evaluated_when_omitted(monkeypatch,
                                                       tmp_path):
    """--seconds omitted -> the frames_for_seconds call is skipped lazily."""
    calls, _ = _setup(monkeypatch)

    def bomb(spec, seconds):
        raise AssertionError("frames_for_seconds must not be called")

    monkeypatch.setattr(pipeline, "frames_for_seconds", bomb)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4")])
    assert rc == 0
    assert calls["t2v_gen"][0]["num_frames"] == 121


# ---------------------------------------------------------- branch quirks


def test_empty_image_string_selects_t2v_branch(monkeypatch, tmp_path):
    """quirk: `if args.image` is a truthiness gate — an empty --image
    string silently selects the T2V path instead of I2V."""
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--image", ""])
    assert rc == 0
    assert calls["t2v_load"] == [{"model": "ti2v-5b", "offload": True}]
    assert calls["i2v_load"] == [] and calls["i2v_gen"] == []


def test_i2v_no_offload_passthrough(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--image", "k.png", "--no-offload"])
    assert rc == 0
    assert calls["i2v_load"] == [{"model": "ti2v-5b", "offload": False}]


def test_i2v_seconds_override_flows_to_i2v_gen(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--image", "k.png", "--seconds", "2"])
    assert rc == 0
    assert calls["i2v_gen"][0]["num_frames"] == 49  # 2*24+1
    assert calls["t2v_gen"] == []


def test_i2v_a14b_model_spec_and_mux_fps(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out),
                             "--model", "i2v-a14b", "--image", "k.png"])
    assert rc == 0
    assert calls["i2v_load"][0]["model"] == "i2v-a14b"
    assert calls["i2v_gen"][0]["spec"] is I2V_A14B
    assert calls["i2v_gen"][0]["num_frames"] == 81
    assert calls["mux"] == [{"frames_dir": calls["save"][0]["dir"],
                             "out": str(out), "fps": 16}]
    assert calls["t2v_load"] == []


def test_i2v_generation_failure_propagates_without_mux(monkeypatch,
                                                       tmp_path):
    calls, _ = _setup(monkeypatch, explode_i2v=True)
    out = tmp_path / "o.mp4"
    with pytest.raises(RuntimeError, match="i2v boom"):
        _main(monkeypatch, ["--prompt", "p", "--out", str(out),
                            "--image", "k.png"])
    assert calls["mux"] == [] and calls["probe"] == []
    assert not out.exists()


# ------------------------------------------------------------ seed edges


def test_seed_negative_one_passthrough(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seed", "-1"])
    assert rc == 0
    assert calls["t2v_gen"][0]["seed"] == -1


def test_seed_zero_passthrough(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seed", "0"])
    assert rc == 0
    assert calls["t2v_gen"][0]["seed"] == 0


def test_seed_huge_passthrough(monkeypatch, tmp_path):
    calls, _ = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--seed", "9223372036854775808"])
    assert rc == 0
    assert calls["t2v_gen"][0]["seed"] == 2**63


# ----------------------------------------------------- summary formatting


def test_fps_rounded_to_int_in_summary(monkeypatch, tmp_path, capsys):
    """{fps:.0f} and {duration:.2f} rounding is applied to probe values."""
    _setup(monkeypatch, probe_info={"width": 640, "height": 360,
                                    "duration": 4.995, "fps": 23.976,
                                    "audio_codec": "aac"})
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out)])
    assert rc == 0
    line = capsys.readouterr().out.strip()
    assert line == f"wrote {out}: 640x360 5.00s @ 24fps, audio=aac"


def test_audio_codec_none_printed_literally(monkeypatch, tmp_path, capsys):
    """quirk: no guard on probe's audio_codec — None is str()-ified into
    the success line."""
    _setup(monkeypatch, probe_info={"width": 1280, "height": 704,
                                    "duration": 5.0, "fps": 24.0,
                                    "audio_codec": None})
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out)])
    assert rc == 0
    line = capsys.readouterr().out.strip()
    assert line == f"wrote {out}: 1280x704 5.00s @ 24fps, audio=None"


def test_summary_golden_a14b(monkeypatch, tmp_path, capsys):
    _setup(monkeypatch, probe_info={"width": 1280, "height": 720,
                                    "duration": 5.06, "fps": 16.0,
                                    "audio_codec": "aac"})
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out),
                             "--model", "t2v-a14b"])
    assert rc == 0
    line = capsys.readouterr().out.strip()
    assert line == f"wrote {out}: 1280x720 5.06s @ 16fps, audio=aac"


# -------------------------------------------------------------- ordering


def test_mux_runs_before_probe(monkeypatch, tmp_path):
    """probe verifies the file mux just wrote — order is contractual."""
    _, order = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4")])
    assert rc == 0
    assert order == ["mux", "probe"]
