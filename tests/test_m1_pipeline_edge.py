# SPDX-License-Identifier: Apache-2.0
"""Edge tests for src/theama/inference/pipeline.py (M1 one-shot CLI).

test_m1_pipeline_cli.py pins the happy-path wiring (default T2V flow,
--seconds snap, offload/seed passthrough, I2V branch select, fail-fast on
generation error, temp frames dir). This suite pins the boundary surface
that was left unpinned, all values probed against the real module first:

* argparse layer: required-flag funnels, exact 3.12 error messages, the
  sorted --model choose-from list, and the hardcoded prog= quirk (usage
  line ignores argv[0] entirely — unlike CLIs that take prog from argv0).
* --seconds quirks: 0 is *falsy* so it silently falls back to the model
  native frame count; negatives pass straight through frames_for_seconds
  and yield negative num_frames (no validation anywhere); 0.1 snaps up.
* --image "" is falsy -> the I2V branch is skipped and T2V runs (quirk).
* I2V branch edges: offload=False/--seed -1/--seconds 2 flow verbatim,
  save_frames still comes from the t2v module on the I2V path, and a
  loader rejection (e.g. non-I2V spec) propagates before mux/probe/print.
* seed extremes (0 / -1 / 2**63) and empty prompt pass through untouched.
* mux failure propagates: no probe, no summary line, no output file.
* probe-summary formatting: exact .2f duration / .0f fps rounding pins
  (incl. the 2.675 -> "2.67" float-repr quirk and 0.005 -> "0.01").

All pins were probed against the real pipeline + real config registry on
CPU; heavy modules (t2v/i2v loaders) are faked in sys.modules exactly as
in test_m1_pipeline_cli.py. No GPU, torch, diffusers, or ffmpeg required.
"""

import sys
import types
from pathlib import Path

import pytest

from theama.inference import pipeline
from theama.inference.config import MODELS

TI2V = MODELS["ti2v-5b"]    # 121f @ 24fps native
I2VA = MODELS["i2v-a14b"]   # 81f @ 16fps native

USAGE = (
    "usage: theama.inference.pipeline [-h] --prompt PROMPT --out OUT\n"
    "                                 [--seconds SECONDS]\n"
    "                                 [--model {i2v-a14b,t2v-a14b,ti2v-5b}]\n"
    "                                 [--image IMAGE] [--seed SEED] [--no-offload]\n"
)


def _fake_t2v(calls):
    mod = types.ModuleType("theama.inference.t2v")

    def load_pipeline(model, offload=True):
        calls["t2v_load"].append({"model": model, "offload": offload})
        return ("PIPE", None)

    def generate_frames(pipe, spec, prompt, seed=0, num_frames=1):
        calls["t2v_gen"].append(
            {"pipe": pipe, "spec": spec, "prompt": prompt,
             "seed": seed, "num_frames": num_frames}
        )
        return ["f1"]

    def save_frames(frames, frames_dir):
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        calls["save"].append({"frames": frames, "dir": frames_dir})
        return frames_dir

    mod.load_pipeline = load_pipeline
    mod.generate_frames = generate_frames
    mod.save_frames = save_frames
    return mod


def _fake_i2v(calls, *, reject=False):
    mod = types.ModuleType("theama.inference.i2v")

    def load_i2v_pipeline(spec_name="ti2v-5b", offload=True):
        calls["i2v_load"].append({"model": spec_name, "offload": offload})
        if reject:
            raise ValueError(f"{spec_name} is not I2V-capable (task=t2v)")
        return ("I2V_PIPE", None)

    def generate_frames_i2v(pipe, spec, image, prompt, seed=0, num_frames=1):
        calls["i2v_gen"].append(
            {"pipe": pipe, "spec": spec, "image": image, "prompt": prompt,
             "seed": seed, "num_frames": num_frames}
        )
        return ["g1"]

    mod.load_i2v_pipeline = load_i2v_pipeline
    mod.generate_frames_i2v = generate_frames_i2v
    return mod


def _setup(monkeypatch, *, i2v_reject=False, mux_explode=False,
           probe_info=None):
    calls = {"t2v_load": [], "t2v_gen": [], "i2v_load": [], "i2v_gen": [],
             "save": [], "mux": [], "probe": []}
    monkeypatch.setitem(sys.modules, "theama.inference.t2v",
                        _fake_t2v(calls))
    monkeypatch.setitem(sys.modules, "theama.inference.i2v",
                        _fake_i2v(calls, reject=i2v_reject))
    info = probe_info or {"width": 1280, "height": 704, "duration": 5.04,
                          "fps": 24.0, "audio_codec": "aac"}

    def fake_mux(frames_dir, out, fps):
        calls["mux"].append({"frames_dir": Path(frames_dir),
                             "out": str(out), "fps": fps})
        if mux_explode:
            raise RuntimeError("mux-boom")
        Path(out).write_bytes(b"fake-mp4")

    def fake_probe(path):
        calls["probe"].append(str(path))
        return dict(info)

    monkeypatch.setattr(pipeline, "mux_mp4", fake_mux)
    monkeypatch.setattr(pipeline, "probe_mp4", fake_probe)
    return calls


def _main(monkeypatch, argv, *, argv0="theama.inference.pipeline"):
    monkeypatch.setattr(sys, "argv", [argv0] + argv)
    return pipeline.main()


# ---------------------------------------------------------------- argparse

def test_missing_prompt_exact_stderr(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--out", str(tmp_path / "o.mp4")])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "the following arguments are required: --prompt\n"
    )


def test_missing_out_exact_stderr(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--prompt", "p"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "the following arguments are required: --out\n"
    )


def test_missing_both_required_listed_together(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, [])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "the following arguments are required: --prompt, --out\n"
    )


def test_unknown_flag_exact_message(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--prompt", "p", "--out",
                            str(tmp_path / "o.mp4"), "--bogus"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(
        "theama.inference.pipeline: error: unrecognized arguments: --bogus\n"
    )
    assert captured.err.startswith(USAGE)


def test_seed_non_int_exact_message(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--prompt", "p", "--out",
                            str(tmp_path / "o.mp4"), "--seed", "abc"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "argument --seed: invalid int value: 'abc'\n"
    )


def test_seconds_non_float_exact_message(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--prompt", "p", "--out",
                            str(tmp_path / "o.mp4"), "--seconds", "abc"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "argument --seconds: invalid float value: 'abc'\n"
    )


def test_model_choice_message_lists_sorted_registry(monkeypatch, tmp_path,
                                                    capsys):
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--prompt", "p", "--out",
                            str(tmp_path / "o.mp4"), "--model", "wan-9x"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    # 3.12 unquoted choose-from, sorted registry order
    assert captured.err == (
        USAGE + "theama.inference.pipeline: error: "
        "argument --model: invalid choice: 'wan-9x' "
        "(choose from i2v-a14b, t2v-a14b, ti2v-5b)\n"
    )


def test_prog_hardcoded_ignores_argv0(monkeypatch, tmp_path, capsys):
    """prog= is pinned in source: usage shows the module name even when
    argv[0] is something else entirely (unlike argv0-derived CLIs)."""
    monkeypatch.setenv("COLUMNS", "80")
    _setup(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _main(monkeypatch, ["--out", str(tmp_path / "o.mp4")],
              argv0="totally-different-name")
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("usage: theama.inference.pipeline ")
    assert "totally-different-name" not in captured.err


# -------------------------------------------------------- --seconds quirks

@pytest.mark.parametrize("seconds,expected", [
    ("0", 121),     # quirk: 0.0 is falsy -> native fallback, NOT an error
    ("-1", -23),    # quirk: negative passes through frames_for_seconds
    ("0.1", 5),     # snap-up to minimum 4k+1
    ("0.5", 13),
    ("2", 49),
    ("30", 721),
])
def test_seconds_boundary_values(monkeypatch, tmp_path, seconds, expected):
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--seconds", seconds])
    assert rc == 0
    assert calls["t2v_gen"][0]["num_frames"] == expected


def test_seconds_zero_falls_back_to_native_identity(monkeypatch, tmp_path):
    """--seconds 0 must hit the exact same native value as omitting the
    flag (falsy fallback), not frames_for_seconds(spec, 0.0) == 1."""
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "0"])
    assert rc == 0
    assert calls["t2v_gen"][0]["num_frames"] == TI2V.num_frames == 121


def test_seconds_negative_flows_verbatim_to_mux_too(monkeypatch, tmp_path):
    """Negative seconds yields negative num_frames yet the run still
    completes: mux is called with the spec fps regardless (no guard)."""
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seconds", "-1"])
    assert rc == 0
    assert calls["t2v_gen"][0]["num_frames"] == -23
    assert calls["mux"][0]["fps"] == TI2V.fps


# ------------------------------------------------------------ --image quirk

def test_image_empty_string_takes_t2v_branch(monkeypatch, tmp_path):
    """quirk: --image "" is falsy -> I2V branch skipped entirely."""
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--image", ""])
    assert rc == 0
    assert calls["t2v_load"] == [{"model": "ti2v-5b", "offload": True}]
    assert calls["i2v_load"] == [] and calls["i2v_gen"] == []


# -------------------------------------------------------------- I2V edges

def test_i2v_branch_full_flag_flow(monkeypatch, tmp_path):
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--image", "k.png", "--model", "i2v-a14b",
                             "--no-offload", "--seed", "-1",
                             "--seconds", "2"])
    assert rc == 0
    assert calls["i2v_load"] == [{"model": "i2v-a14b", "offload": False}]
    gen = calls["i2v_gen"][0]
    assert gen["spec"] is I2VA
    assert gen["image"] == "k.png"
    assert gen["seed"] == -1
    assert gen["num_frames"] == 33  # 2s * 16fps + 1, already 4k+1
    assert calls["t2v_load"] == [] and calls["t2v_gen"] == []
    assert calls["mux"][0]["fps"] == 16


def test_i2v_branch_negative_seconds(monkeypatch, tmp_path):
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"),
                             "--image", "k.png", "--model", "i2v-a14b",
                             "--seconds", "-1"])
    assert rc == 0
    assert calls["i2v_gen"][0]["num_frames"] == -15  # -16 + 1, no guard


def test_i2v_branch_still_uses_t2v_save_frames(monkeypatch, tmp_path):
    """Lazy-import economy: even on the I2V path, save_frames is imported
    from the t2v module (shared helper) into a cleaned temp dir."""
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--image", "k.png"])
    assert rc == 0
    assert calls["i2v_gen"][0]["num_frames"] == TI2V.num_frames
    assert calls["save"][0]["frames"] == ["g1"]
    assert not calls["save"][0]["dir"].exists()  # TemporaryDirectory
    assert calls["mux"][0]["frames_dir"] == calls["save"][0]["dir"]


def test_i2v_loader_rejection_propagates_before_mux(monkeypatch, tmp_path,
                                                    capsys):
    """A non-I2V spec is rejected inside load_i2v_pipeline; the pipeline
    layer adds no guard, so the ValueError propagates and nothing is
    muxed, probed, or printed."""
    calls = _setup(monkeypatch, i2v_reject=True)
    out = tmp_path / "o.mp4"
    with pytest.raises(ValueError,
                       match=r"^t2v-a14b is not I2V-capable \(task=t2v\)$"):
        _main(monkeypatch, ["--prompt", "p", "--out", str(out),
                            "--image", "k.png", "--model", "t2v-a14b"])
    assert calls["mux"] == [] and calls["probe"] == []
    assert capsys.readouterr().out == ""
    assert not out.exists()


# -------------------------------------------------------------- seed edges

@pytest.mark.parametrize("seed", ["0", "-1", "9223372036854775808"])
def test_seed_extremes_pass_verbatim(monkeypatch, tmp_path, seed):
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4"), "--seed", seed])
    assert rc == 0
    assert calls["t2v_gen"][0]["seed"] == int(seed)


# ------------------------------------------------------------ prompt edges

def test_empty_prompt_flows_verbatim(monkeypatch, tmp_path):
    calls = _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "", "--out",
                             str(tmp_path / "o.mp4")])
    assert rc == 0
    assert calls["t2v_gen"][0]["prompt"] == ""


# -------------------------------------------------------------- mux failure

def test_mux_failure_propagates_without_probe_or_summary(monkeypatch,
                                                         tmp_path, capsys):
    calls = _setup(monkeypatch, mux_explode=True)
    out = tmp_path / "o.mp4"
    with pytest.raises(RuntimeError, match="^mux-boom$"):
        _main(monkeypatch, ["--prompt", "p", "--out", str(out)])
    assert calls["probe"] == []
    assert capsys.readouterr().out == ""
    assert not out.exists()


# ------------------------------------------------------- summary formatting

def test_summary_format_base_golden(monkeypatch, tmp_path, capsys):
    _setup(monkeypatch)
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out)])
    assert rc == 0
    assert capsys.readouterr().out == (
        f"wrote {out}: 1280x704 5.04s @ 24fps, audio=aac\n"
    )


@pytest.mark.parametrize("info,expected", [
    ({"width": 1280, "height": 720, "duration": 5.0625, "fps": 16.0,
      "audio_codec": "aac"}, "1280x720 5.06s @ 16fps, audio=aac"),
    ({"width": 640, "height": 360, "duration": 2.675, "fps": 24.0,
      "audio_codec": "none"}, "640x360 2.67s @ 24fps, audio=none"),
    ({"width": 1, "height": 1, "duration": 0.005, "fps": 23.976,
      "audio_codec": "aac"}, "1x1 0.01s @ 24fps, audio=aac"),
])
def test_summary_rounding_variants(monkeypatch, tmp_path, capsys,
                                   info, expected):
    """duration uses .2f (2.675 -> '2.67' float-repr quirk; 0.005 -> '0.01'
    rounds up), fps uses .0f (23.976 -> '24')."""
    _setup(monkeypatch, probe_info=info)
    out = tmp_path / "o.mp4"
    rc = _main(monkeypatch, ["--prompt", "p", "--out", str(out)])
    assert rc == 0
    assert capsys.readouterr().out == f"wrote {out}: {expected}\n"


def test_success_returns_exact_int_zero(monkeypatch, tmp_path):
    _setup(monkeypatch)
    rc = _main(monkeypatch, ["--prompt", "p", "--out",
                             str(tmp_path / "o.mp4")])
    assert rc == 0 and isinstance(rc, int)
