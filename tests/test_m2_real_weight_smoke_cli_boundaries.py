# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/smoke_m2_real_weights.py (CLI layer).

tests/test_m2_real_weight_smoke.py covers the happy paths: run_dac_smoke /
run_wan_smoke orchestration, the local-diffusers loader, and a successful
parse of both subcommands. The CLI boundary surface was unpinned — this file
nails it down. All probes were taken against the real script first
(probe scripts: /tmp/wl319_1002b/probe_cli.py, probe_dispatch.py).

Pure CPU: argparse behaviour is exercised on the real parser, and the _dac /
_wan dispatchers are driven with fake codec/adapter/smoke functions
(monkeypatched), so no checkpoints, no GPU, no network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "smoke_m2_real_weights", ROOT / "scripts" / "smoke_m2_real_weights.py"
)
smoke_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke_cli)

PROG = "smoke_m2_real_weights.py"


@pytest.fixture()
def fixed_terminal(monkeypatch):
    """argparse usage wrapping follows COLUMNS; pin it for byte-exact stderr."""
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(sys, "argv", [PROG])


def _parse_error(parser, argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(argv)
    captured = capsys.readouterr()
    return excinfo.value.code, captured.out, captured.err


# ---------------------------------------------------------------------------
# argparse failures
# ---------------------------------------------------------------------------


class TestArgparseFailures:
    def test_no_subcommand_requires_command(self, fixed_terminal, capsys):
        code, out, err = _parse_error(smoke_cli.build_parser(), [], capsys)
        assert code == 2
        assert out == ""
        assert err == (
            f"usage: {PROG} [-h] {{dac,wan}} ...\n"
            f"{PROG}: error: the following arguments are required: command\n"
        )

    def test_unknown_subcommand_invalid_choice(self, fixed_terminal, capsys):
        code, out, err = _parse_error(smoke_cli.build_parser(), ["bogus"], capsys)
        assert code == 2
        assert out == ""
        assert err == (
            f"usage: {PROG} [-h] {{dac,wan}} ...\n"
            f"{PROG}: error: argument command: invalid choice: 'bogus'"
            " (choose from dac, wan)\n"
        )

    def test_dac_missing_out(self, fixed_terminal, capsys):
        code, out, err = _parse_error(smoke_cli.build_parser(), ["dac"], capsys)
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} dac: error: the following arguments are required: --out"
        )

    def test_wan_missing_out(self, fixed_terminal, capsys):
        code, out, err = _parse_error(smoke_cli.build_parser(), ["wan"], capsys)
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} wan: error: the following arguments are required: --out"
        )

    def test_dac_seconds_invalid_float(self, fixed_terminal, capsys):
        code, out, err = _parse_error(
            smoke_cli.build_parser(), ["dac", "--out", "x", "--seconds", "abc"], capsys
        )
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} dac: error: argument --seconds: invalid float value: 'abc'"
        )

    def test_wan_dtype_outside_choices(self, fixed_terminal, capsys):
        code, out, err = _parse_error(
            smoke_cli.build_parser(), ["wan", "--out", "x", "--dtype", "float64"], capsys
        )
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} wan: error: argument --dtype: invalid choice: 'float64'"
            " (choose from bfloat16, float16, float32)"
        )

    def test_wan_latent_frames_invalid_int(self, fixed_terminal, capsys):
        code, out, err = _parse_error(
            smoke_cli.build_parser(),
            ["wan", "--out", "x", "--latent-frames", "1.5"],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} wan: error: argument --latent-frames: invalid int value: '1.5'"
        )

    def test_wan_bridge_location_outside_choices(self, fixed_terminal, capsys):
        code, out, err = _parse_error(
            smoke_cli.build_parser(),
            ["wan", "--out", "x", "--bridge-location", "middle"],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert err.splitlines()[-1] == (
            f"{PROG} wan: error: argument --bridge-location: invalid choice: 'middle'"
            " (choose from latent_pre_backbone, wan_blocks)"
        )

    def test_unknown_flag_uses_top_level_usage(self, fixed_terminal, capsys):
        # Unrecognized args are reported by the *top-level* parser, so the
        # usage line is the one-liner, not the wan subcommand form.
        code, out, err = _parse_error(
            smoke_cli.build_parser(), ["wan", "--out", "x", "--bogus", "1"], capsys
        )
        assert code == 2
        assert out == ""
        assert err == (
            f"usage: {PROG} [-h] {{dac,wan}} ...\n"
            f"{PROG}: error: unrecognized arguments: --bogus 1\n"
        )


# ---------------------------------------------------------------------------
# argparse defaults / stored values
# ---------------------------------------------------------------------------


class TestArgparseValues:
    def test_wan_defaults(self):
        ns = smoke_cli.build_parser().parse_args(["wan", "--out", "x"])
        assert ns.command == "wan"
        assert ns.model_path is None  # omitted -> user-side resolution downstream
        assert ns.device == "cuda"
        assert ns.dtype == "bfloat16"
        assert (ns.audio_frames, ns.text_length) == (8, 16)
        assert (ns.latent_frames, ns.latent_height, ns.latent_width) == (1, 2, 2)
        assert ns.learning_rate == pytest.approx(1e-4)
        assert ns.bridge_location == "latent_pre_backbone"
        assert ns.bridge_lora_rank == 0
        assert ns.bridge_lora_alpha is None  # no default: follows rank downstream
        assert ns.bridge_time_rope is False
        assert ns.bridge_qk_norm is False
        assert ns.seed == 42
        assert ns.handler is smoke_cli._wan

    def test_dac_defaults(self):
        ns = smoke_cli.build_parser().parse_args(["dac", "--out", "x"])
        assert ns.command == "dac"
        assert ns.weights is None
        assert ns.device == "cuda"
        assert ns.seconds == 1.0
        assert ns.handler is smoke_cli._dac

    def test_flag_values_stored_verbatim(self):
        ns = smoke_cli.build_parser().parse_args(
            [
                "wan", "--out", "x",
                "--bridge-lora-alpha", "0.5",
                "--bridge-time-rope", "--bridge-qk-norm",
                "--seed", "-1",
            ]
        )
        assert ns.bridge_lora_alpha == 0.5
        assert ns.bridge_time_rope is True
        assert ns.bridge_qk_norm is True
        assert ns.seed == -1  # negative seed accepted as-is


# ---------------------------------------------------------------------------
# _wan dispatch (fake adapter + fake smoke)
# ---------------------------------------------------------------------------


def _patch_wan(monkeypatch, report=None, recorder=None):
    import theama.model.wan_adapter as wa

    events = recorder if recorder is not None else []

    class FakeAdapter:
        @classmethod
        def from_pretrained(cls, name, model_path=None, device=None, dtype=None):
            events.append(
                ("from_pretrained", name, model_path, device, dtype)
            )
            return "ADAPTER"

    def fake_reset(device):
        events.append(("reset", device))

    def fake_run_wan(video, **kw):
        events.append(("run_wan", video, kw))
        return report if report is not None else {"status": "ok"}

    monkeypatch.setattr(wa.WanVideoAdapter, "from_pretrained", FakeAdapter.from_pretrained)
    monkeypatch.setattr(smoke_cli, "reset_cuda_peak", fake_reset)
    monkeypatch.setattr(smoke_cli, "run_wan_smoke", fake_run_wan)
    return events


class TestWanDispatch:
    def test_forwards_every_argument_verbatim(self, monkeypatch, tmp_path, capsys):
        events = _patch_wan(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            [
                "wan", "--model-path", "/models/ti2v", "--out", str(tmp_path),
                "--device", "cpu", "--dtype", "float16",
                "--audio-frames", "3", "--text-length", "5",
                "--latent-frames", "2", "--latent-height", "4", "--latent-width", "6",
                "--learning-rate", "0.5",
                "--bridge-location", "wan_blocks",
                "--bridge-lora-rank", "8", "--bridge-lora-alpha", "16",
                "--bridge-time-rope", "--bridge-qk-norm", "--seed", "7",
            ]
        )
        assert smoke_cli._wan(ns) == 0
        # reset happens before any weight load.
        assert events[0] == ("reset", "cpu")
        assert events[1] == (
            "from_pretrained", "ti2v-5b", "/models/ti2v", "cpu", torch.float16
        )
        kind, video, kw = events[2]
        assert kind == "run_wan"
        assert video == "ADAPTER"
        assert kw == {
            "device": "cpu",
            "dtype": torch.float16,  # getattr(torch, args.dtype) mapping
            "audio_frames": 3,
            "text_length": 5,
            "latent_frames": 2,
            "latent_height": 4,
            "latent_width": 6,
            "learning_rate": 0.5,
            "bridge_location": "wan_blocks",
            "bridge_lora_rank": 8,
            "bridge_lora_alpha": 16.0,
            "bridge_time_rope": True,
            "bridge_qk_norm": True,
            "seed": 7,
        }

    @pytest.mark.parametrize(
        "flag,expected",
        [("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", torch.float32)],
    )
    def test_dtype_flag_maps_via_getattr(self, monkeypatch, tmp_path, capsys, flag, expected):
        events = _patch_wan(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            ["wan", "--out", str(tmp_path), "--device", "cpu", "--dtype", flag]
        )
        assert smoke_cli._wan(ns) == 0
        assert events[1][4] is expected
        assert events[2][2]["dtype"] is expected

    def test_omitted_model_path_forwards_none(self, monkeypatch, tmp_path, capsys):
        events = _patch_wan(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            ["wan", "--out", str(tmp_path), "--device", "cpu"]
        )
        assert smoke_cli._wan(ns) == 0
        assert events[1][2] is None

    def test_stdout_two_lines_and_report_bytes(
        self, monkeypatch, tmp_path, capsys
    ):
        report = {"status": "ok", "中": 1}  # non-ASCII must survive unescaped
        _patch_wan(monkeypatch, report=report)
        ns = smoke_cli.build_parser().parse_args(
            ["wan", "--out", str(tmp_path), "--device", "cpu"]
        )
        assert smoke_cli._wan(ns) == 0
        out = capsys.readouterr().out
        target = tmp_path / "m2_wan_smoke.json"
        assert out == (
            f"M2_WAN_SMOKE_OK report={target}\n"
            '{"status": "ok", "中": 1}\n'
        )
        assert target.read_bytes() == (
            '{\n  "status": "ok",\n  "中": 1\n}\n'
        ).encode("utf-8")

    def test_nested_out_dir_created(self, monkeypatch, tmp_path, capsys):
        _patch_wan(monkeypatch)
        deep = tmp_path / "deep" / "a" / "b"
        ns = smoke_cli.build_parser().parse_args(
            ["wan", "--out", str(deep), "--device", "cpu"]
        )
        assert smoke_cli._wan(ns) == 0
        assert (deep / "m2_wan_smoke.json").is_file()

    def test_smoke_exception_propagates_without_report(
        self, monkeypatch, tmp_path, capsys
    ):
        def boom(video, **kw):
            raise RuntimeError("contract failed")

        _patch_wan(monkeypatch)
        monkeypatch.setattr(smoke_cli, "run_wan_smoke", boom)
        ns = smoke_cli.build_parser().parse_args(
            ["wan", "--out", str(tmp_path), "--device", "cpu"]
        )
        with pytest.raises(RuntimeError, match="contract failed"):
            smoke_cli._wan(ns)
        assert capsys.readouterr().out == ""
        assert not (tmp_path / "m2_wan_smoke.json").exists()


# ---------------------------------------------------------------------------
# _dac dispatch (fake codec + fake smoke)
# ---------------------------------------------------------------------------


def _patch_dac(monkeypatch, report=None, recorder=None):
    import types

    import theama.model.dac_codec as dc

    events = recorder if recorder is not None else []

    class FakeCodec:
        spec = types.SimpleNamespace(sample_rate=8000)

        @classmethod
        def from_pretrained(cls, weights, device=None):
            events.append(("from_pretrained", weights, device))
            return cls()

    def fake_reset(device):
        events.append(("reset", device))

    def fake_run_dac(codec, device=None, seconds=None):
        events.append(("run_dac", codec, device, seconds))
        waveform = torch.zeros(1, 2, 16)
        restored = torch.zeros(1, 2, 16)
        return (report if report is not None else {"status": "ok"}), waveform, restored

    monkeypatch.setattr(dc.DACAudioCodec, "from_pretrained", FakeCodec.from_pretrained)
    monkeypatch.setattr(smoke_cli, "reset_cuda_peak", fake_reset)
    monkeypatch.setattr(smoke_cli, "run_dac_smoke", fake_run_dac)
    return events


class TestDacDispatch:
    def test_forwards_weights_device_seconds(self, monkeypatch, tmp_path, capsys):
        events = _patch_dac(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            ["dac", "--weights", "/w/dac.pth", "--out", str(tmp_path),
             "--device", "cpu", "--seconds", "0.25"]
        )
        assert smoke_cli._dac(ns) == 0
        assert events[0] == ("reset", "cpu")
        assert events[1] == ("from_pretrained", "/w/dac.pth", "cpu")
        kind, codec, device, seconds = events[2]
        assert kind == "run_dac"
        assert codec.spec.sample_rate == 8000
        assert (device, seconds) == ("cpu", 0.25)

    def test_omitted_weights_forwards_none(self, monkeypatch, tmp_path, capsys):
        events = _patch_dac(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            ["dac", "--out", str(tmp_path), "--device", "cpu"]
        )
        assert smoke_cli._dac(ns) == 0
        assert events[1] == ("from_pretrained", None, "cpu")

    def test_writes_wavs_at_codec_sample_rate(self, monkeypatch, tmp_path, capsys):
        import soundfile as sf

        _patch_dac(monkeypatch)
        ns = smoke_cli.build_parser().parse_args(
            ["dac", "--out", str(tmp_path), "--device", "cpu"]
        )
        assert smoke_cli._dac(ns) == 0
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "input.wav", "m2_dac_smoke.json", "reconstructed.wav",
        ]
        for name in ("input.wav", "reconstructed.wav"):
            data, rate = sf.read(str(tmp_path / name))
            assert rate == 8000
            assert data.shape == (16, 2)  # mono-audio tensor [1,2,16] -> (16,2) file

    def test_artifacts_injected_into_report_and_stdout(
        self, monkeypatch, tmp_path, capsys
    ):
        _patch_dac(monkeypatch, report={"status": "ok"})
        ns = smoke_cli.build_parser().parse_args(
            ["dac", "--out", str(tmp_path), "--device", "cpu"]
        )
        assert smoke_cli._dac(ns) == 0
        out = capsys.readouterr().out
        target = tmp_path / "m2_dac_smoke.json"
        assert out == (
            f"M2_DAC_SMOKE_OK report={target}\n"
            '{"status": "ok", "artifacts": ["input.wav", "reconstructed.wav"]}\n'
        )
        written = json.loads(target.read_text(encoding="utf-8"))
        assert written == {
            "status": "ok",
            "artifacts": ["input.wav", "reconstructed.wav"],
        }


# ---------------------------------------------------------------------------
# main() wiring
# ---------------------------------------------------------------------------


class TestMain:
    def test_main_returns_handler_exit_code(self, monkeypatch, tmp_path, capsys):
        _patch_wan(monkeypatch)
        monkeypatch.setattr(
            sys, "argv",
            [PROG, "wan", "--out", str(tmp_path), "--device", "cpu"],
        )
        assert smoke_cli.main() == 0
        assert (tmp_path / "m2_wan_smoke.json").is_file()
