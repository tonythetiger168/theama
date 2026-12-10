# SPDX-License-Identifier: Apache-2.0
"""Boundary pins for scripts/run_vbench.py beyond tests/test_m1_vbench_gate.py.

Base suite covers the happy-path gate (key priority, 0-100 normalization,
inclusive tolerance, CLI pass/fail/exit-2 trio). This file pins the
edges observed against the real module + CLI: first-known-key-wins (no
fallthrough), nan/inf/bool float() coercions, normalize passthroughs,
gate NaN/negative-tolerance/float-repr boundary, --dims bare fallback
quirk, --full dimension_list=None, evaluate() kwarg contract, the
"delta prints +0.0200 but FAILS" float boundary, nan CLI verdict line,
no-target-before-parse ordering, and torch-only ImportError message.
All values were probed against the real script first (probe-then-pin).
CPU only: no GPU, torch, or real vbench install required.
"""

import importlib.util
import io
import math
import sys
import types
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "run_vbench", ROOT / "scripts" / "run_vbench.py"
)
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)

SIX_DIM = [
    "subject_consistency", "background_consistency", "motion_smoothness",
    "dynamic_degree", "aesthetic_quality", "imaging_quality",
]


# ------------------------------------------------------------- pure fns


def test_extract_first_known_key_wins_even_when_bad():
    # "overall" is checked first; a bad value returns None immediately —
    # the later good "total_score" is never consulted.
    assert rv.extract_overall({"overall": "bad", "total_score": 0.8}) is None


def test_extract_nan_and_inf_strings_coerce():
    assert math.isnan(rv.extract_overall({"overall": "nan"}))
    assert rv.extract_overall({"overall": "inf"}) == float("inf")


def test_extract_bool_coerces_to_float():
    assert rv.extract_overall({"overall": True}) == 1.0


def test_extract_empty_string_and_list_value_are_none():
    assert rv.extract_overall({"overall": ""}) is None
    assert rv.extract_overall({"vbench_score": [0.9]}) is None


def test_normalize_zero_negative_and_hundred():
    assert rv.normalize_overall(0.0) == 0.0
    assert rv.normalize_overall(-5.0) == -5.0
    assert rv.normalize_overall(100.0) == pytest.approx(1.0)


def test_normalize_bool_true_passthrough_identity():
    # True > 1.5 is False, so the bool passes through unscaled.
    assert rv.normalize_overall(True) is True


def test_normalize_just_above_1_5_scales():
    assert rv.normalize_overall(1.500001) == pytest.approx(0.01500001)


def test_gate_nan_never_passes():
    assert rv.gate_passed(float("nan"), 0.8681, 0.02) is False


def test_gate_zero_tolerance_exact_match_only():
    assert rv.gate_passed(0.5, 0.5, 0.0) is True
    assert rv.gate_passed(0.5 + 1e-12, 0.5, 0.0) is False


def test_gate_negative_tolerance_never_passes():
    assert rv.gate_passed(0.8681, 0.8681, -0.01) is False


def test_gate_float_repr_boundary_quirk():
    # 0.8881 - 0.8681 is 0.020000000000000018 > 0.02, so the gate FAILS
    # even though the delta rounds to exactly +0.0200 when printed.
    assert 0.8881 - 0.8681 == 0.020000000000000018
    assert rv.gate_passed(0.8881, 0.8681, 0.02) is False
    assert rv.gate_passed(0.8880, 0.8681, 0.02) is True


# ------------------------------------------------------------------ CLI


def _fake_vbench(monkeypatch, result, capture):
    """Fake torch + vbench; capture VBench init args and evaluate kwargs."""
    torch = types.ModuleType("torch")
    torch.device = lambda name: name

    vbench = types.ModuleType("vbench")

    class VBench:
        def __init__(self, device, cache_dir, out_dir):
            capture["init"] = (device, cache_dir, out_dir)

        def evaluate(self, videos_path, name, dimension_list, mode):
            capture["eval"] = dict(
                videos_path=videos_path, name=name,
                dimension_list=dimension_list, mode=mode)
            return result

    vbench.VBench = VBench
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vbench", vbench)


def _videos_dir(tmp_path: Path, n: int = 1) -> Path:
    vdir = tmp_path / "videos"
    vdir.mkdir()
    for i in range(n):
        (vdir / f"T2V-{i:03d}.mp4").write_bytes(b"fake")
    return vdir


def _run_cli(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["run_vbench.py"] + argv)
    code = rv.main()
    out = capsys.readouterr()
    return code, out.out, out.err


def test_argparse_missing_videos_exit_2(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_vbench.py"])
    with pytest.raises(SystemExit) as exc:
        rv.main()
    assert exc.value.code == 2


def test_argparse_invalid_model_exit_2(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv",
                        ["run_vbench.py", "--videos", str(tmp_path),
                         "--model", "bogus"])
    with pytest.raises(SystemExit) as exc:
        rv.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice: 'bogus'" in err
    assert "choose from t2v-a14b, ti2v-5b" in err


def test_full_flag_sends_dimension_list_none(monkeypatch, capsys, tmp_path):
    cap = {}
    _fake_vbench(monkeypatch, {"overall": 0.8701}, cap)
    code, out, _ = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path)), "--full"])
    assert code == 0
    assert out.splitlines()[0] == "evaluating 1 videos, dims=ALL 16"
    assert cap["eval"]["dimension_list"] is None


def test_dims_bare_falls_back_to_six_dim_subset(monkeypatch, capsys, tmp_path):
    # nargs="*" makes a bare --dims an empty list, which is falsy — the
    # override silently collapses to the reference six-dim subset.
    cap = {}
    _fake_vbench(monkeypatch, {"overall": 0.8701}, cap)
    code, out, _ = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path)), "--dims"])
    assert code == 0
    assert f"dims={SIX_DIM}" in out.splitlines()[0]
    assert cap["eval"]["dimension_list"] == SIX_DIM


def test_dims_single_value_passthrough(monkeypatch, capsys, tmp_path):
    cap = {}
    _fake_vbench(monkeypatch, {"overall": 0.8701}, cap)
    code, out, _ = _run_cli(
        monkeypatch, capsys,
        ["--videos", str(_videos_dir(tmp_path)), "--dims", "aesthetic_quality"])
    assert code == 0
    assert "dims=['aesthetic_quality']" in out.splitlines()[0]
    assert cap["eval"]["dimension_list"] == ["aesthetic_quality"]


def test_vbench_init_and_evaluate_kwarg_contract(monkeypatch, capsys, tmp_path):
    cap = {}
    _fake_vbench(monkeypatch, {"overall": 0.8701}, cap)
    vdir = _videos_dir(tmp_path)
    code, _, _ = _run_cli(monkeypatch, capsys, ["--videos", str(vdir)])
    assert code == 0
    device, cache_dir, out_dir = cap["init"]
    assert device == "cuda"
    assert cache_dir == str(ROOT / "eval" / "vbench_cache")
    assert out_dir == str(ROOT / "eval" / "vbench_out")
    assert cap["eval"] == {
        "videos_path": str(vdir),
        "name": "t2v-a14b-m1",
        "dimension_list": SIX_DIM,
        "mode": "custom_input",
    }


def test_ti2v_evaluate_name_kwarg(monkeypatch, capsys, tmp_path):
    cap = {}
    _fake_vbench(monkeypatch, {"overall": 0.5}, cap)
    code, out, _ = _run_cli(
        monkeypatch, capsys,
        ["--videos", str(_videos_dir(tmp_path)), "--model", "ti2v-5b"])
    assert code == 0
    assert cap["eval"]["name"] == "ti2v-5b-m1"
    assert "ti2v-5b-m1_results.json" in out


def test_nonexistent_videos_dir_exit_2(monkeypatch, capsys, tmp_path):
    _fake_vbench(monkeypatch, {"overall": 0.8681}, {})
    missing = tmp_path / "no_such_dir"
    code, out, err = _run_cli(monkeypatch, capsys, ["--videos", str(missing)])
    assert code == 2
    assert out == ""
    assert err == f"no MP4s in {missing}\n"


def test_float_boundary_prints_plus_00200_but_fails(monkeypatch, capsys, tmp_path):
    _fake_vbench(monkeypatch, {"overall": 0.8881}, {})
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path))])
    assert code == 1
    assert out.splitlines()[-1] == (
        "overall=0.8881  reference=0.8681  delta=+0.0200  tolerance=±0.02")
    assert err == "FAIL: outside tolerance — check eval config parity first\n"


def test_nan_overall_cli_verdict_line(monkeypatch, capsys, tmp_path):
    _fake_vbench(monkeypatch, {"overall": "nan"}, {})
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path))])
    assert code == 1
    assert out.splitlines()[-1] == (
        "overall=nan  reference=0.8681  delta=+nan  tolerance=±0.02")
    assert err == "FAIL: outside tolerance — check eval config parity first\n"


def test_ti2v_no_target_wins_over_unparsable_result(monkeypatch, capsys, tmp_path):
    # The no-reference branch is checked before the overall is parsed, so
    # even a garbage VBench result exits 0 for ti2v-5b.
    _fake_vbench(monkeypatch, {"junk": "x"}, {})
    code, out, err = _run_cli(
        monkeypatch, capsys,
        ["--videos", str(_videos_dir(tmp_path)), "--model", "ti2v-5b"])
    assert code == 0
    assert "no reference score for this model" in out
    assert err == ""


def test_evaluate_exception_propagates(monkeypatch, tmp_path):
    torch = types.ModuleType("torch")
    torch.device = lambda name: name
    vbench = types.ModuleType("vbench")

    class VBench:
        def __init__(self, *args):
            pass

        def evaluate(self, **kwargs):
            raise RuntimeError("gpu boom")

    vbench.VBench = VBench
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vbench", vbench)
    monkeypatch.setattr(sys, "argv",
                        ["run_vbench.py", "--videos", str(_videos_dir(tmp_path))])
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        with pytest.raises(RuntimeError, match="gpu boom"):
            rv.main()


def test_torch_missing_alone_gives_vbench_message(monkeypatch, capsys, tmp_path):
    # Both imports share one try block: a torch-only ImportError still
    # reports "vbench not installed".
    monkeypatch.setitem(sys.modules, "torch", None)
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path))])
    assert code == 2
    assert out == ""
    assert err == "vbench not installed: pip install vbench\n"


def test_exact_pass_output_line_sequence(monkeypatch, capsys, tmp_path):
    _fake_vbench(monkeypatch, {"overall": 0.8681}, {})
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--videos", str(_videos_dir(tmp_path))])
    assert code == 0
    assert err == ""
    assert out.splitlines() == [
        f"evaluating 1 videos, dims={SIX_DIM}",
        f"raw results: {ROOT / 'eval' / 'vbench_out' / 't2v-a14b-m1_results.json'}",
        "overall=0.8681  reference=0.8681  delta=+0.0000  tolerance=±0.02",
        "PASS: within ±2% of the BF16 reference",
    ]
