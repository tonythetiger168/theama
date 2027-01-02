# SPDX-License-Identifier: Apache-2.0
"""The legacy real-cache runner must not bypass the pending rights verifier."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_joint_av.py"
MESSAGE = "real-cache training is blocked: the training-rights verifier is not integrated"


@pytest.mark.parametrize("third_cache", [False, True])
def test_real_cli_refuses_before_dependencies_or_cache_access(tmp_path, third_cache):
    out = tmp_path / "out"
    args = ["--av-cache", str(tmp_path / "av"), "--text-cache", str(tmp_path / "text"),
            "--config", str(tmp_path / "config.yaml"), "--out", str(out)]
    if third_cache:
        args += ["--audio-text-cache", str(tmp_path / "audio_text"),
                 "--manifest", str(tmp_path / "manifest.jsonl")]
    # No site-packages: any eager model/dependency import is a regression.
    result = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), *args],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert MESSAGE in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()


def test_direct_real_call_is_blocked_before_imports():
    code = "import runpy, sys; runpy.run_path(sys.argv[1])['_real'](None)"
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(SCRIPT)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert MESSAGE in result.stderr
    assert "Traceback" not in result.stderr


def test_smoke_cli_still_routes_to_synthetic_path(tmp_path):
    code = """
import runpy, sys
p = sys.argv[1]
main = runpy.run_path(p)['main']
main.__globals__['_smoke'] = lambda args: 73
sys.argv = [p, '--smoke', '--out', sys.argv[2]]
raise SystemExit(main())
"""
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code,
                             str(SCRIPT), str(tmp_path / "out")],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 73, result.stderr
