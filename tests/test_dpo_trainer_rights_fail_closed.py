# SPDX-License-Identifier: Apache-2.0
"""The direct GPU trainer API must not bypass the pending rights verifier."""
import subprocess
import sys
from pathlib import Path

import pytest

TRAINER = Path(__file__).resolve().parents[1] / "src/theama/train/dpo.py"
MESSAGE = "DPO training is blocked: the training-rights verifier is not integrated."


@pytest.mark.parametrize("mode", ["init", "missing", "denied", "self_approved"])
def test_direct_trainer_blocks_before_heavy_imports(tmp_path, mode):
    out = tmp_path / "out"
    code = """
import runpy, sys
Trainer = runpy.run_path(sys.argv[1])["DPOWanTrainer"]
mode = sys.argv[2]
if mode == "init":
    Trainer({})
else:
    row = {}
    if mode != "missing":
        row["training_approved"] = mode == "self_approved"
    Trainer.train(Trainer.__new__(Trainer), [row], sys.argv[3])
"""
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code,
                             str(TRAINER), mode, str(out)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert f"RuntimeError: {MESSAGE}" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr
    assert not out.exists()
