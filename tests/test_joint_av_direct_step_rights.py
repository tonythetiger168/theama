# SPDX-License-Identifier: Apache-2.0
"""Direct optimizer entry must preserve the CLI/runner cache-rights block."""
from types import SimpleNamespace

import pytest
import torch

from theama.train.train_joint_av import JointAVTrainer


CACHE_FIELDS = ("index", "caption", "source", "training_evidence_id",
                "training_manifest_sha256")


def synthetic_batch():
    return {"audio_latent": torch.ones((1, 2, 3)),
            "video_tokens": torch.ones((1, 2, 3)),
            "cond": torch.ones((1, 3))}


class OptimizerTripwire:
    @property
    def optimizer(self):
        pytest.fail("optimizer inspected before cache rights guard")


@pytest.mark.parametrize("field", CACHE_FIELDS)
def test_direct_step_blocks_any_cache_metadata(field):
    batch = {**synthetic_batch(), field: None}
    with pytest.raises(RuntimeError, match="training-rights verifier"):
        JointAVTrainer.train_step(OptimizerTripwire(), batch)


def test_direct_step_does_not_trust_receipt_strings():
    batch = {**synthetic_batch(), **{k: ["synthetic"] for k in CACHE_FIELDS}}
    with pytest.raises(RuntimeError, match="training-rights verifier"):
        JointAVTrainer.train_step(OptimizerTripwire(), batch)


def test_unmarked_synthetic_batch_reaches_existing_optimizer_guard():
    with pytest.raises(RuntimeError, match="optimizer is not initialized"):
        JointAVTrainer.train_step(SimpleNamespace(optimizer=None), synthetic_batch())
