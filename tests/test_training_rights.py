# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

from theama.data.training_rights import TrainingRightsError, verify_training_grant

SOURCE = b"synthetic test-only source"
CACHE = b"synthetic test-only cache"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def grant(**overrides):
    return dict(source_sha256=sha(SOURCE), cache_sha256=sha(CACHE),
                license="owned-explicit-training-grant", origin="reviewed-original",
                scope="joint_av", evidence_id="test-only-review", evaluation_only=False,
                **{}) | overrides


def registry(*rows):
    return json.dumps({"version": "training-rights-v1", "grants": rows}).encode()


def check(raw, **overrides):
    args = dict(registry_bytes=raw, trusted_registry_sha256=sha(raw),
                source_bytes=SOURCE, cache_bytes=CACHE, scope="joint_av")
    return verify_training_grant(**(args | overrides))


def test_positive_exact_pair():
    assert check(registry(grant())) == "test-only-review"


@pytest.mark.parametrize("overrides", [dict(source_bytes=b"changed"),
    dict(cache_bytes=b"changed"), dict(scope="dpo"),
    dict(trusted_registry_sha256="0" * 64), dict(source_bytes=bytearray(SOURCE))])
def test_mismatch_denied(overrides):
    with pytest.raises(TrainingRightsError):
        check(registry(grant()), **overrides)


@pytest.mark.parametrize("changes", [dict(evaluation_only=True), dict(evaluation_only=0),
    dict(origin="generated-output"), dict(license="community-license"),
    dict(evidence_id=""), dict(training_approved=True), dict(scope=[]), dict(license=[])])
def test_invalid_grants_denied(changes):
    with pytest.raises(TrainingRightsError):
        check(registry(grant(**changes)))


def test_absent_duplicate_and_forged_registry():
    original = registry()
    for raw in (original, registry(grant(), grant()),
                b'{"version":"training-rights-v1","version":"training-rights-v1","grants":[]}'):
        with pytest.raises(TrainingRightsError):
            check(raw)
    with pytest.raises(TrainingRightsError):
        check(registry(grant()), trusted_registry_sha256=sha(original))
