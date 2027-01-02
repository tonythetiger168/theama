# SPDX-License-Identifier: Apache-2.0
"""Offline preflight for host-pinned, independently reviewed training grants.

The trusted host must supply the registry digest out of band. A dataset or
model must never choose that digest. This module does not unlock trainers.
"""
import hashlib
import hmac
import json
import re


class TrainingRightsError(ValueError):
    pass


_FIELDS = {"source_sha256", "cache_sha256", "license", "origin", "scope",
           "evidence_id", "evaluation_only"}
_LICENSES = {"Apache-2.0", "MIT", "owned-explicit-training-grant"}
_SCOPES = {"joint_av", "dpo"}


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _digest(data):
    if type(data) is not bytes or not data:
        raise TrainingRightsError("nonempty immutable bytes required")
    return hashlib.sha256(data).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TrainingRightsError("duplicate registry field")
        result[key] = value
    return result


def verify_training_grant(*, registry_bytes, trusted_registry_sha256,
                          source_bytes, cache_bytes, scope):
    """Return evidence ID only for an exact original/cache pair and purpose.

    The pin is an independent host policy input, not manifest metadata.
    Caller must consume the same verified bytes, not reopen mutable paths.
    No origin inference is attempted; only independently reviewed original
    material is supported. Absence from the pinned registry denies access.
    """
    if not _sha(trusted_registry_sha256) or not hmac.compare_digest(
        _digest(registry_bytes), trusted_registry_sha256
    ):
        raise TrainingRightsError("untrusted registry")
    if type(scope) is not str or scope not in _SCOPES:
        raise TrainingRightsError("invalid training scope")
    try:
        registry = json.loads(registry_bytes.decode("utf-8"), object_pairs_hook=_unique)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise TrainingRightsError("invalid registry") from exc
    if (type(registry) is not dict or set(registry) != {"version", "grants"}
            or registry["version"] != "training-rights-v1"
            or type(registry["grants"]) is not list):
        raise TrainingRightsError("invalid registry schema")
    wanted = (_digest(source_bytes), _digest(cache_bytes), scope)
    grants = {}
    for row in registry["grants"]:
        if (type(row) is not dict or set(row) != _FIELDS
                or not _sha(row["source_sha256"]) or not _sha(row["cache_sha256"])
                or type(row["license"]) is not str or row["license"] not in _LICENSES
                or row["origin"] != "reviewed-original"
                or type(row["scope"]) is not str or row["scope"] not in _SCOPES
                or type(row["evidence_id"]) is not str or not row["evidence_id"].strip()
                or row["evaluation_only"] is not False):
            raise TrainingRightsError("invalid or prohibited grant")
        key = (row["source_sha256"], row["cache_sha256"], row["scope"])
        if key in grants:
            raise TrainingRightsError("ambiguous grant")
        grants[key] = row["evidence_id"]
    if wanted not in grants:
        raise TrainingRightsError("no matching training grant")
    return grants[wanted]
