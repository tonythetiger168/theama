# SPDX-License-Identifier: Apache-2.0
"""Bind all joint A/V cache roles and conditioning to one reviewed grant.

This is a loader-side preflight, not permission to enable the real trainer.
Readers and encoder identities must come from the independently trusted host.
"""
import hashlib
import io
import json
from dataclasses import dataclass

from theama.data.training_rights import TrainingRightsError, verify_training_grant

_REQUIRED = ("video_latent", "audio_latent", "text_latent")
_OPTIONAL = "audio_text_latent"
_METADATA = ("index", "caption", "source", "seq_len", "weight", "audio_text", "audio_seq_len")


def joint_cache_manifest(record, encoder_ids, payloads):
    roles = set(_REQUIRED) | ({_OPTIONAL} if _OPTIONAL in record else set())
    if set(payloads) != roles or set(encoder_ids) != roles:
        raise TrainingRightsError("cache roles or encoder identities mismatch")
    if any(type(encoder_ids[k]) is not str or not encoder_ids[k].strip() for k in roles):
        raise TrainingRightsError("missing encoder identity")
    if any(type(payloads[k]) is not bytes or not payloads[k] for k in roles):
        raise TrainingRightsError("nonempty immutable cache bytes required")
    try:
        if type(record["index"]) is not int or record["index"] < 0:
            raise ValueError("invalid index")
        if type(record["caption"]) is not str or type(record["source"]) is not str:
            raise ValueError("invalid caption or source")
        if _OPTIONAL in roles and type(record.get("audio_text")) is not str:
            raise ValueError("missing audio caption")
        if _OPTIONAL not in roles and ("audio_text" in record or "audio_seq_len" in record):
            raise ValueError("unexpected audio metadata")
        for k in ("seq_len", "audio_seq_len"):
            if k in record and (type(record[k]) is not int or record[k] < 0):
                raise ValueError("invalid sequence length")
        if "weight" in record and (type(record["weight"]) not in (int, float) or not 0 < record["weight"] <= 1):
            raise ValueError("invalid sample weight")
        return json.dumps({"version": "joint-av-cache-v1",
                           "metadata": {k: record[k] for k in _METADATA if k in record},
                           "roles": {k: {"encoder": encoder_ids[k],
                                         "sha256": hashlib.sha256(payloads[k]).hexdigest(),
                                         "size": len(payloads[k])} for k in roles}},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False).encode("ascii")
    except (KeyError, TypeError, ValueError) as exc:
        raise TrainingRightsError("invalid sample metadata") from exc


@dataclass(frozen=True)
class JointRightsContext:
    registry_bytes: bytes
    trusted_registry_sha256: str
    encoder_ids: tuple[tuple[str, str], ...]
    read_original: object
    read_cache: object

    def load(self, record):
        """Verify every role before decoding any of the captured bytes."""
        import torch

        # Capture the conditioning before invoking any host byte readers.
        # A reentrant reader must not change which record the grant covers.
        if type(record) is not dict:
            raise TrainingRightsError("invalid sample record")
        record = record.copy()
        if type(record.get("index")) is not int or record["index"] < 0:
            raise TrainingRightsError("invalid sample index")
        index = record["index"]
        roles = _REQUIRED + ((_OPTIONAL,) if _OPTIONAL in record else ())
        encoders = dict(self.encoder_ids)
        if len(encoders) != len(self.encoder_ids):
            raise TrainingRightsError("duplicate encoder identity")
        payloads = {role: self.read_cache(index, role) for role in roles}
        manifest = joint_cache_manifest(record, encoders, payloads)
        evidence = verify_training_grant(registry_bytes=self.registry_bytes,
                                         trusted_registry_sha256=self.trusted_registry_sha256,
                                         source_bytes=self.read_original(index),
                                         cache_bytes=manifest, scope="joint_av")
        tensors = {}
        for role, payload in payloads.items():
            try:
                tensor = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                if (not torch.is_tensor(tensor) or not tensor.is_floating_point()
                        or tensor.layout != torch.strided or tensor.numel() == 0
                        or not bool(torch.isfinite(tensor).all())):
                    raise ValueError("invalid tensor")
                length_field = {"text_latent": "seq_len", "audio_text_latent": "audio_seq_len"}.get(role)
                if length_field in record and (tensor.ndim == 0 or record[length_field] > tensor.shape[0]):
                    raise ValueError("conditioning length exceeds verified latent")
            except Exception as exc:
                raise TrainingRightsError(f"unreadable verified {role}") from exc
            tensors[role] = tensor
        return tensors, evidence, hashlib.sha256(manifest).hexdigest()
