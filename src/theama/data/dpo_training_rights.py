# SPDX-License-Identifier: Apache-2.0
"""CPU preflight for an ordered, independently authorized DPO pair.

Both original assets must have grants for the same canonical pair manifest.
The trusted host supplies the registry pin, model/encoder and byte readers.
This does not enable the real GPU trainer.
"""
import hashlib
import io
import json
from dataclasses import dataclass

from theama.data.training_rights import TrainingRightsError, verify_training_grant

_ROLES = ("win", "lose")


def _asset(data):
    if type(data) is not bytes or not data:
        raise TrainingRightsError("nonempty immutable pair bytes required")
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def dpo_pair_manifest(record, model, encoder, originals, latents):
    if type(record) is not dict or type(record.get("index")) is not int or record["index"] < 0:
        raise TrainingRightsError("invalid pair index")
    if "error" in record or record.get("skipped"):
        raise TrainingRightsError("unusable encoded pair")
    if any(type(v) is not str or not v.strip() for v in
           (model, encoder, record.get("model"), record.get("prompt_id"), record.get("prompt"))):
        raise TrainingRightsError("missing pair conditioning or encoder")
    if record["model"] != model or set(originals) != set(_ROLES) or set(latents) != set(_ROLES):
        raise TrainingRightsError("pair model or role mismatch")
    roles = {r: {"original": _asset(originals[r]), "latent": _asset(latents[r])} for r in _ROLES}
    if roles["win"]["original"] == roles["lose"]["original"] or roles["win"]["latent"] == roles["lose"]["latent"]:
        raise TrainingRightsError("identical preference assets")
    return json.dumps({"version": "dpo-pair-v1", "index": record["index"],
                       "prompt_id": record["prompt_id"], "prompt": record["prompt"],
                       "model": model, "encoder": encoder, "roles": roles},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


@dataclass(frozen=True)
class VerifiedDpoPair:
    """Conditioning and CPU tensors from one verified canonical manifest."""

    index: int
    prompt_id: str
    prompt: str
    model: str
    encoder: str
    win: object
    lose: object
    manifest_sha256: str
    registry_sha256: str
    win_evidence_id: str
    lose_evidence_id: str


@dataclass(frozen=True)
class DpoRightsContext:
    registry_bytes: bytes
    trusted_registry_sha256: str
    model: str
    encoder: str
    read_original: object
    read_cache: object

    def load(self, record):
        """Compatibility API for callers that only need tensors and evidence."""
        pair = self.load_verified(record)
        return ({"win": pair.win, "lose": pair.lose},
                {"win": pair.win_evidence_id, "lose": pair.lose_evidence_id},
                pair.manifest_sha256)

    def load_verified(self, record):
        """Bind conditioning before invoking readers and decode only granted bytes."""
        import torch

        if type(record) is not dict:
            raise TrainingRightsError("invalid pair record")
        record = record.copy()
        if type(record.get("index")) is not int or record["index"] < 0:
            raise TrainingRightsError("invalid pair index")
        index = record["index"]
        originals = {r: self.read_original(index, r) for r in _ROLES}
        latents = {r: self.read_cache(index, r) for r in _ROLES}
        manifest = dpo_pair_manifest(record, self.model, self.encoder, originals, latents)
        evidence = {r: verify_training_grant(registry_bytes=self.registry_bytes,
                                            trusted_registry_sha256=self.trusted_registry_sha256,
                                            source_bytes=originals[r], cache_bytes=manifest,
                                            scope="dpo") for r in _ROLES}
        tensors = {}
        for role, payload in latents.items():
            try:
                t = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                if (not torch.is_tensor(t) or not t.is_floating_point() or t.ndim != 5
                        or t.shape[0] != 1 or t.numel() == 0 or not bool(torch.isfinite(t).all())):
                    raise ValueError("invalid DPO latent")
            except Exception as exc:
                raise TrainingRightsError(f"unreadable verified {role} latent") from exc
            tensors[role] = t
        if tensors["win"].shape != tensors["lose"].shape or tensors["win"].dtype != tensors["lose"].dtype:
            raise TrainingRightsError("incompatible preference tensors")
        return VerifiedDpoPair(
            index=index, prompt_id=record["prompt_id"], prompt=record["prompt"],
            model=self.model, encoder=self.encoder, win=tensors["win"],
            lose=tensors["lose"], manifest_sha256=hashlib.sha256(manifest).hexdigest(),
            registry_sha256=self.trusted_registry_sha256,
            win_evidence_id=evidence["win"], lose_evidence_id=evidence["lose"],
        )
