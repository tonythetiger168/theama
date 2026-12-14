import hashlib
import io
import json
from dataclasses import replace

import pytest
import torch
from theama.data.dpo_training_rights import DpoRightsContext, dpo_pair_manifest
from theama.data.training_rights import TrainingRightsError


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(value, shape=(1, 2, 3, 4, 5)):
    f = io.BytesIO()
    torch.save(torch.full(shape, float(value)), f)
    return f.getvalue()


def sample(latents=None, roles=("win", "lose"), scope="dpo"):
    record = dict(index=0, prompt_id="synthetic-id", prompt="synthetic prompt", model="ti2v-5b",
                  win_latent="unused", lose_latent="unused")
    originals = dict(win=b"synthetic original win", lose=b"synthetic original lose")
    if latents is None:
        latents = dict(win=tensor_bytes(1), lose=tensor_bytes(2))
    manifest = dpo_pair_manifest(record, "ti2v-5b", "test-encoder@revision", originals, latents)
    grants = [dict(source_sha256=sha(originals[r]), cache_sha256=sha(manifest),
                   license="owned-explicit-training-grant", origin="reviewed-original",
                   scope=scope, evidence_id="test-" + r, evaluation_only=False) for r in roles]
    raw = json.dumps(dict(version="training-rights-v1", grants=grants)).encode()
    ctx = DpoRightsContext(raw, sha(raw), "ti2v-5b", "test-encoder@revision",
                           lambda i, r: originals[r], lambda i, r: latents[r])
    return record, originals, latents, ctx


def test_ordered_pair_uses_verified_bytes_once():
    record, _, latents, ctx = sample()
    calls = []
    def read(i, role):
        assert role not in calls
        calls.append(role)
        return latents[role]
    tensors, evidence, digest = replace(ctx, read_cache=read).load(record)
    assert calls == ["win", "lose"] and len(digest) == 64
    assert evidence == dict(win="test-win", lose="test-lose")
    assert tensors["win"].mean() == 1 and tensors["lose"].mean() == 2


@pytest.mark.parametrize("changes", [dict(prompt="changed"), dict(prompt_id="changed"),
                                     dict(index=1), dict(model="other"), dict(error="x"), dict(skipped=True)])
def test_conditioning_change_denied(changes):
    record, _, _, ctx = sample()
    with pytest.raises(TrainingRightsError):
        ctx.load(record | changes)


@pytest.mark.parametrize("roles,scope", [(('win',), 'dpo'), (('lose',), 'dpo'), (('win','lose'), 'joint_av')])
def test_both_grants_required_before_any_decode(roles, scope, monkeypatch):
    record, _, _, ctx = sample(roles=roles, scope=scope)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded before both grants"))
    with pytest.raises(TrainingRightsError):
        ctx.load(record)


@pytest.mark.parametrize("kind", ["swap_both", "swap_latents", "changed_source", "changed_encoder", "changed_pin"])
def test_substitution_denied(kind, monkeypatch):
    record, originals, latents, ctx = sample()
    if kind in ("swap_both", "swap_latents"):
        latents["win"], latents["lose"] = latents["lose"], latents["win"]
    if kind == "swap_both":
        originals["win"], originals["lose"] = originals["lose"], originals["win"]
    if kind == "changed_source":
        originals["win"] = b"changed"
    if kind == "changed_encoder":
        ctx = replace(ctx, encoder="another")
    if kind == "changed_pin":
        ctx = replace(ctx, trusted_registry_sha256="0" * 64)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decoded unverified pair"))
    with pytest.raises(TrainingRightsError):
        ctx.load(record)


@pytest.mark.parametrize("latents", [dict(win=tensor_bytes(1), lose=tensor_bytes(float('nan'))),
                                     dict(win=tensor_bytes(1), lose=tensor_bytes(2, (1, 2, 3, 4, 6))),
                                     dict(win=tensor_bytes(1), lose=b"invalid tensor")])
def test_granted_but_invalid_tensor_rejected(latents):
    record, _, _, ctx = sample(latents=latents)
    with pytest.raises(TrainingRightsError):
        ctx.load(record)
