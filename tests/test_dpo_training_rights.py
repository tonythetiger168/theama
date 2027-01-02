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


def test_verified_conditioning_snapshot_survives_reader_mutation():
    record, originals, latents, ctx = sample()
    expected = sha(dpo_pair_manifest(record, ctx.model, ctx.encoder, originals, latents))
    seen = []
    def read_original(index, role):
        seen.append(index)
        record.update(index=99, prompt_id="mutated", prompt="unreviewed prompt")
        return originals[role]
    pair = replace(ctx, read_original=read_original).load_verified(record)
    assert seen == [0, 0]
    assert (pair.index, pair.prompt_id, pair.prompt) == (0, "synthetic-id", "synthetic prompt")
    assert pair.manifest_sha256 == expected
    assert pair.registry_sha256 == ctx.trusted_registry_sha256
    assert (pair.win_evidence_id, pair.lose_evidence_id) == ("test-win", "test-lose")
    assert record["prompt"] == "unreviewed prompt"


def test_trainer_consumes_verified_pair_without_path_reload(monkeypatch):
    from theama.train.dpo import DPOWanTrainer

    record, _, latents, ctx = sample()
    trainer = DPOWanTrainer.__new__(DPOWanTrainer)
    trainer.cfg = {"base_model": ctx.model}
    seen = []
    def read_cache(index, role):
        record["prompt"] = "unreviewed prompt"
        return latents[role]
    original_load = torch.load
    def checked_load(payload, *args, **kwargs):
        assert isinstance(payload, io.BytesIO), "trainer reopened a path"
        assert kwargs["weights_only"] is True and kwargs["map_location"] == "cpu"
        seen.append("decode")
        return original_load(payload, *args, **kwargs)
    monkeypatch.setattr(torch, "load", checked_load)
    def encode(prompts):
        assert prompts == ["synthetic prompt"]
        seen.append("encode")
        return torch.zeros(1, 2, 3)
    trainer.encode_prompt = encode
    # The actual DPO loss path runs with deterministic synthetic CPU predictors.
    trainer.ref = lambda **kw: (torch.zeros_like(kw["hidden_states"]),)
    trainer.policy = lambda **kw: (kw["hidden_states"] * 0.25,)
    actual, proof = trainer._authorized_pair_loss(
        record, replace(ctx, read_cache=read_cache), 0.5,
        torch.Generator().manual_seed(7), device="cpu"
    )
    expected = trainer._pair_loss(torch.ones(1, 2, 3, 4, 5),
                                  torch.full((1, 2, 3, 4, 5), 2.0),
                                  torch.zeros(1, 2, 3), 0.5,
                                  torch.Generator().manual_seed(7))
    torch.testing.assert_close(actual, expected)
    assert seen == ["decode", "decode", "encode"]
    assert proof.prompt == "synthetic prompt"


@pytest.mark.parametrize("kind", ["missing", "wrong_model", "missing_grant", "changed_prompt"])
def test_trainer_denies_before_model_work(kind, monkeypatch):
    from theama.train.dpo import DPOWanTrainer

    record, _, _, ctx = sample(roles=("win",) if kind == "missing_grant" else ("win", "lose"))
    trainer = DPOWanTrainer.__new__(DPOWanTrainer)
    trainer.cfg = {"base_model": "other" if kind == "wrong_model" else ctx.model}
    if kind == "missing":
        ctx = None
    if kind == "changed_prompt":
        record["prompt"] = "unreviewed prompt"
    trainer.encode_prompt = lambda *a: pytest.fail("unverified encoder call")
    trainer._pair_loss = lambda *a: pytest.fail("unverified loss call")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified decode"))
    with pytest.raises(TrainingRightsError):
        trainer._authorized_pair_loss(record, ctx, 0.5, None, device="cpu")


def test_verified_context_does_not_unlock_real_trainer(tmp_path):
    from theama.train.dpo import DPOWanTrainer

    record, _, _, ctx = sample()
    out = tmp_path / "blocked"
    trainer = DPOWanTrainer.__new__(DPOWanTrainer)
    with pytest.raises(RuntimeError, match="training is blocked"):
        trainer.train([record], str(out), rights_context=ctx)
    assert not out.exists()
