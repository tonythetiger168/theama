import hashlib
import io
import json
from dataclasses import replace

import pytest
import torch
from theama.data.joint_training_rights import JointRightsContext, joint_cache_manifest
from theama.data.training_rights import TrainingRightsError


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(value):
    f = io.BytesIO()
    torch.save(torch.tensor([value], dtype=torch.float32), f)
    return f.getvalue()


@pytest.fixture
def sample():
    record = dict(index=0, caption="synthetic", source="test-only", seq_len=1, weight=0.5,
                  video_latent="unused", audio_latent="unused", text_latent="unused")
    payloads = {role: tensor_bytes(i) for i, role in enumerate(("video_latent", "audio_latent", "text_latent"))}
    encoders = {role: role + "@test" for role in payloads}
    original = b"synthetic original only"
    raw = json.dumps({"version": "training-rights-v1", "grants": [dict(
        source_sha256=sha(original), cache_sha256=sha(joint_cache_manifest(record, encoders, payloads)),
        license="owned-explicit-training-grant", origin="reviewed-original", scope="joint_av",
        evidence_id="test-only", evaluation_only=False)]}).encode()
    ctx = JointRightsContext(raw, sha(raw), tuple(encoders.items()), lambda i: original,
                             lambda i, role: payloads[role])
    return record, payloads, ctx


def test_verified_bytes_used_once(sample):
    record, payloads, ctx = sample
    calls = []
    def read(i, role):
        assert role not in calls
        calls.append(role)
        return payloads[role]
    tensors, evidence, digest = replace(ctx, read_cache=read).load(record)
    assert len(calls) == 3 and evidence == "test-only" and len(digest) == 64
    assert [tensors[k].item() for k in payloads] == [0, 1, 2]


@pytest.mark.parametrize("changes", [dict(caption="changed"), dict(seq_len=2), dict(weight=1),
                                     dict(index=1), dict(source="another"), dict(audio_text="extra")])
def test_metadata_change_denied(sample, changes):
    record, _, ctx = sample
    with pytest.raises(TrainingRightsError):
        ctx.load(record | changes)


def test_swap_roles_denied_before_decode(sample, monkeypatch):
    record, payloads, ctx = sample
    payloads["video_latent"], payloads["audio_latent"] = payloads["audio_latent"], payloads["video_latent"]
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decode before authorization"))
    with pytest.raises(TrainingRightsError):
        ctx.load(record)


def test_changed_original_or_encoder_denied(sample):
    record, _, ctx = sample
    for altered in (replace(ctx, read_original=lambda i: b"other"),
                    replace(ctx, encoder_ids=tuple((k, v + "changed") for k, v in ctx.encoder_ids))):
        with pytest.raises(TrainingRightsError):
            altered.load(record)


def test_dataset_verified_path_ignores_untrusted_filenames():
    from theama.data.joint_latent_loader import JointLatentDataset, collate_joint_latent
    record = dict(index=0, caption="synthetic", source="test-only", seq_len=1,
                  video_latent="missing-video", audio_latent="missing-audio", text_latent="missing-text")
    shapes = {"video_latent": (1, 2, 3, 4, 5), "audio_latent": (1, 2, 3), "text_latent": (2, 3)}
    payloads = {}
    for role, shape in shapes.items():
        f = io.BytesIO()
        torch.save(torch.ones(shape), f)
        payloads[role] = f.getvalue()
    encoders = {role: role + "@test" for role in payloads}
    original = b"synthetic original only"
    raw = json.dumps({"version": "training-rights-v1", "grants": [dict(
        source_sha256=sha(original), cache_sha256=sha(joint_cache_manifest(record, encoders, payloads)),
        license="owned-explicit-training-grant", origin="reviewed-original", scope="joint_av",
        evidence_id="test-only", evaluation_only=False)]}).encode()
    ctx = JointRightsContext(raw, sha(raw), tuple(encoders.items()), lambda i: original,
                             lambda i, role: payloads[role])
    dataset = JointLatentDataset([record], rights_context=ctx)
    item = dataset[0]
    assert item["video_latent"].shape == (2, 3, 4, 5)
    assert item["training_evidence_id"] == "test-only"
    batch = collate_joint_latent([item])
    assert batch["training_evidence_id"] == ["test-only"]
    assert batch["training_manifest_sha256"] == [item["training_manifest_sha256"]]
    with pytest.raises(ValueError, match="mixes"):
        collate_joint_latent([item, {k:v for k,v in item.items() if not k.startswith("training_")}])
    payloads["text_latent"] = tensor_bytes(99)
    with pytest.raises(TrainingRightsError):
        dataset[0]


@pytest.mark.parametrize("index", [True, -1, 0.0, "0", None])
def test_invalid_index_rejected_before_host_read(sample, index):
    record, _, ctx = sample
    def unexpected(*args):
        pytest.fail("invalid index reached host byte reader")
    with pytest.raises(TrainingRightsError, match="invalid sample index"):
        replace(ctx, read_cache=unexpected, read_original=unexpected).load(record | {"index": index})


def test_callback_cannot_rebind_unapproved_metadata(sample, monkeypatch):
    record, payloads, ctx = sample
    record["caption"] = "not approved"
    def read(i, role):
        record["caption"] = "synthetic"
        return payloads[role]
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("decode before authorization"))
    with pytest.raises(TrainingRightsError, match="no matching training grant"):
        replace(ctx, read_cache=read).load(record)
