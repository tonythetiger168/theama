# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json

import pytest
import torch

from theama.data.joint_rights_preflight import preflight_host_joint_records
from theama.data.training_rights import TrainingRightsError


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(root, *, extra=False, malformed=False):
    shapes = {"video_latent": (1, 2, 3, 4, 5), "audio_latent": (1, 2, 3),
              "text_latent": (2, 3)}
    if extra:
        shapes["audio_text_latent"] = (2, 3)
    encoders = {role: "synthetic-" + role for role in shapes}
    records, samples, grants, expected = [], {}, [], []
    for index in (2, 7):
        source = f"synthetic-original-{index}".encode()
        original = f"{index}.bin"
        (root / original).write_bytes(source)
        samples[index] = {"original": original}
        record = {"index": index, "caption": "synthetic", "source": "fixture", "seq_len": 2}
        if extra:
            record.update(audio_text="sound", audio_seq_len=2)
        metadata = record.copy()
        roles = {}
        for role, shape in shapes.items():
            buf = io.BytesIO()
            torch.save(torch.ones((2, 3) if malformed and index == 7 and role == "video_latent" else shape), buf)
            payload = buf.getvalue()
            path = f"{index}-{role}.pt"
            (root / path).write_bytes(payload)
            samples[index][role] = path
            record[role] = "/untrusted/unused"
            roles[role] = {"encoder": encoders[role], "sha256": sha(payload), "size": len(payload)}
        # Independent fixture: do not use the production manifest function.
        manifest = json.dumps({"version": "joint-av-cache-v1", "metadata": metadata,
                               "roles": roles}, sort_keys=True, separators=(",", ":")).encode("ascii")
        evidence = f"synthetic-grant-{index}"
        grants.append(dict(source_sha256=sha(source), cache_sha256=sha(manifest),
                           license="MIT", origin="reviewed-original", scope="joint_av",
                           evidence_id=evidence, evaluation_only=False))
        expected.append((index, evidence, sha(manifest)))
        records.append(record)
    registry = json.dumps(dict(version="training-rights-v1", grants=grants)).encode()
    (root / "registry.json").write_bytes(registry)
    host = dict(root=root, registry="registry.json", trusted_registry_sha256=sha(registry),
                encoder_ids=encoders, samples=samples, max_file_bytes=1024 * 1024)
    return records, host, tuple(expected)


@pytest.mark.parametrize("extra", [False, True])
def test_complete_inventory_receipts(tmp_path, extra):
    records, host, expected = fixture(tmp_path, extra=extra)
    assert preflight_host_joint_records(records[::-1], **host) == expected


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unknown", "bool", "empty"])
def test_inventory_mismatch_fails_before_open(tmp_path, kind):
    records, host, _ = fixture(tmp_path)
    if kind == "missing":
        records.pop()
    elif kind == "duplicate":
        records.append(records[0])
    elif kind == "unknown":
        records[1]["index"] = 9
    elif kind == "bool":
        records[0]["index"] = True
    else:
        records.clear()
    (tmp_path / "registry.json").unlink()
    with pytest.raises(TrainingRightsError, match="records|index"):
        preflight_host_joint_records(records, **host)


@pytest.mark.parametrize("role", ["original", "video_latent", "audio_latent", "text_latent"])
def test_late_tamper_fails_entire_preflight(tmp_path, role):
    records, host, _ = fixture(tmp_path)
    path = host["samples"][7][role]
    (tmp_path / path).write_bytes(b"tampered")
    with pytest.raises(TrainingRightsError, match="no matching training grant"):
        preflight_host_joint_records(records, **host)


def test_granted_but_invalid_shape_rejected(tmp_path):
    records, host, _ = fixture(tmp_path, malformed=True)
    with pytest.raises(TrainingRightsError, match="invalid joint latent shape"):
        preflight_host_joint_records(records, **host)


def test_wrong_registry_pin(tmp_path):
    records, host, _ = fixture(tmp_path)
    host["trusted_registry_sha256"] = "0" * 64
    with pytest.raises(TrainingRightsError, match="untrusted host registry"):
        preflight_host_joint_records(records, **host)


@pytest.mark.parametrize("extra", [False, True])
def test_host_loader_real_batches(tmp_path, extra):
    from theama.data.joint_latent_loader import JointLatentJoin
    from theama.data.joint_rights_preflight import open_host_joint_dataloader
    records, host, expected = fixture(tmp_path, extra=extra)
    with open_host_joint_dataloader(JointLatentJoin(records[::-1]), batch_size=3, **host) as loader:
        # Last partial batch is not silently dropped; untrusted record paths do not exist.
        assert loader.num_workers == 0 and not loader.drop_last
        batches = list(loader)
        assert len(batches) == 1
        batch = batches[0]
        assert tuple(zip(batch['index'], batch['training_evidence_id'],
                         batch['training_manifest_sha256'])) == expected
        assert batch['video_tokens'].shape == (2, 2, 3, 4, 5)
        assert batch['audio_latent'].shape == (2, 2, 3)
        assert batch['video_cond'].shape == (2, 2, 3)
        assert bool(batch['text_mask'].all())
        assert bool(torch.all(batch['video_tokens'] == 1))
        assert ('audio_cond_text' in batch) is extra
        if extra:
            assert batch['audio_cond_text'].shape == (2, 2, 3)
    with pytest.raises(TrainingRightsError, match='closed'):
        next(iter(loader))


@pytest.mark.parametrize("role", ['original', 'video_latent', 'audio_latent', 'text_latent', 'audio_text_latent'])
def test_host_loader_rechecks_after_preflight(tmp_path, role):
    from theama.data.joint_rights_preflight import open_host_joint_dataloader
    records, host, _ = fixture(tmp_path, extra=True)
    with open_host_joint_dataloader(records, **host) as loader:
        it = iter(loader)
        assert next(it)['index'] == [2]
        (tmp_path / host['samples'][7][role]).write_bytes(b'tampered after preflight')
        with pytest.raises(TrainingRightsError, match='no matching training grant'):
            next(it)


@pytest.mark.parametrize("options", [{'num_workers': 1}, {'num_workers': True},
                                     {'batch_size': 0}, {'batch_size': True}, {'shuffle': 1}])
def test_host_loader_rejects_unsafe_configuration(tmp_path, options):
    from theama.data.joint_rights_preflight import open_host_joint_dataloader
    records, host, _ = fixture(tmp_path)
    (tmp_path / 'registry.json').unlink()
    with pytest.raises(TrainingRightsError, match='num_workers|batch configuration'):
        with open_host_joint_dataloader(records, **host, **options):
            pytest.fail('invalid loader was yielded')


def test_host_loader_snapshot_and_inventory(tmp_path):
    from theama.data.joint_rights_preflight import open_host_joint_dataloader
    records, host, expected = fixture(tmp_path)
    with pytest.raises(TrainingRightsError, match='cover host inventory'):
        with open_host_joint_dataloader(records[:1], **host):
            pytest.fail('partial loader was yielded')
    with open_host_joint_dataloader(records, **host) as loader:
        records[0]['caption'] = 'mutated outside loader'
        host['samples'][2]['original'] = 'not-in-inventory'
        assert next(iter(loader))['training_evidence_id'] == [expected[0][1]]
