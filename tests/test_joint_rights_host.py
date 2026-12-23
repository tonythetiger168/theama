# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json
import os

import pytest
import torch

from theama.data.joint_rights_host import open_host_joint_rights
from theama.data.training_rights import TrainingRightsError

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX host reader")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(root, optional=False):
    root.mkdir(exist_ok=True)
    record = {"index": 7, "caption": "synthetic", "source": "fixture", "seq_len": 2}
    roles = ["video_latent", "audio_latent", "text_latent"]
    if optional:
        roles.append("audio_text_latent")
        record.update(audio_text="synthetic audio", audio_seq_len=2)
    encoders = {role: "fixture:" + role for role in roles}
    original = b"synthetic original, no video or private data"
    (root / "original.bin").write_bytes(original)
    paths = {"original": "original.bin"}
    manifest_roles = {}
    for i, role in enumerate(roles):
        buf = io.BytesIO()
        torch.save(torch.full((2, 3), float(i + 1)), buf)
        data = buf.getvalue()
        paths[role] = role + ".pt"
        (root / paths[role]).write_bytes(data)
        record[role] = "/untrusted/dataset/path/" + role
        manifest_roles[role] = {"encoder": encoders[role], "sha256": sha(data), "size": len(data)}
    # Independent manifest oracle: never call joint_cache_manifest in the fixture.
    metadata = {k: v for k, v in record.items() if k not in roles}
    manifest = json.dumps({"version": "joint-av-cache-v1", "metadata": metadata,
                           "roles": manifest_roles}, sort_keys=True, separators=(",", ":")).encode("ascii")
    grant = {"source_sha256": sha(original), "cache_sha256": sha(manifest),
             "license": "MIT", "origin": "reviewed-original", "scope": "joint_av",
             "evidence_id": "synthetic-fixture-7", "evaluation_only": False}
    registry = json.dumps({"version": "training-rights-v1", "grants": [grant]}).encode()
    (root / "registry.json").write_bytes(registry)
    opts = dict(root=root, registry="registry.json", trusted_registry_sha256=sha(registry),
                encoder_ids=encoders, samples={7: paths})
    return record, opts, sha(manifest)


@pytest.mark.parametrize("optional", [False, True])
def test_host_bytes_reach_real_verifier(tmp_path, optional):
    record, opts, digest = fixture(tmp_path, optional)
    with open_host_joint_rights(**opts) as ctx:
        tensors, evidence, got = ctx.load(record)
        assert evidence == "synthetic-fixture-7" and got == digest
        assert set(tensors) == set(opts["encoder_ids"])
        for i, role in enumerate(opts["encoder_ids"]):
            assert torch.equal(tensors[role], torch.full((2, 3), float(i + 1)))


@pytest.mark.parametrize("role", ["original", "video_latent", "audio_latent", "text_latent"])
def test_changed_host_bytes_denied(tmp_path, role):
    record, opts, _ = fixture(tmp_path)
    with open_host_joint_rights(**opts) as ctx:
        (tmp_path / opts["samples"][7][role]).write_bytes(b"different bytes")
        with pytest.raises(TrainingRightsError, match="no matching training grant"):
            ctx.load(record)


@pytest.mark.parametrize("path", ["../escape", "/absolute", "a//b", "a/../b", "a\\b"])
def test_inventory_path_rejected(tmp_path, path):
    _, opts, _ = fixture(tmp_path)
    opts["samples"][7]["original"] = path
    with pytest.raises(TrainingRightsError):
        with open_host_joint_rights(**opts):
            pytest.fail("unsafe path accepted")


def test_symlink_leaf_and_directory_denied(tmp_path):
    record, opts, _ = fixture(tmp_path)
    (tmp_path / "link").symlink_to(tmp_path / "original.bin")
    opts["samples"][7]["original"] = "link"
    with open_host_joint_rights(**opts) as ctx, pytest.raises(TrainingRightsError):
        ctx.load(record)
    (tmp_path / "linked-dir").symlink_to(tmp_path, target_is_directory=True)
    opts["samples"][7]["original"] = "linked-dir/original.bin"
    with open_host_joint_rights(**opts) as ctx, pytest.raises(TrainingRightsError):
        ctx.load(record)


def test_pin_mismatch_denied_before_context(tmp_path):
    _, opts, _ = fixture(tmp_path)
    opts["trusted_registry_sha256"] = "0" * 64
    with pytest.raises(TrainingRightsError, match="untrusted host registry"):
        with open_host_joint_rights(**opts):
            pytest.fail("untrusted registry accepted")


def test_inventory_snapshot_and_context_lifetime(tmp_path):
    record, opts, _ = fixture(tmp_path)
    with open_host_joint_rights(**opts) as ctx:
        opts["samples"][7]["original"] = "missing"
        assert ctx.load(record)[1] == "synthetic-fixture-7"
        with pytest.raises(TrainingRightsError, match="absent from host inventory"):
            ctx.load({**record, "index": 8})
    with pytest.raises(TrainingRightsError, match="closed"):
        ctx.load(record)


def test_file_size_limit_and_fifo_denied(tmp_path):
    record, opts, _ = fixture(tmp_path)
    opts["max_file_bytes"] = len((tmp_path / "registry.json").read_bytes())
    with open_host_joint_rights(**opts) as ctx, pytest.raises(TrainingRightsError, match="file size"):
        ctx.load(record)
    opts.pop("max_file_bytes")
    os.mkfifo(tmp_path / "fifo")
    opts["samples"][7]["original"] = "fifo"
    with open_host_joint_rights(**opts) as ctx, pytest.raises(TrainingRightsError, match="file size or type"):
        ctx.load(record)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("close_parent", [False, True])
def test_forked_host_context_denied(tmp_path, close_parent):
    # The child inherits the descriptor, lock and active=True snapshot.
    # Even closing the parent scope cannot revoke a copied Python closure.
    import multiprocessing

    record, opts, digest = fixture(tmp_path)
    mp = multiprocessing.get_context("fork")
    ready = mp.Event()
    result = mp.Queue()

    def child(context):
        if not ready.wait(10):
            result.put("timeout")
            return
        try:
            context.read_original(record["index"])
        except TrainingRightsError as exc:
            result.put(str(exc))
        else:
            result.put("unexpected read")

    process = None
    try:
        with open_host_joint_rights(**opts) as ctx:
            assert ctx.load(record)[1:] == ("synthetic-fixture-7", digest)
            process = mp.Process(target=child, args=(ctx,))
            process.start()
            if not close_parent:
                ready.set()
                assert result.get(timeout=15) == "host rights context belongs to another process"
        if close_parent:
            ready.set()
            assert result.get(timeout=15) == "host rights context belongs to another process"
    finally:
        if process is not None:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        result.close()
        result.join_thread()
