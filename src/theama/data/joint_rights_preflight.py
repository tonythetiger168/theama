# SPDX-License-Identifier: Apache-2.0
"""Whole-inventory CPU preflight; receipts are not trainer authorization."""
from contextlib import contextmanager

from theama.data.joint_rights_host import open_host_joint_rights
from theama.data.training_rights import TrainingRightsError


def _snapshot_inventory(records, samples):
    if type(records) not in (list, tuple) or not records:
        raise TrainingRightsError("nonempty joined records required")
    if type(samples) is not dict or any(type(k) is not int or k < 0 for k in samples):
        raise TrainingRightsError("invalid host inventory indices")
    if any(type(r) is not dict or type(r.get("index")) is not int
           or r["index"] < 0 for r in records):
        raise TrainingRightsError("invalid joined record index")
    snapshot = [r.copy() for r in records]
    indices = [r["index"] for r in snapshot]
    if len(set(indices)) != len(indices) or set(indices) != set(samples):
        raise TrainingRightsError("joined records must cover host inventory exactly once")
    inventory = {i: paths.copy() if type(paths) is dict else paths
                 for i, paths in samples.items()}
    return sorted(snapshot, key=lambda r: r["index"]), inventory


def preflight_host_joint_records(records, *, samples, **host):
    """Check every joined record against the independently supplied inventory.

    No partial success is returned. Cache bytes are verified before decoding;
    no tensors, file handles, or reusable training permission leave this scope.
    The real trainer must independently enforce rights at consumption time.
    """
    snapshot, inventory = _snapshot_inventory(records, samples)
    receipts = []
    with open_host_joint_rights(samples=inventory, **host) as context:
        for record in snapshot:
            tensors, evidence, digest = context.load(record)
            video, audio, text = (tensors[k] for k in
                                  ("video_latent", "audio_latent", "text_latent"))
            if (video.ndim != 5 or video.shape[0] != 1
                    or audio.ndim != 3 or audio.shape[0] != 1 or text.ndim != 2
                    or ("audio_text_latent" in tensors and tensors["audio_text_latent"].ndim != 2)):
                raise TrainingRightsError("invalid joint latent shape")
            receipts.append((record["index"], evidence, digest))
    return tuple(receipts)


@contextmanager
def open_host_joint_dataloader(records, *, samples, batch_size=1,
                               shuffle=False, num_workers=0, **host):
    """Bridge independently pinned host rights into the actual CPU loader.

    All inventory entries must validate before yielding the loader; the bound
    dataset verifies source/cache bytes again on every read. Never prefetch in
    another process or silently drop the final batch. This is a host-only
    integration boundary, not permission to unlock a real trainer/checkpoint.
    Already returned tensors are not revoked when the context closes.
    """
    if type(num_workers) is not int or num_workers != 0:
        raise TrainingRightsError("host rights loader requires num_workers=0")
    if type(batch_size) is not int or batch_size < 1 or type(shuffle) is not bool:
        raise TrainingRightsError("invalid host loader batch configuration")
    from theama.data.joint_latent_loader import (
        JointLatentDataset, JointLatentJoin, build_joint_latent_dataloader,
    )
    if type(records) is JointLatentJoin:
        records = records.records
    snapshot, inventory = _snapshot_inventory(records, samples)
    with open_host_joint_rights(samples=inventory, **host) as context:
        dataset = JointLatentDataset(snapshot, rights_context=context, validate=True)
        yield build_joint_latent_dataloader(dataset, batch_size=batch_size,
                                            shuffle=shuffle, num_workers=0,
                                            drop_last=False, cond_pooler=None)
