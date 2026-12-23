# SPDX-License-Identifier: Apache-2.0
"""Whole-inventory CPU preflight; receipts are not trainer authorization."""
from theama.data.joint_rights_host import open_host_joint_rights
from theama.data.training_rights import TrainingRightsError


def preflight_host_joint_records(records, *, samples, **host):
    """Check every joined record against the independently supplied inventory.

    No partial success is returned. Cache bytes are verified before decoding;
    no tensors, file handles, or reusable training permission leave this scope.
    The real trainer must independently enforce rights at consumption time.
    """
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
    receipts = []
    with open_host_joint_rights(samples=samples, **host) as context:
        for record in sorted(snapshot, key=lambda r: r["index"]):
            tensors, evidence, digest = context.load(record)
            video, audio, text = (tensors[k] for k in
                                  ("video_latent", "audio_latent", "text_latent"))
            if (video.ndim != 5 or video.shape[0] != 1
                    or audio.ndim != 3 or audio.shape[0] != 1 or text.ndim != 2
                    or ("audio_text_latent" in tensors and tensors["audio_text_latent"].ndim != 2)):
                raise TrainingRightsError("invalid joint latent shape")
            receipts.append((record["index"], evidence, digest))
    return tuple(receipts)
