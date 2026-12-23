# SPDX-License-Identifier: Apache-2.0
"""Host-owned file readers for joint A/V rights preflight (POSIX, CPU only).

The operator must obtain the registry pin, encoder IDs and sample inventory
independently of the dataset. Do not derive them from dataset manifests.
This context supplies actual bytes to JointRightsContext; it does not enable
real training or authorize a checkpoint. Keep it open while consuming records.
"""
import hashlib
import hmac
import os
import re
import stat
from contextlib import contextmanager
from threading import RLock

from theama.data.joint_training_rights import JointRightsContext
from theama.data.training_rights import TrainingRightsError

_REQUIRED = {"video_latent", "audio_latent", "text_latent"}
_OPTIONAL = "audio_text_latent"


def _parts(path):
    if type(path) is not str or "\\" in path or "\x00" in path:
        raise TrainingRightsError("invalid host path")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise TrainingRightsError("host paths must be relative and confined")
    return tuple(parts)


@contextmanager
def open_host_joint_rights(*, root, registry, trusted_registry_sha256,
                           encoder_ids, samples, max_file_bytes=1024**3):
    """Open a fixed host inventory: index -> {original, role: relative path}.

    The root is operator-selected. All descendants are opened relative to the
    root descriptor, without following symlinks. No dataset path is consulted.
    A context is valid only inside this synchronous host scope; do not pass it
    to subprocess workers. The existing verifier checks each captured byte
    sequence against the pinned registry before decoding the cache.
    """
    if (type(trusted_registry_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", trusted_registry_sha256) is None):
        raise TrainingRightsError("independent host registry pin required")
    if type(max_file_bytes) is not int or max_file_bytes < 1:
        raise TrainingRightsError("invalid host file limit")
    if not (os.name == "posix" and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd):
        raise TrainingRightsError("confined host readers unavailable")
    encoders = dict(encoder_ids)
    roles = set(encoders)
    if roles not in (_REQUIRED, _REQUIRED | {_OPTIONAL}) or any(
            type(v) is not str or not v.strip() for v in encoders.values()):
        raise TrainingRightsError("invalid host encoder identities")
    if type(samples) is not dict or not samples:
        raise TrainingRightsError("nonempty host inventory required")
    inventory = {}
    for index, paths in samples.items():
        if (type(index) is not int or index < 0 or type(paths) is not dict
                or set(paths) != roles | {"original"}):
            raise TrainingRightsError("invalid host sample inventory")
        inventory[index] = {role: _parts(path) for role, path in paths.items()}
    registry_parts = _parts(registry)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        root_fd = os.open(root, dir_flags)
    except OSError as exc:
        raise TrainingRightsError("unavailable host root") from exc
    owner_pid = os.getpid()
    lock = RLock()
    active = True

    def read(parts):
        # Fork copies the descriptor and the active flag; reject before
        # touching a potentially inherited lock or opening any host file.
        if os.getpid() != owner_pid:
            raise TrainingRightsError("host rights context belongs to another process")
        with lock:
            if not active:
                raise TrainingRightsError("host rights context is closed")
            fd = os.dup(root_fd)
            try:
                for part in parts[:-1]:
                    child = os.open(part, dir_flags, dir_fd=fd)
                    os.close(fd)
                    fd = child
                leaf = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                               dir_fd=fd)
                with os.fdopen(leaf, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_file_bytes:
                        raise TrainingRightsError("invalid host file size or type")
                    data = stream.read(max_file_bytes + 1)
                    if len(data) != info.st_size or len(data) > max_file_bytes:
                        raise TrainingRightsError("host file changed during read")
                    return data
            except OSError as exc:
                raise TrainingRightsError("unavailable confined host file") from exc
            finally:
                os.close(fd)

    def sample(index, role):
        if type(index) is not int or index not in inventory or role not in inventory[index]:
            raise TrainingRightsError("sample or role absent from host inventory")
        return read(inventory[index][role])

    try:
        registry_bytes = read(registry_parts)
        if not hmac.compare_digest(hashlib.sha256(registry_bytes).hexdigest(),
                                   trusted_registry_sha256):
            raise TrainingRightsError("untrusted host registry")
        yield JointRightsContext(registry_bytes, trusted_registry_sha256,
                                 tuple(sorted(encoders.items())),
                                 lambda index: sample(index, "original"), sample)
    finally:
        with lock:
            active = False
            os.close(root_fd)
