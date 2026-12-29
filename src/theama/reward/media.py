# SPDX-License-Identifier: Apache-2.0
"""Content identity for clips: a path can be re-used, a digest cannot (CPU)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path

_HEX64 = re.compile(r"[0-9a-f]{64}")


def is_sha256(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(path: str | Path, folder: Path) -> str:
    """Copy a clip to ``folder/<sha256>.mp4`` and return the digest.

    The copy is what gets hashed, so the name always matches the bytes even if
    the original is replaced meanwhile.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
    os.close(fd)
    try:
        shutil.copyfile(path, tmp)
        digest = file_sha256(tmp)
        os.chmod(tmp, 0o444)
        os.replace(tmp, folder / f"{digest}.mp4")
    finally:
        Path(tmp).unlink(missing_ok=True)
    return digest


def changed_media(rows: list[dict], fields: tuple[tuple[str, str], ...]) -> list[str]:
    """Paths whose bytes differ from the digest recorded in the same row.

    ``fields`` is ``((path_key, digest_key), ...)``. Rows without the digest key
    are skipped; a missing file or malformed digest counts as changed.
    """
    seen: dict[str, str | None] = {}
    bad = set()
    for row in rows:
        for path_key, digest_key in fields:
            if digest_key not in row:
                continue
            path = row[path_key]
            if path not in seen:
                try:
                    seen[path] = file_sha256(path)
                except OSError:
                    seen[path] = None
            if not is_sha256(row[digest_key]) or seen[path] != row[digest_key]:
                bad.add(path)
    return sorted(bad)
