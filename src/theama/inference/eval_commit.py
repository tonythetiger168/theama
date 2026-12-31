import json
import os
import shutil
import tempfile
from pathlib import Path


def atomic_jsonl(path, records):
    """Publish a complete manifest, never a partial appended line."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.manifest-', suffix='.tmp', delete=False) as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
        tmp = Path(fh.name)
    os.replace(tmp, path)


def case_stage(out_dir, case_id):
    if not isinstance(case_id, str) or not case_id or Path(case_id).name != case_id or case_id in ('.', '..') or '\\' in case_id or ':' in case_id:
        raise ValueError('Invalid eval case ID')
    return out_dir / '.eval-stage' / case_id


def write_stage_receipt(stage, record):
    # A valid receipt is published only after the staged media passes validation.
    path = stage / 'receipt.jsonl'
    if path.exists():
        raise FileExistsError(path)
    with (stage / 'media.mp4').open('rb') as fh:
        os.fsync(fh.fileno())
    atomic_jsonl(path, [record])


def recover_stage(stage, target, expected_id, validate, commit):
    """Resume only receipt-bound bytes; preserve ambiguous or partial files."""
    receipt_path = stage / 'receipt.jsonl'
    media = stage / 'media.mp4'
    try:
        rows = [json.loads(line) for line in receipt_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        record = rows[0] if len(rows) == 1 else None
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get('id') != expected_id or not validate(media, record):
        return False
    if not target.exists():
        # Copy into a private temporary inode, so staging and final cannot
        # accidentally mutate one another. Link publishes without overwrite.
        with tempfile.TemporaryDirectory(prefix='.publish-', dir=target.parent) as tmp:
            copy = Path(tmp) / 'media.mp4'
            shutil.copyfile(media, copy)
            with copy.open('rb') as fh:
                os.fsync(fh.fileno())
            if not validate(copy, record):
                return False
            try:
                os.link(copy, target)
            except FileExistsError:
                pass
    if not validate(target, record):
        return False
    commit(record)
    return True
