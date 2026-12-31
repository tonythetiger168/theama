import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from theama.inference.eval_commit import atomic_jsonl, case_stage, recover_stage, write_stage_receipt


class EvalCommitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stage = case_stage(self.root, 'case1')
        self.stage.mkdir(parents=True)
        self.media = self.stage / 'media.mp4'
        self.target = self.root / 'case1.mp4'
        self.manifest = self.root / 'manifest.jsonl'
        self.record = {'id': 'case1', 'request_sha256': 'request', 'media_sha256': hashlib.sha256(b'media').hexdigest()}
        self.old = {'id': 'case0'}
        atomic_jsonl(self.manifest, [self.old])

    def valid(self, path, rec):
        return path.is_file() and rec.get('request_sha256') == 'request' and hashlib.sha256(path.read_bytes()).hexdigest() == rec.get('media_sha256')

    def commit(self, rec):
        atomic_jsonl(self.manifest, [self.old, rec])

    def recover(self):
        return recover_stage(self.stage, self.target, 'case1', self.valid, self.commit)

    def ready(self):
        self.media.write_bytes(b'media')
        write_stage_receipt(self.stage, self.record)

    def test_no_receipt_preserved(self):
        self.media.write_bytes(b'media')
        self.assertFalse(self.recover())
        self.assertFalse(self.target.exists())
        self.assertEqual(self.media.read_bytes(), b'media')

    def test_recover_after_receipt_before_publication(self):
        self.ready()
        self.assertTrue(self.recover())
        self.assertEqual(self.target.read_bytes(), b'media')
        self.assertEqual([json.loads(x) for x in self.manifest.read_text().splitlines()], [self.old, self.record])

    def test_recover_after_publication_before_manifest(self):
        self.ready()
        with self.assertRaises(RuntimeError):
            recover_stage(self.stage, self.target, 'case1', self.valid, lambda _: (_ for _ in ()).throw(RuntimeError('stop')))
        self.assertTrue(self.target.exists())
        self.assertEqual([json.loads(x) for x in self.manifest.read_text().splitlines()], [self.old])
        self.assertTrue(self.recover())

    def test_published_bytes_independent_of_stage(self):
        self.ready()
        self.assertTrue(self.recover())
        self.media.write_bytes(b"changed")
        self.assertEqual(self.target.read_bytes(), b"media")

    def test_existing_different_target_preserved(self):
        self.ready()
        self.target.write_bytes(b'other')
        self.assertFalse(self.recover())
        self.assertEqual(self.target.read_bytes(), b'other')

    def test_corrupt_stage_rejected(self):
        self.ready()
        self.media.write_bytes(b'bad')
        self.assertFalse(self.recover())
        self.assertFalse(self.target.exists())

    def test_wrong_request_rejected(self):
        self.media.write_bytes(b'media')
        write_stage_receipt(self.stage, dict(self.record, request_sha256='old'))
        self.assertFalse(self.recover())

    def test_torn_receipt_rejected(self):
        self.media.write_bytes(b'media')
        (self.stage / 'receipt.jsonl').write_text('{"id":')
        self.assertFalse(self.recover())

    def test_manifest_replace_failure_preserves_prior_records(self):
        self.ready()
        with patch('theama.inference.eval_commit.os.replace', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.recover()
        self.assertEqual([json.loads(x) for x in self.manifest.read_text().splitlines()], [self.old])
        self.assertTrue(self.recover())

    def test_case_id(self):
        for bad in ('', '.', '..', 'x/y', 'x\\y', 'C:evil'):
            with self.assertRaises(ValueError):
                case_stage(self.root, bad)

if __name__ == '__main__':
    unittest.main()
