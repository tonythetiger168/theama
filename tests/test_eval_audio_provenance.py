# SPDX-License-Identifier: Apache-2.0
"""Independent CPU CLI checks for the M1 silent-audio receipt boundary."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import tempfile

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/gen_eval_set.py'


class AudioProvenanceTest(unittest.TestCase):
    def setUp(self):
        spec = self.spec = types.SimpleNamespace(fps=24, native_seconds=5, task='t2v',
                                                   width=1280, height=704, num_frames=121)
        cfg = types.ModuleType('theama.inference.config')
        cfg.MODELS = {'ti2v-5b': spec}
        cfg.DEFAULT_NEGATIVE_PROMPT = 'negative'
        mux = types.ModuleType('theama.inference.mux')
        self.calls = []
        def fake_mux(src, dst, **kwargs):
            self.assertIsNone(kwargs.get('audio_path'))
            dst.write_bytes(b'synthetic media')
        mux.mux_mp4 = fake_mux
        mux.probe_mp4 = lambda p, *, decode_frames: dict(video_codec='h264', fps=24, width=1280, height=704, video_frame_count=121,
                                     duration=5, video_duration=5, audio_duration=5,
                                     has_audio=True, audio_codec='aac')
        infer = types.ModuleType('theama.inference.t2v')
        infer.load_pipeline = lambda *a, **k: (object(), None)
        infer.generate_frames = lambda *a, **k: self.calls.append(a[2]) or []
        infer.save_frames = lambda *a, **k: None
        p = patch.dict(sys.modules, {'theama.inference.config': cfg,
                                     'theama.inference.mux': mux,
                                     'theama.inference.t2v': infer})
        p.start()
        self.addCleanup(p.stop)
        loader = importlib.util.spec_from_file_location('eval_audio', SCRIPT)
        self.mod = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(self.mod)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / 'model'
        self.model.mkdir()
        (self.model / 'model_index.json').write_text('{}')
        (self.model / 'weights.safetensors').write_bytes(b'weights')
        self.snapshot = self.mod.model_snapshot_sha256(self.model)
        self.out = Path(tmp.name) / 'out'
        self.source = Path(tmp.name) / 'eval.jsonl'
        self.row = dict(id='case', prompt='scene', category='motion')
        self.source.write_text(json.dumps(self.row) + '\n')

    def run_cli(self):
        with patch.object(sys, 'argv', [str(SCRIPT), '--out', str(self.out),
                                       '--eval-set', str(self.source), '--model-path', str(self.model)]):
            return self.mod.main()

    def make_receipt(self, **fields):
        self.out.mkdir(exist_ok=True)
        target = self.out / 'case.mp4'
        target.write_bytes(b'original')
        args = argparse.Namespace(model='ti2v-5b', seed=42, model_path=str(self.model), no_offload=False)
        rec = dict(id='case', media_sha256=self.mod.file_sha256(target),
                   request_sha256=self.mod.request_sha256(self.row, args, self.spec, self.snapshot),
                   model_snapshot_sha256=self.snapshot, **fields)
        (self.out / 'manifest.jsonl').write_text(json.dumps(rec) + '\n')
        return target

    def test_fresh_m1_receipt_explicitly_not_sync_verified(self):
        self.assertEqual(self.run_cli(), 0)
        rec = json.loads((self.out / 'manifest.jsonl').read_text())
        self.assertEqual(rec['audio_source'], 'synthetic_silence')
        self.assertIs(rec['av_sync_verified'], False)
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['validation_scope'], 'media_format_only')
        self.assertIs(summary['av_sync_verified'], False)
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, ['scene'])

    def assert_rejected(self, **fields):
        target = self.make_receipt(**fields)
        before = (self.out / 'manifest.jsonl').read_bytes()
        self.assertEqual(self.run_cli(), 1)
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['blocked'], ['case'])
        self.assertEqual(summary['failed'], ['case'])
        self.assertEqual((self.out / 'manifest.jsonl').read_bytes(), before)
        self.assertEqual(target.read_bytes(), b'original')
        self.assertEqual(self.calls, [])

    def test_legacy_receipt_rejected(self):
        self.assert_rejected()

    def test_false_sync_claim_rejected(self):
        self.assert_rejected(audio_source='synthetic_silence', av_sync_verified=True)

    def test_wrong_audio_origin_rejected(self):
        self.assert_rejected(audio_source='model_generated', av_sync_verified=False)

    def test_non_boolean_sync_rejected(self):
        self.assert_rejected(audio_source='synthetic_silence', av_sync_verified=0)

    def test_explicit_silent_receipt_can_resume(self):
        self.make_receipt(audio_source='synthetic_silence', av_sync_verified=False)
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()

