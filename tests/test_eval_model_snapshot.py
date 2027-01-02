# SPDX-License-Identifier: Apache-2.0
"""CPU-only eval CLI identity regressions: local synthetic model bytes, no GPU."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/gen_eval_set.py'


class EvalModelSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'model_index.json').write_text('{}')
        self.weights = self.model / 'weights.safetensors'
        self.weights.write_bytes(b'weights-A')
        self.processor = self.model / 'processor.json'
        self.processor.write_bytes(b'processor-A')
        self.source = self.root / 'eval.jsonl'
        self.row = dict(id='case', prompt='scene', category='motion', rubric='v1')
        self.source.write_text(json.dumps(self.row) + '\n')
        self.out = self.root / 'out'
        self.calls = []
        self.spec = types.SimpleNamespace(fps=24, native_seconds=5, task='t2v',
                                          width=1280, height=704, num_frames=121,
                                          repo_id='synthetic/model')
        cfg = types.ModuleType('theama.inference.config')
        cfg.MODELS = {'ti2v-5b': self.spec}
        cfg.DEFAULT_NEGATIVE_PROMPT = 'negative'
        mux = types.ModuleType('theama.inference.mux')
        mux.mux_mp4 = lambda src, dst, **kw: dst.write_bytes(b'synthetic media')
        mux.probe_mp4 = lambda p, *, decode_frames: dict(
            video_codec='h264', fps=24, width=1280, height=704,
            video_frame_count=121, duration=5, video_duration=5, audio_duration=5,
            has_audio=True, audio_codec='aac')
        self.infer = types.ModuleType('theama.inference.t2v')
        self.infer.load_pipeline = self.load
        self.infer.generate_frames = lambda *a, **k: []
        self.infer.save_frames = lambda *a, **k: None
        self.hub = types.ModuleType('huggingface_hub')
        self.hub.snapshot_download = self.cached_snapshot
        modules = {'theama.inference.config': cfg, 'theama.inference.mux': mux,
                   'theama.inference.t2v': self.infer, 'huggingface_hub': self.hub}
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        loader = importlib.util.spec_from_file_location('eval_model_snapshot', SCRIPT)
        self.module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(self.module)

    def load(self, *args, **kwargs):
        self.calls.append(('load', kwargs['model_path']))
        return object(), None

    def cached_snapshot(self, **kwargs):
        self.calls.append(('cache', kwargs))
        return str(self.model)

    def run_cli(self, explicit=True):
        args = [str(SCRIPT), '--out', str(self.out), '--eval-set', str(self.source)]
        if explicit:
            args += ['--model-path', str(self.model)]
        with patch.object(sys, 'argv', args):
            return self.module.main()

    def assert_changed_rejected(self, change):
        self.assertEqual(self.run_cli(), 0)
        def preserved():
            return {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob('*')
                    if p.is_file() and p.name != 'summary.json'}
        before = preserved()
        change()
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.calls, [('load', str(self.model))])
        self.assertEqual(preserved(), before)
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['blocked'], ['case'])
        self.assertEqual(summary['failed'], ['case'])

    def test_identical_snapshot_resumes_without_model_load(self):
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, [('load', str(self.model))])

    def test_same_path_changed_weights_rejects_old_receipt(self):
        self.assert_changed_rejected(lambda: self.weights.write_bytes(b'weights-B'))

    def test_same_path_changed_processor_rejects_old_receipt(self):
        self.assert_changed_rejected(lambda: self.processor.write_bytes(b'processor-B'))

    def test_changed_case_rubric_rejects_old_receipt(self):
        self.assert_changed_rejected(lambda: self.source.write_text(
            json.dumps(dict(self.row, rubric='v2')) + '\n'))

    def test_missing_weights_rejected_before_loading_pipeline(self):
        self.weights.unlink()
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(self.calls, [])

    def test_default_resolves_cached_snapshot_and_passes_path(self):
        self.assertEqual(self.run_cli(explicit=False), 0)
        self.assertEqual(self.calls, [('cache', {'repo_id': 'synthetic/model',
                                                'local_files_only': True}),
                                      ('load', str(self.model))])

    def test_model_changed_during_load_does_not_generate(self):
        def changing_load(*args, **kwargs):
            self.weights.write_bytes(b'weights-B')
            return self.load(*args, **kwargs)
        self.infer.load_pipeline = changing_load
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertFalse((self.out / 'case.mp4').exists())
        self.assertFalse((self.out / 'manifest.jsonl').exists())

    def test_receipt_exposes_bound_snapshot_digest(self):
        self.assertEqual(self.run_cli(), 0)
        receipt = json.loads((self.out / 'manifest.jsonl').read_text())
        self.assertRegex(receipt['model_snapshot_sha256'], r'^[0-9a-f]{64}$')
        receipt['model_snapshot_sha256'] = '0' * 64
        (self.out / 'manifest.jsonl').write_text(json.dumps(receipt) + '\n')
        before = (self.out / 'manifest.jsonl').read_bytes()
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual((self.out / 'manifest.jsonl').read_bytes(), before)
        self.assertEqual(self.calls, [('load', str(self.model))])


if __name__ == '__main__':
    unittest.main()

