# SPDX-License-Identifier: Apache-2.0
"""Offline CLI tests: actual entrypoint with inference and media doubles."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/gen_eval_set.py'


class EvalSpecPreflightTest(unittest.TestCase):
    def setUp(self):
        self.spec = types.SimpleNamespace(fps=24, native_seconds=5, task='t2v',
                                          width=1280, height=704, num_frames=121, steps=50, guidance_scale=5.0)
        self.cfg = types.ModuleType('theama.inference.config')
        self.cfg.MODELS = {'ti2v-5b': self.spec,
                           'i2v-a14b': types.SimpleNamespace(fps=16, native_seconds=5, task='i2v')}
        self.cfg.DEFAULT_NEGATIVE_PROMPT = 'negative-v1'
        mux = types.ModuleType('theama.inference.mux')
        mux.mux_mp4 = lambda *a, **k: self.fail('unexpected generation')
        mux.probe_mp4 = lambda p, *, decode_frames: dict(video_codec='h264', fps=24, width=1280, height=704, video_frame_count=121, duration=5, video_duration=5, audio_duration=5,
                                      has_audio=True, audio_codec='aac')
        blocked = types.ModuleType('theama.inference.t2v')
        def unexpected(*args, **kwargs):
            self.fail('inference initialized before preflight')
        blocked.generate_frames = blocked.save_frames = blocked.load_pipeline = unexpected
        blocked.generate_frames_i2v = blocked.load_i2v_pipeline = unexpected
        modules = {'theama.inference.config': self.cfg, 'theama.inference.mux': mux,
                   'theama.inference.t2v': blocked, 'theama.inference.i2v': blocked}
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, modules).start()
        loader = importlib.util.spec_from_file_location('eval_cli_spec', SCRIPT)
        self.module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(self.module)
        self.row = dict(id='case', prompt='scene', category='motion')
        self.args = argparse.Namespace(model='ti2v-5b', seed=42, model_path=None, no_offload=False)

    def test_full_spec_changes_invalidate_receipt(self):
        original = self.module.request_sha256(self.row, self.args, self.spec, 'a' * 64)
        for key, value in [('width', 720), ('height', 1280), ('steps', 40), ('guidance_scale', 3.0)]:
            with self.subTest(key=key):
                changed = types.SimpleNamespace(**{**vars(self.spec), key: value})
                self.assertNotEqual(original, self.module.request_sha256(self.row, self.args, changed, 'a' * 64))

    def test_negative_prompt_changes_invalidate_receipt(self):
        original = self.module.request_sha256(self.row, self.args, self.spec, 'a' * 64)
        with patch.object(self.module, 'DEFAULT_NEGATIVE_PROMPT', 'negative-v2', create=True):
            self.assertNotEqual(original, self.module.request_sha256(self.row, self.args, self.spec, 'a' * 64))

    def test_i2v_rejected_without_engine_initialization(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'eval.jsonl'
            source.write_text(json.dumps(self.row) + '\n')
            out = root / 'out'
            with patch.object(sys, 'argv', [str(SCRIPT), '--out', str(out), '--eval-set', str(source), '--model', 'i2v-a14b']):
                with self.assertRaisesRegex(SystemExit, 'I2V eval needs conditioning frames'):
                    self.module.main()
            self.assertFalse(out.exists())


    def test_invalid_limit_does_not_allocate_output_or_initialize_engine(self):
        for limit in ('0', '-1'):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                source = root / 'eval.jsonl'
                source.write_text(json.dumps(self.row) + '\n')
                out = root / 'out'
                argv = [str(SCRIPT), '--out', str(out), '--eval-set', str(source), '--limit', limit]
                with patch.object(sys, 'argv', argv):
                    with self.assertRaisesRegex(SystemExit, 'positive integer'):
                        self.module.main()
                self.assertFalse(out.exists())

    def test_invalid_later_row_rejected_before_any_generation(self):
        bad_rows = [
            None, [], dict(self.row, id='two', prompt=' '),
            dict(self.row, id='two', category=None), dict(self.row, id='../bad'),
            dict(self.row, id='two', metadata={'score': float('nan')}), self.row,
        ]
        for row in bad_rows:
            with self.subTest(row=row), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                source = root / 'eval.jsonl'
                source.write_text(json.dumps(self.row) + '\n' + json.dumps(row) + '\n')
                out = root / 'out'
                with patch.object(sys, 'argv', [str(SCRIPT), '--out', str(out), '--eval-set', str(source)]):
                    with self.assertRaisesRegex(SystemExit, 'Invalid eval set'):
                        self.module.main()
                self.assertFalse(out.exists())

    def test_positive_limit_checks_selected_prefix_only(self):
        self.assertEqual(self.module.validate_eval_rows([self.row, None], 1), [self.row])
        self.assertEqual(self.module.validate_eval_rows([self.row], None), [self.row])
        with self.assertRaisesRegex(ValueError, 'Empty eval set'):
            self.module.validate_eval_rows([], None)


if __name__ == '__main__':
    unittest.main()
