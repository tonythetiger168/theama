# SPDX-License-Identifier: Apache-2.0
"""CPU-only CLI regression for fail-fast generated-media validation."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/gen_eval_set.py'


class EvalOutputGateTests(unittest.TestCase):
    def run_cases(self, invalid=None):
        spec = types.SimpleNamespace(fps=24, native_seconds=5, task='t2v',
                                     width=1280, height=704, num_frames=121)
        cfg = types.ModuleType('theama.inference.config')
        cfg.MODELS = {'ti2v-5b': spec}
        cfg.DEFAULT_NEGATIVE_PROMPT = 'negative'
        mux = types.ModuleType('theama.inference.mux')
        mux.mux_mp4 = lambda src, dst, **kw: dst.write_bytes(b'synthetic media')
        good = dict(video_codec='h264', fps=24, width=1280, height=704, video_frame_count=121, duration=5, video_duration=5, audio_duration=5,
                    has_audio=True, audio_codec='aac')
        mux.probe_mp4 = lambda p, *, decode_frames: dict(good, **(invalid or {}))
        infer = types.ModuleType('theama.inference.t2v')
        calls = []
        infer.load_pipeline = lambda *a, **k: (object(), None)
        infer.generate_frames = lambda *a, **k: calls.append(a[2]) or []
        infer.save_frames = lambda *a, **k: None
        mods = {'theama.inference.config': cfg, 'theama.inference.mux': mux,
                'theama.inference.t2v': infer}
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, mods):
            root = Path(d)
            model = root / 'model'
            model.mkdir()
            (model / 'model_index.json').write_text('{}')
            (model / 'weights.safetensors').write_bytes(b'weights')
            source = root / 'eval.jsonl'
            source.write_text(''.join(json.dumps(dict(id=i, prompt=i, category='motion')) + '\n'
                                      for i in ('one', 'two')))
            out = root / 'out'
            loader = importlib.util.spec_from_file_location('eval_gate', SCRIPT)
            mod = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(mod)
            with patch.object(sys, 'argv', [str(SCRIPT), '--out', str(out), '--eval-set', str(source), '--model-path', str(model)]):
                if invalid:
                    with self.assertRaises(SystemExit):
                        mod.main()
                    self.assertEqual(calls, ['one'])
                    self.assertEqual((out / '.eval-stage' / 'one' / 'media.mp4').read_bytes(), b'synthetic media')
                    self.assertFalse((out / '.eval-stage' / 'one' / 'receipt.jsonl').exists())
                    self.assertFalse((out / 'one.mp4').exists())
                    self.assertFalse((out / 'two.mp4').exists())
                    self.assertFalse((out / 'manifest.jsonl').exists())
                else:
                    self.assertEqual(mod.main(), 0)
                    self.assertEqual(calls, ['one', 'two'])
                    self.assertEqual(len((out / 'manifest.jsonl').read_text().splitlines()), 2)

    def test_valid_media(self):
        self.run_cases()

    def test_bad_codec(self):
        self.run_cases({'video_codec': 'hevc'})

    def test_wrong_frame_count(self):
        self.run_cases({"video_frame_count": 120})

    def test_missing_audio(self):
        self.run_cases({'has_audio': False})

    def test_short_duration(self):
        self.run_cases({'duration': 1})

    def test_infinite_duration(self):
        self.run_cases({'duration': float('inf')})

    def test_wrong_model_geometry(self):
        self.run_cases({'width': 640})

    def test_excess_duration_even_when_streams_agree(self):
        self.run_cases({'duration': 8, 'video_duration': 8, 'audio_duration': 8})

    def test_mismatched_streams_stop_before_next_case(self):
        self.run_cases({'duration': 8, 'audio_duration': 8})


if __name__ == '__main__':
    unittest.main()

