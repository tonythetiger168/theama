# SPDX-License-Identifier: Apache-2.0
"""CPU-only CLI regression: stub media probe, never initialize model or GPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/gen_eval_set.py'


class ResumeTest(unittest.TestCase):
    def test_cli(self):
        spec = types.SimpleNamespace(fps=24, native_seconds=5, task='t2v',
                                     width=1280, height=704, num_frames=121)
        cfg = types.ModuleType('theama.inference.config')
        cfg.MODELS = {'ti2v-5b': spec, 't2v-a14b': spec}
        cfg.DEFAULT_NEGATIVE_PROMPT = 'negative-v1'
        mux = types.ModuleType('theama.inference.mux')
        mux.mux_mp4 = lambda *a, **k: self.fail('unexpected generation')
        mux.probe_mp4 = lambda p, *, decode_frames: dict(video_codec='h264', fps=24, width=1280, height=704, video_frame_count=121, duration=5, video_duration=5, audio_duration=5,
                                      has_audio=True, audio_codec='aac')
        blocked = types.ModuleType('theama.inference.t2v')
        mods = {'theama.inference.config': cfg, 'theama.inference.mux': mux,
                'theama.inference.t2v': blocked, 'theama.inference.i2v': blocked}
        with patch.dict(sys.modules, mods):
            loader = importlib.util.spec_from_file_location('eval_cli', SCRIPT)
            module = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(module)
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                model = root / 'model'
                model.mkdir()
                (model / 'model_index.json').write_text('{}')
                (model / 'weights.safetensors').write_bytes(b'weights')
                snapshot = module.model_snapshot_sha256(model)
                media = root / 'case.mp4'
                media.write_bytes(b'original synthetic clip')
                eval_set = root / 'eval.jsonl'
                row = dict(id='case', prompt='original prompt', category='motion')
                eval_set.write_text(json.dumps(row) + '\n')
                manifest = root / 'manifest.jsonl'
                request = dict(schema='theama.eval-request.v3', row=row,
                               model='ti2v-5b', seed=42, model_path=str(model), no_offload=False,
                               model_snapshot_sha256=snapshot,
                               spec=vars(spec), negative_prompt='negative-v1')
                digest = hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True,
                    allow_nan=False, separators=(',', ':')).encode()).hexdigest()
                record = dict(id='case', request_sha256=digest, model_snapshot_sha256=snapshot,
                              media_sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
                              audio_source='synthetic_silence', av_sync_verified=False)
                def run(extra=()):
                    with patch.object(sys, 'argv', [str(SCRIPT), '--out', d,
                                      '--eval-set', str(eval_set), '--model-path', str(model), *extra]):
                        return module.main()
                manifest.write_text(json.dumps(record) + '\n')
                self.assertEqual(run(), 0)
                for label, extra in [('seed', ('--seed', '43')),
                                     ('model', ('--model', 't2v-a14b')),
                                     ('path', ('--model-path', '/new/model'))]:
                    with self.subTest(label=label):
                        if label == 'path':
                            with self.assertRaises(SystemExit):
                                run(extra)
                        else:
                            self.assertEqual(run(extra), 1)
                            self.assertEqual(json.loads((root / 'summary.json').read_text())['blocked'], ['case'])
                        self.assertEqual(json.loads(manifest.read_text()), record)
                        self.assertEqual(media.read_bytes(), b'original synthetic clip')
                eval_set.write_text(json.dumps(dict(row, prompt='changed')) + '\n')
                self.assertEqual(run(), 1)
                self.assertEqual(json.loads((root / 'summary.json').read_text())['blocked'], ['case'])
                self.assertEqual(json.loads(manifest.read_text()), record)
                eval_set.write_text(json.dumps(row) + '\n')
                media.write_bytes(b'tampered')
                self.assertEqual(run(), 1)
                self.assertEqual(json.loads(manifest.read_text()), record)
                self.assertEqual(media.read_bytes(), b'tampered')
                media.write_bytes(b'original synthetic clip')
                manifest.unlink()
                self.assertEqual(run(), 1)
                self.assertFalse(manifest.exists())
                self.assertEqual(media.read_bytes(), b'original synthetic clip')
                manifest.write_text(json.dumps(record) + '\n' + json.dumps(record) + '\n')
                with self.assertRaises(SystemExit):
                    run()


if __name__ == '__main__':
    unittest.main()

