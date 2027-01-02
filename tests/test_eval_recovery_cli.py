import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'gen_eval_set.py'


class EvalRecoveryCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'model_index.json').write_text('{}')
        (self.model / 'weights.bin').write_bytes(b'weights')
        self.out = self.root / 'out'
        self.rows = self.root / 'eval.jsonl'
        self.rows.write_text(''.join(json.dumps({'id': i, 'category': 'test', 'prompt': i}) + '\n' for i in ('case1', 'case2')))
        self.calls = []
        config = types.ModuleType('theama.inference.config')
        config.DEFAULT_NEGATIVE_PROMPT = ''
        config.MODELS = {'ti2v-5b': types.SimpleNamespace(task='t2v', fps=24, num_frames=24, native_seconds=1, width=8, height=8)}
        mux = types.ModuleType('theama.inference.mux')
        mux.mux_mp4 = lambda tmp, path, fps: Path(path).write_bytes(b'media')
        mux.probe_mp4 = lambda path, decode_frames: {'video_codec':'h264','fps':24,'duration':1.,'video_duration':1.,'audio_duration':1.,'has_audio':True,'audio_codec':'aac','width':8,'height':8,'video_frame_count':24}
        t2v = types.ModuleType('theama.inference.t2v')
        t2v.generate_frames = lambda pipe, spec, prompt, seed: self.calls.append(prompt)
        t2v.load_pipeline = lambda *args, **kwargs: (None, None)
        t2v.save_frames = lambda *args: None
        self.modules = patch.dict(sys.modules, {'theama.inference.config':config, 'theama.inference.mux':mux, 'theama.inference.t2v':t2v})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        spec = importlib.util.spec_from_file_location('eval_script', SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def run_cli(self):
        with patch.object(sys, 'argv', [str(SCRIPT), '--out', str(self.out), '--model-path', str(self.model), '--eval-set', str(self.rows)]):
            return self.script.main()

    def test_recover_without_regeneration_after_publish(self):
        orig = self.script.atomic_jsonl
        def interrupt(path, records):
            if path.name == 'manifest.jsonl':
                raise RuntimeError('stop after publication')
            return orig(path, records)
        with patch.object(self.script, 'atomic_jsonl', side_effect=interrupt):
            with self.assertRaises(RuntimeError):
                self.run_cli()
        self.assertEqual(self.calls, ['case1'])
        self.assertTrue((self.out/'case1.mp4').exists())
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, ['case1', 'case2'])
        self.assertEqual(self.run_cli(), 0)
        self.assertEqual(self.calls, ['case1', 'case2'])

    def test_ambiguous_stage_does_not_overwrite_or_block_independent_case(self):
        stage = self.out/'.eval-stage'/'case1'
        stage.mkdir(parents=True)
        (stage/'media.mp4').write_bytes(b'unknown')
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(self.calls, ['case2'])
        self.assertFalse((self.out/'case1.mp4').exists())
        self.assertEqual((stage/'media.mp4').read_bytes(), b'unknown')
        summary = json.loads((self.out/'summary.json').read_text())
        self.assertEqual(summary['blocked'], ['case1'])
        self.assertEqual(summary['ok'], 1)
        self.assertFalse(summary['av_sync_verified'])

if __name__ == '__main__':
    unittest.main()
