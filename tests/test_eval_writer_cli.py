import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from theama.inference.eval_commit import output_writer, OutputWriterBusy

class CliWriterTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.source=self.root/'eval.jsonl'; self.source.write_text(json.dumps({'id':'a'})+'\n')
        self.out=self.root/'output'; self.out.mkdir()
        config=types.ModuleType('theama.inference.config')
        config.DEFAULT_NEGATIVE_PROMPT=''; config.MODELS={'ti2v-5b':types.SimpleNamespace(task='t2v')}
        mux=types.ModuleType('theama.inference.mux'); mux.mux_mp4=lambda *a:None; mux.probe_mp4=lambda *a:None
        spec=importlib.util.spec_from_file_location('eval_cli_under_test',Path(__file__).resolve().parents[1]/'scripts/gen_eval_set.py')
        self.cli=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'theama.inference.config':config,'theama.inference.mux':mux}):
            spec.loader.exec_module(self.cli)

    def run_main(self):
        with patch.object(sys,'argv',['gen_eval_set.py','--out',str(self.out),'--eval-set',str(self.source)]):
            return self.cli.main()

    def test_cli_rejects_busy_before_run_eval(self):
        with output_writer(self.out), patch.object(self.cli,'_run_eval') as runner:
            with self.assertRaisesRegex(SystemExit,'active eval writer'):
                self.run_main()
            runner.assert_not_called()
            self.assertFalse((self.out/'manifest.jsonl').exists())

    def test_cli_holds_lock_for_entire_runner_and_releases_after(self):
        def check(*args):
            with self.assertRaises(OutputWriterBusy):
                with output_writer(self.out):
                    self.fail('unexpected acquisition')
            return 7
        with patch.object(self.cli,'_run_eval',side_effect=check) as runner:
            self.assertEqual(self.run_main(),7)
            runner.assert_called_once()
        with output_writer(self.out): pass

if __name__=='__main__': unittest.main()
