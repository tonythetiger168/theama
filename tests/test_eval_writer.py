import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from theama.inference.eval_commit import atomic_jsonl, output_writer, OutputWriterBusy

class WriterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def child(self, code, *args):
        return subprocess.run([sys.executable, '-c', code, *map(str,args)], capture_output=True, text=True, timeout=10)

    def test_second_process_rejected_before_manifest_write(self):
        manifest = self.root/'manifest.jsonl'
        atomic_jsonl(manifest, [{'id':'first'}])
        code = '''from pathlib import Path
import sys
from theama.inference.eval_commit import output_writer, OutputWriterBusy, atomic_jsonl
p=Path(sys.argv[1])
try:
    with output_writer(p):
        atomic_jsonl(p/'manifest.jsonl', [{'id':'second'}])
except OutputWriterBusy:
    sys.exit(23)
'''
        with output_writer(self.root):
            result=self.child(code, self.root)
            self.assertEqual(result.returncode,23,result.stderr)
            self.assertEqual(json.loads(manifest.read_text()),{'id':'first'})
        self.assertEqual(self.child(code,self.root).returncode,0)

    def test_exception_releases_lock(self):
        with self.assertRaisesRegex(ValueError,'stop'):
            with output_writer(self.root):
                raise ValueError('stop')
        with output_writer(self.root):
            self.assertTrue((self.root/'.eval-writer.lock').is_file())

    def test_distinct_output_directories_do_not_block(self):
        other=self.root/'other'; other.mkdir()
        with output_writer(self.root):
            with output_writer(other):
                self.assertTrue((other/'.eval-writer.lock').exists())

    def test_abnormal_exit_releases_os_lock(self):
        code='''from pathlib import Path
import os,sys
from theama.inference.eval_commit import output_writer
with output_writer(Path(sys.argv[1])):
    os._exit(0)
'''
        self.assertEqual(self.child(code,self.root).returncode,0)
        with output_writer(self.root):
            self.assertTrue((self.root/'.eval-writer.lock').exists())

    def test_same_process_distinct_handle_rejected(self):
        with output_writer(self.root):
            with self.assertRaises(OutputWriterBusy):
                with output_writer(self.root):
                    self.fail('unexpected lock ownership')

if __name__=='__main__': unittest.main()
