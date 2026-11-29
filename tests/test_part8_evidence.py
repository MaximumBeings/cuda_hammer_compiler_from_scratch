"""Publication guards must not accept measurements unlocked by unrelated GPU evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class ScopedEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ['tools/verify_part8.py', 'tools/embed_part8_listings.py', 'docs/part4/code/044_a_full_cuda_program_from_ir_to_gpu_end_to_end.cu']:
            dst = self.root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dst)
        shutil.copytree(ROOT / 'docs/part8', self.root / 'docs/part8')
        shutil.copytree(ROOT / 'validation/part8/results', self.root / 'validation/part8/results')
        self.page = self.root / 'docs/part8/37-cuda-hammer-against-hand-written-cuda.md'
        self.result = self.root / 'validation/part8/results/unrelated'
        self.result.mkdir(parents=True)
        self.payload = {'schema': 1, 'device': {'name': 'UNRELATED', 'cc': '0.0', 'sms': 1}, 'settings': {}, 'results': []}
        (self.result / 'results_cuda.json').write_text(json.dumps(self.payload))

    def check_fails(self, message):
        run = subprocess.run([sys.executable, str(self.root / 'tools/verify_part8.py')], text=True, capture_output=True)
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertIn(message, run.stdout)

    def test_unrelated_gpu_does_not_unlock_rate(self):
        self.page.write_text(self.page.read_text() + '\nInvented measurement: 9999 GB/s.\n')
        self.check_fails('unbacked rate/time')

    def test_unrelated_gpu_does_not_remove_pending_requirement(self):
        self.page.write_text('# Chapter 37\nNo results block and no pending marker.\n')
        self.check_fails('no verified results block or RESULTS-PENDING marker')

    def test_changed_json_rejected_by_hash(self):
        path = self.root / 'validation/part8/results/h100-sxm/run2/results_cuda.json'
        data = json.loads(path.read_text())
        next(row for row in data['results'] if row.get('median_ms'))['median_ms'] += 1.0
        path.write_text(json.dumps(data))
        self.check_fails('scoped JSON checksum mismatch')

    def test_cross_gpu_table_rejected(self):
        other = dict(self.payload, device={'name': 'DIFFERENT GPU', 'cc': '9.0', 'sms': 132})
        (self.result / 'results_python.json').write_text(json.dumps(other))
        (self.result / 'tables_python.md').write_text('invented table')
        page = self.root / 'docs/part8/38-against-triton-torch-compile-and-cutile.md'
        page.write_text(page.read_text() + '\n<!-- results:python:begin -->\n<!-- results-source:validation/part8/results/unrelated/tables_python.md -->\ninvented table\n<!-- results:python:end -->\n')
        self.check_fails('results block mixes GPUs')

if __name__ == '__main__':
    unittest.main()
