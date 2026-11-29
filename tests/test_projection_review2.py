"""The revised experiment must preserve captures and frozen, reproducible decisions."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('projection_review2', ROOT / 'tools/verify_projection_review2.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class RevisedEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / 'record'
        shutil.copytree(review.DATA, self.data)

    def test_changed_capture_rejected(self):
        p = self.data / 'evidence/results_lt_b.json'
        p.write_text(p.read_text() + '\n')
        with self.assertRaisesRegex(AssertionError, 'results_lt_b.json'):
            review.verify(self.data)

    def test_private_profiler_container_rejected(self):
        (self.data / 'private.sqlite').write_bytes(b'private container stand-in')
        with self.assertRaisesRegex(AssertionError, 'private profiler container'):
            review.verify(self.data)

    def test_relabelled_verdict_rejected_even_with_updated_hash(self):
        name = 'evidence/lt-verdicts.md'
        p = self.data / name
        p.write_text(p.read_text().replace('| A4 | UNDECIDED |', '| A4 | PASS |'))
        ledger = json.loads((self.data / 'checksums-public.json').read_text())
        ledger[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        (self.data / 'checksums-public.json').write_text(json.dumps(ledger))
        with self.assertRaisesRegex(AssertionError, 'archived frozen evaluator'):
            review.verify(self.data)


class CaptureGuardEvidence(unittest.TestCase):
    def test_missing_capture_in_timing_process_rejected_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'record'
            shutil.copytree(review.CAPTUREFIX, data)
            name = 'evidence/results_lt_b.json'
            p = data / name
            d = json.loads(p.read_text())
            del d['capture']
            p.write_text(json.dumps(d))
            ledger = json.loads((data / 'checksums-public.json').read_text())
            ledger[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            (data / 'checksums-public.json').write_text(json.dumps(ledger))
            with self.assertRaisesRegex(AssertionError, 'full capture phase missing'):
                review.verify_capturefix(data)


if __name__ == '__main__':
    unittest.main()
