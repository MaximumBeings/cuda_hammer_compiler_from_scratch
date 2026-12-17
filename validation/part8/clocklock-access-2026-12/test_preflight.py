"""CPU mocks: never invoke nvidia-smi, sudo, ncu or any provider API."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('preflight', Path(__file__).with_name('preflight.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class Checks(unittest.TestCase):
    def scenario(self, fail=None):
        calls = []
        class Logger:
            stopped = False
            def poll(self): return 0 if self.stopped else None
            def terminate(self): self.stopped = True
            def wait(self, timeout=None): return 0
        def popen(cmd, stdout, **kwargs):
            stdout.write('timestamp,uuid,clock\nnow,GPU-abcd,1980\n')
            stdout.flush()
            return Logger()
        def run(cmd, **kwargs):
            calls.append(cmd)
            s = ' '.join(cmd)
            code, out = 0, ''
            if '--query-gpu=name,uuid,mig.mode.current,persistence_mode' in s:
                out = 'NVIDIA H100 80GB HBM3, GPU-abcd, Disabled, Disabled\n'
            elif '--query-supported-clocks=gr' in s: out = '1800\n1980\n'
            elif '-lgc' in cmd and fail == 'lock': code, out = 4, 'No permission'
            elif 'ncu' in cmd:
                if '--clock-control' not in cmd and fail in ('clock', 'counter'):
                    code, out = 9, ('Failed to lock clocks' if fail == 'clock' else 'ERR_NVGPUCTRPERM')
                else: out = 'dram__bytes_read.sum byte 0\n'
            elif '-rgc' in cmd and fail == 'cleanup': code, out = 4, 'No permission'
            return subprocess.CompletedProcess(cmd, code, out)
        with tempfile.TemporaryDirectory() as tmp:
            args = ['preflight', '--authorized-fresh-dedicated-h100-sxm-vm', '--gpu-uuid', 'GPU-abcd', '--smoke', sys.executable, '--out', str(Path(tmp)/'evidence')]
            with patch.object(sys, 'argv', args), patch.object(m.subprocess, 'run', run), patch.object(m.subprocess, 'Popen', popen), patch.object(m.time, 'sleep'), patch.object(m.os, 'geteuid', return_value=0):
                result = m.main()
        return result, calls

    def test_success_cleanup(self):
        result, calls = self.scenario()
        self.assertEqual(result, 0)
        self.assertEqual(sum('-lgc' in c for c in calls), 1)
        self.assertTrue(any('-rgc' in c for c in calls))
        self.assertTrue(any('-pm' in c and c[-1] == '0' for c in calls))
    def test_lock_refusal_stops_before_profiler(self):
        result, calls = self.scenario('lock')
        self.assertEqual(result, 1)
        self.assertFalse(any('ncu' in c for c in calls))
        self.assertTrue(any('-rgc' in c for c in calls))
    def test_counter_refusal_has_no_retry(self):
        result, calls = self.scenario('counter')
        self.assertEqual(result, 1)
        self.assertEqual(sum('ncu' in c for c in calls), 1)
    def test_clock_diagnostic_does_not_qualify(self):
        result, calls = self.scenario('clock')
        self.assertEqual(result, 1)
        self.assertEqual(sum('ncu' in c for c in calls), 2)
    def test_cleanup_failure_is_failure(self):
        self.assertEqual(self.scenario('cleanup')[0], 1)

if __name__ == '__main__': unittest.main()
