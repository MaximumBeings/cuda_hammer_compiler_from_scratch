#!/usr/bin/env python3
"""Verify the separate revised experiment without reclassifying the original run."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'validation/part8/results/h100-posthoc3-review2'


def verify(data=DATA):
    ledger = json.loads((data / 'checksums-public.json').read_text())
    assert len(ledger) == 77, 'unexpected capture inventory'
    for name, digest in ledger.items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert hashlib.sha256((data / path).read_bytes()).hexdigest() == digest, name
    assert not list(data.rglob('*.nsys-rep')) and not list(data.rglob('*.sqlite')), 'private profiler container published'
    qualification = json.loads((data / 'protocol-qualification.json').read_text())
    assert qualification['timing_protocol_compliant'] is False and qualification['timing_verdicts_are_conditional_only'] is True, 'first revised timing must retain its protocol deviation'
    e = data / 'evidence'
    read = lambda name: json.loads((e / name).read_text())
    a, b = read('results_lt_a_final.json'), read('results_lt_b.json')
    assert a['complete'] and b['complete'] and a['device'] == b['device']
    assert read('profile-derived-checks.json')['same_kernel_names_geometry'] == {'P1': True, 'D1': True, 'D2': True}
    groups = {}
    with (e / 'identity-kernels.csv').open() as f:
        for row in csv.reader(f):
            if row[0] == 'text':
                continue
            groups.setdefault(row[0], []).append(row[3:])
    for shape in ('P1', 'D1', 'D2'):
        hammer, direct = groups.get('identity/' + shape + '/hammer'), groups.get('identity/' + shape + '/direct')
        assert hammer and hammer == direct, 'derived profiler kernel identity: ' + shape
    assert (data / 'memcheck.exit').read_text().strip() == '0'
    assert 'ERROR SUMMARY: 0 errors' in (e / 'memcheck.log').read_text()
    assert (data / 'phase-b.exit').read_text().strip() == '0'
    gemm = read('results_gemm.json')
    assert gemm['device']['name'] == a['device']['name']
    failed = [r for r in gemm['results'] if not r['correct']]
    assert len(gemm['results']) == 66 and len(failed) == 3
    assert all(r['precision'] == 'tf32' for r in failed)
    assert all(r['correct'] for r in gemm['results'] if r['family'] == 'hammer')
    assert (data / 'gemm.exit').read_text().strip() == '1', 'recorded GEMM failures must remain visible'
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'verdicts.md'
        subprocess.run([sys.executable, str(data / 'source/117_collect_results.py'), '--lt', str(e / 'results_lt_a_final.json'), '--lt-timing', str(e / 'results_lt_b.json'), '--clocks', str(e / 'clocks.csv'), '--out', str(target)], check=True, capture_output=True, text=True)
        expected = (e / 'lt-verdicts.md').read_text()
        assert target.read_text() == expected, 'verdicts differ from the archived frozen evaluator'
    original = json.loads((ROOT / 'validation/part8/results/h100-posthoc3/criteria-results.json').read_text())
    assert original['criteria']['A5'] == 'UNDECIDED', 'original A5 must not be relabelled under revised rules'
    return len(ledger)


CAPTUREFIX = ROOT / 'validation/part8/results/h100-posthoc3-capturefix'


def verify_capturefix(data=CAPTUREFIX):
    ledger = json.loads((data / 'checksums-public.json').read_text())
    assert len(ledger) == 62, 'unexpected capture-guard rerun inventory'
    for name, digest in ledger.items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert hashlib.sha256((data / path).read_bytes()).hexdigest() == digest, name
    assert not list(data.rglob('*.nsys-rep')) and not list(data.rglob('*.sqlite'))
    e = data / 'evidence'
    a = json.loads((e / 'results_lt_a.json').read_text())
    b = json.loads((e / 'results_lt_b.json').read_text())
    assert a['complete'] and b['complete'] and a['device'] == b['device']
    for record in (a, b):
        assert 'capture' in record, 'full capture phase missing from a process'
        c = record['capture']
        assert all(c[k] for k in ['warm_calls_ok', 'captured_calls_ok', 'capture_ended_ok', 'graph_replay_bitwise_equal_to_eager', 'two_streams_bitwise_equal_to_serial'])
        assert all(c[k] == 0 for k in ['plans_created_during_capture', 'workspaces_created_during_capture', 'capture_refusals_during_capture'])
    for name in ['compile.exit', 'phase-a.exit', 'phase-b.exit', 'memcheck.exit', 'profile.exit', 'export.exit', 'evaluate.exit']:
        assert (data / name).read_text().strip() == '0', name
    assert 'ERROR SUMMARY: 0 errors' in (e / 'memcheck.log').read_text()
    groups = {}
    with (e / 'identity-kernels.csv').open() as f:
        for row in csv.reader(f):
            if row[0] != 'text':
                groups.setdefault(row[0], []).append(row[3:])
    for shape in ('P1', 'D1', 'D2'):
        h, d = groups.get('identity/' + shape + '/hammer'), groups.get('identity/' + shape + '/direct')
        assert h and h == d, 'profiler identity: ' + shape
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'verdicts.md'
        subprocess.run([sys.executable, str(data / 'source/117_collect_results.py'), '--lt', str(e / 'results_lt_a.json'), '--lt-timing', str(e / 'results_lt_b.json'), '--clocks', str(e / 'clocks.csv'), '--out', str(out)], check=True, capture_output=True, text=True)
        assert out.read_text() == (e / 'lt-verdicts.md').read_text(), 'capture-guard verdicts differ from frozen evaluator'
    return len(ledger)


if __name__ == '__main__':
    try:
        n = verify() + verify_capturefix()
        print('PASS: %d revised capture hashes, per-process capture guards, frozen verdicts, retained failures and original A5' % n)
    except (AssertionError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print('FAIL:', exc)
        raise SystemExit(1)
