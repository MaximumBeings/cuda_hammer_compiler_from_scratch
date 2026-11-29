#!/usr/bin/env python3
"""Verify the bounded Chapter 42 execution record; never populate book timing tables."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'validation/part8/results/h100-posthoc3'


def host_verdict(row):
    by = {r['label']: r for r in row['comparisons']}
    observed = by['hammer_vs_direct']
    null = by['null_direct2_vs_direct']
    finite = all(math.isfinite(r[k]) for r in by.values() for k in ['median_diff_us', 'ci95_lo_us', 'ci95_hi_us'])
    valid = finite and null['ci95_lo_us'] <= 0 <= null['ci95_hi_us']
    valid = valid and abs(by['positive_hammer_plus_500ns']['median_diff_us'] - observed['median_diff_us'] - .5) <= .15
    valid = valid and abs(by['positive_hammer_plus_1000ns']['median_diff_us'] - observed['median_diff_us'] - 1) <= .15
    if not valid:
        return 'UNDECIDED'
    if observed['ci95_hi_us'] < 1:
        return 'MET'
    return 'UNDECIDED' if observed['ci95_lo_us'] < 1 else 'NOT MET'


def analyze():
    ledger = json.loads((DATA / 'checksums-public.json').read_text())
    paths = json.loads((DATA / 'publication-paths.json').read_text())
    assert len(ledger) == 137 and set(ledger) == set(paths)
    for name, digest in ledger.items():
        expected = '../h100-posthoc3-exploratory/' + name[len('exploratory/'):] if name.startswith('exploratory/') else name
        assert paths[name] == expected
        assert hashlib.sha256((DATA / expected).read_bytes()).hexdigest() == digest, name
    original = json.loads((DATA / 'checksums-captured.json').read_text())
    assert set(original) - set(ledger) == {'private-profile/identity.nsys-rep', 'private-profile/identity.sqlite'}
    assert all(original[k] == v for k, v in ledger.items())
    e = DATA / 'evidence'
    def read(name):
        return json.loads((e / name).read_text())
    a = read('results_lt_a.json')
    mem = read('results_lt_a_memcheck.json')
    lat = read('results_lt_latency.json')
    host = read('results_lt_host.json')
    inc = read('results_lt_incumbent.json')
    profile = read('results_lt_identity_profile.json')
    for record in (a, mem, lat, host, inc, profile):
        assert record['complete'] is True and record['device'] == a['device']
        assert record['final_stats']['plans_created'] == record['final_stats']['distinct_keys_requested']
    for name in ['lt_a.exit', 'memcheck.exit', 'latency.exit', 'host.exit', 'incumbent.exit', 'identity-profile.exit']:
        assert (e / name).read_text().strip() == '0', name
    fixtures = a['correctness']['rows']
    assert len(fixtures) == 26 and all(r['correct'] and r['status'] == 'OK' for r in fixtures)
    assert len({r['fixture'] for r in fixtures}) == 13
    assert all({r['misaligned'] for r in fixtures if r['fixture'] == f} == {False, True} for f in {r['fixture'] for r in fixtures})
    assert a['identity']['a3_plans_equal_keys']
    assert 'ERROR SUMMARY: 0 errors' in (e / 'lt_a_memcheck.log').read_text()
    for shape in ['P1', 'D1', 'D2']:
        assert f'shape {shape} ' in (e / 'lt_a.log').read_text()
    identities = {r['shape']: r for r in a['identity']['rows']}
    assert set(identities) == {'P1', 'D1', 'D2'}
    for r in identities.values():
        assert all(r[k] for k in ['bitwise_equal', 'algo_equal', 'kernel_sequence_equal'])
        assert r['algo_hammer'] == r['algo_direct']
    reference = {r['shape']: r['algo_hammer'] for r in profile['identity']['rows']}
    for record in (lat, host, inc):
        assert len(record['timing_identity']) == 3
        for r in record['timing_identity']:
            assert r['algo_equal'] and r['algo_hammer'] == r['algo_direct'] == reference[r['shape']] == identities[r['shape']]['algo_hammer']
    traces = list(csv.DictReader((e / 'identity-kernels.csv').open()))
    for shape in identities:
        def arm(name):
            return [{k: v for k, v in r.items() if k not in {'label', 'start', 'end'}} for r in traces if r['label'] == f'identity/{shape}/{name}']
        assert arm('hammer') and arm('hammer') == arm('direct')
        assert len(arm('hammer')) == identities[shape]['kernels_hammer']
    assert a['capture']['graph_replay_bitwise_equal_to_eager'] and a['capture']['two_streams_bitwise_equal_to_serial']
    assert a['capture']['plans_created_during_capture'] == 0
    p1 = [r for r in lat['latency'] if r['shape'] == 'P1']
    assert {r['batch'] for r in p1} == {0, 1, 2}
    assert {(r['shape'], r['batch']) for r in host['host']} == {(s, b) for s in ['D1', 'D2'] for b in range(3)}
    for r in host['host']:
        assert len(r['comparisons']) == 4
        assert all(x['groups_used'] + x['groups_void'] == 600 for x in r['comparisons'])
    incrows = inc['incumbent']['rows']
    assert {(r['shape'], r['batch']) for r in incrows} == {(s, b) for s in ['P1', 'D1', 'D2'] for b in range(3)}
    timing_a6 = all(r['hammer_p90_us'] < r['incumbent_p10_us'] and r['incumbent_correct_vs_relu_reference'] for r in incrows)
    gemm = read('results_gemm.json')['results']
    tiles = []
    for shape in sorted({(r['m'], r['n'], r['k']) for r in gemm}):
        rows = [r for r in gemm if (r['m'], r['n'], r['k']) == shape]
        small = next(r for r in rows if r['system'] == 'hammer_v2_t64x128')
        large = next(r for r in rows if r['system'] == 'hammer_v2_t128x128')
        assert small['correct'] and large['correct']
        tiles.append({'shape': list(shape), 't64_ms': small['median_ms'], 't128_ms': large['median_ms'], 'ratio': small['median_ms'] / large['median_ms']})
    predicted = next(r for r in tiles if r['shape'] == [1024, 1024, 1024])
    return {'freeze_commit': (e / 'freeze-commit.txt').read_text().strip(), 'criteria': {
        'A1': 'MET', 'A2': 'MET', 'A3': 'MET',
        'A4': 'MET' if all(.97 <= r['ratio'] <= 1.05 for r in p1) else 'AUDIT OR FAILURE',
        'A5': 'NOT MET' if any(host_verdict(r) == 'NOT MET' for r in host['host']) else ('MET' if all(host_verdict(r) == 'MET' for r in host['host']) else 'UNDECIDED'),
        'A6': 'UNDECIDED: TIMING CONDITION MET; NUMERICAL ERROR MAGNITUDE NOT CAPTURED' if timing_a6 else 'NOT MET',
        'A7': 'MET', 'A8': 'UNDECIDED: GPU UNSUPPORTED PATH NOT EXERCISED'},
        'prefill_batches': p1, 'host_batches': host['host'], 'incumbent_batches': incrows,
        'tile_comparisons': tiles, 'tile_1024_prediction_met': .60 <= predicted['ratio'] <= .85,
        'gemm_failures': [r for r in gemm if not r['correct']]}


if __name__ == '__main__':
    result = analyze()
    target = DATA / 'criteria-results.json'
    if '--write' in sys.argv:
        target.write_text(json.dumps(result, indent=2) + '\n')
    else:
        assert json.loads(target.read_text()) == result, 'derived criterion report differs from verified raw data'
    print('PASS: 137 capture hashes, recorded identities, control-aware decisions and derived report')
