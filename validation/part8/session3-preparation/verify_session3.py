#!/usr/bin/env python3
"""Validate raw integrity and distinguish numerical sensitivity from API-only failure."""
import copy,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'validation/part8/results/h100-session3'
def control_is_sensitive(x,production):
 c=x['capture_p1']
 assert x['exploratory_workspace_control'] is True
 assert x['stopped'] and not x['complete']
 assert c['warm_calls_ok'] and c['captured_calls_ok'] and c['capture_ended_ok']
 assert c['graph_replay_bitwise_equal_to_eager'] and c['two_stream_calls_ok']
 assert c['two_stream_workspace_exercised'] and c['two_stream_workspace_bytes_needed']>0
 assert c['two_stream_mismatched_elements']>0 and not c['two_streams_bitwise_equal_to_serial']
 assert {r['shape']:r['algo_hammer'] for r in x['identity']['rows']}=={r['shape']:r['algo_hammer'] for r in production['identity']['rows']}
 for r in x['identity']['rows']:assert all(r[k] for k in ['bitwise_equal','algo_equal','kernel_sequence_equal','captures_ok'])
def verify():
 ledger=json.loads((DATA/'checksums-public.json').read_text());assert len(ledger)==99
 for n,h in ledger.items():
  assert not Path(n).is_absolute() and '..' not in Path(n).parts
  assert hashlib.sha256((DATA/n).read_bytes()).hexdigest()==h,n
 a=json.loads((DATA/'race-p1/results.json').read_text())
 for filename in ['results.json','memcheck.json']:
  x=json.loads((DATA/'race-p1'/filename).read_text());assert x['complete'] and not x.get('stopped')
  assert x['correctness']['failed']==x['correctness']['fixtures_error']==0
  c=x['capture_p1'];assert c['two_stream_workspace_bytes_needed']==4 and c['two_stream_workspace_exercised']
  assert c['two_stream_mismatched_elements']==0 and c['two_streams_bitwise_equal_to_serial']
  assert x['capture']['two_stream_workspace_bytes_needed']==0 and not x['capture']['two_stream_workspace_exercised']
  assert not any(k in x for k in ['latency','host','incumbent'])
 assert 'ERROR SUMMARY: 0 errors' in (DATA/'race-p1/memcheck.log').read_text()
 status=json.loads((DATA/'stage-status.json').read_text());assert status['complete'] and len(status['control_runs'])==10
 for i in range(1,11):
  x=json.loads((DATA/f'exploratory/control-run{i}.json').read_text());control_is_sensitive(x,a)
  assert (DATA/f'exploratory/control-run{i}.exit').read_text().strip()=='1'
  assert not any(k in x for k in ['latency','host','incumbent'])
 assert status['graphics_lock_exit']==4 and (DATA/'preflight/lock.exit').read_text().strip()=='4'
 for variant in ['production','profile','control']:assert (DATA/f'preflight/build-{variant}.exit').read_text().strip()=='0'
 assert json.loads((DATA/'lifecycle.json').read_text())['status']=='EXITED'
 # A numerical pass, an API-only error or a changed algorithm must not masquerade as sensitivity.
 original=json.loads((DATA/'exploratory/control-run1.json').read_text())
 for field,value in [('two_stream_mismatched_elements',0),('two_stream_calls_ok',False),('graph_replay_bitwise_equal_to_eager',False)]:
  mutant=copy.deepcopy(original);mutant['capture_p1'][field]=value
  try:control_is_sensitive(mutant,a)
  except AssertionError:pass
  else:raise AssertionError('false sensitivity accepted: '+field)
 print('PASS: 99 capture hashes, production/memcheck, all 10 sensitive controls, three false-sensitivity regressions and stopped lifecycle')
if __name__=='__main__':verify()
