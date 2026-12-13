#!/usr/bin/env python3
"""Summarize all runs; reproduce the frozen tables, never choose or pool runs."""
import importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
out=Path(sys.argv[1]).resolve();source=out/'source/117_collect_results.py'
spec=importlib.util.spec_from_file_location('frozen',source);frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
a=json.loads((out/'results_lt_a.json').read_text());status=json.loads((out/'stage-status.json').read_text())
assert status['complete'] and status['runs_planned']==5
expected={r['shape']:r['algo_hammer'] for r in a['identity']['rows']}
summary={'run_conditions':status,'phase_a_algorithms':a['identity']['rows'],'runs':[],'original_verdicts_unchanged':True,'A5_scope':'post-hoc revised protocol only; original registered A5 remains UNDECIDED'}
for n in range(1,6):
 path=out/f'results_lt_b_run{n}.json';clocks=out/f'clocks_run{n}.csv';table=out/f'lt_verdicts_run{n}.md'
 b=json.loads(path.read_text());assert b['complete'] and 'capture' in b
 assert {r['shape']:r['algo_hammer'] for r in b['identity']['rows']}==expected
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/'table.md';subprocess.run([sys.executable,str(source),'--lt',str(out/'results_lt_a.json'),'--lt-timing',str(path),'--clocks',str(clocks),'--out',str(p)],check=True,capture_output=True)
  assert p.read_bytes()==table.read_bytes(),'frozen table mismatch'
 clk=frozen.lt_parse_clocks(str(clocks));verdicts=frozen.lt_evaluate(a,b,clk)
 windows=[]
 for phase,rows in [('latency',b['latency']),('host',b['host']),('incumbent',b['incumbent']['rows'])]:
  for row in rows:
   values=[v for t,v in clk if row['unix_start_us']<=t<=row['unix_end_us']]
   drift=(max(values)-min(values))/max(values) if len(values)>=2 else None
   item={'phase':phase,'shape':row['shape'],'batch':row['batch'],'samples':len(values),'min_mhz':min(values) if values else None,'max_mhz':max(values) if values else None,'variation_fraction':drift,'exceeds_five_percent':None if drift is None else drift>0.05,'excess_over_five_percentage_points':None if drift is None else max(0.0,(drift-0.05)*100),'criterion':('A4' if row['shape']=='P1' else 'context only') if phase=='latency' else ('A5' if phase=='host' else 'A6')}
   if phase=='host':item['groups']=[{k:x[k] for k in ['label','groups_used','groups_void']} for x in row['comparisons']]
   windows.append(item)
 summary['runs'].append({'run':n,'verdicts':verdicts,'algorithms_equal_to_phase_a':True,'workspace_race_exercised':b['capture']['two_stream_workspace_exercised'],'windows':windows})
(out/'all-runs-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Stable-clock follow-up: all runs, no selection or pooling','',
       'The archived frozen evaluator was reproduced without changing its thresholds. Original historical verdicts remain unchanged. A5 below is the post-hoc revised protocol, never the original registered A5.','',
       '| run | A4 | revised A5 | A6 | workspace race exercised |','|---|---|---|---|---|']
for r in summary['runs']:lines.append('| %d | %s | %s | %s | %s |'%(r['run'],*[r['verdicts'][k][0] for k in ['A4','A5','A6']],r['workspace_race_exercised']))
lines+=['','Each unedited `lt_verdicts_runN.md`, timing JSON and UTC `clocks_runN.csv` is retained. `all-runs-summary.json` lists every window’s sample count, min/max clock, fractional variation and every comparison’s void/used group count; no batch was removed.','',
'## Lock conditions','',f"Persistence enable exit: {status['persistence_enable_exit']}; graphics lock exit: {status['graphics_lock_exit']}. The exact commands and their output/refusal are retained. Memory clocks were not changed. Five full processes used 1600 repetitions and 600 host groups; the increased repetitions lengthen clock-sampling windows, not loosen a rule.",'',
'## Requested supplementary items','',
'(a) Workspace flags are reported for every process. A false flag means the chosen D1 algorithm required zero workspace; output concurrency checks are not GPU evidence for workspace-race safety. No algorithm was forced to exercise a workspace.',
'(b) Controlled first-call timing, cold-L2 P1 and torch_bf16 context arm were not implemented or run. Existing first-dispatch diagnostics exclude completion and are not controlled first-call comparisons.',
'(c) The nine remat help/tie/lose GPU plans remain unimplemented. CPU cost-model/held-out checks and mutations passed in preflight, but they are not GPU results. No remat measurement or registered-prediction verdict is invented.',
'(d) The separate runtime/driver graph-query probe runs only after this timing record is committed; its exact output is appended to this directory. The published harness already uses the driver-query adapter.','',
'Profiling is a later stage in the same pod and a separate `h100-nsight/` directory. No number from this session has been put into the book.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:15]))
