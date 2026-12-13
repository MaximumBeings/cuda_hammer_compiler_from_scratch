#!/usr/bin/env python3
"""Check captured integrity and reproduce every frozen timing verdict."""
import csv,hashlib,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'validation/part8/results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,count in [('h100-posthoc3-stableclock',108),('h100-nsight',168)]:
 p=DATA/name;ledger=json.loads((p/'checksums-public.json').read_text());assert len(ledger)==count
 for key,value in ledger.items():
  assert not Path(key).is_absolute() and '..' not in Path(key).parts
  assert digest(p/key)==value,key
 assert not any(x.suffix in {'.sqlite','.nsys-rep','.ncu-rep'} for x in p.rglob('*'))
s=DATA/'h100-posthoc3-stableclock';n=DATA/'h100-nsight'
for key,value in json.loads((s/'checksums-stage1.json').read_text()).items():assert digest(s/('safe-scan-stage1.json' if key=='safe-scan.json' else key))==value
for run in range(1,6):
 with tempfile.TemporaryDirectory() as t:
  out=Path(t)/'verdict.md'
  subprocess.run([sys.executable,str(s/'source/117_collect_results.py'),'--lt',str(s/'results_lt_a.json'),'--lt-timing',str(s/f'results_lt_b_run{run}.json'),'--clocks',str(s/f'clocks_run{run}.csv'),'--out',str(out)],check=True,capture_output=True)
  assert out.read_bytes()==(s/f'lt_verdicts_run{run}.md').read_bytes()
status=json.loads((n/'stage-status.json').read_text());assert status['counter_access_refused'] and status['ncu_stopped_after']=='fused_diamond'
assert 'ERR_NVGPUCTRPERM' in (n/'fused_diamond-ncu.txt').read_text()
assert (n/'fused_diamond-ncu.exit').read_text().strip()=='1'
spec=importlib.util.spec_from_file_location('derive',Path(__file__).with_name('derive_nsys.py'));d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
for label in ['nsys_diamond','nsys_chain8','nsys_lt_identity']:
 assert (n/(label+'-capture.exit')).read_text().strip()=='0'
 if label=='nsys_lt_identity':continue
 with (n/(label+'_kernel_trace.csv')).open() as f:kernels=list(csv.DictReader(f))
 for k in kernels:
  for key in ['start','end']:k[key]=int(k[key])
 rows=json.loads((n/(label+'-application.json')).read_text())
 if isinstance(rows,dict):rows=rows['results']
 assigned,reports=d.attribute(kernels,rows)
 assert reports==json.loads((n/(label+'_derived.json')).read_text())['plans']
 with (n/(label+'_timed_plan_kernels.csv')).open() as f:assert len(list(csv.DictReader(f)))==len(assigned)
print('PASS: 276 capture hashes, original 103-file record, all five frozen tables, timeline attribution and honest counter refusal')
