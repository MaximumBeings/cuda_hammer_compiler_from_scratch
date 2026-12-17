#!/usr/bin/env python3
"""Precommitted staged run. No package installs, code repairs, clock locks or timing retries."""
import csv,datetime,hashlib,json,os,pathlib,shutil,subprocess,sys,time
phase=sys.argv[1];repo=pathlib.Path(sys.argv[2]).resolve();base=repo.parent;prep=repo/'validation/part8/remat-preparation';helpers=repo/'validation/part8/remat-gpu-preparation';code=repo/'docs/part8/code';root=repo/'validation/part8/results/h100-remat';root.mkdir(parents=True,exist_ok=True)
env={'PATH':os.environ['PATH'],'HOME':'/tmp','TZ':'UTC','CUDA_MODULE_LOADING':'EAGER','LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH','')}
if 'CUDA_VISIBLE_DEVICES' in os.environ:env['CUDA_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES']
status={'phase':phase,'source_commit':(base/'source-commit.txt').read_text().strip(),'scrubbed_environment_keys':sorted(env),'clock_lock_attempted':False,'commands':{},'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
def run(label,args,required=True,timeout=600):
 p=root/label;p.parent.mkdir(parents=True,exist_ok=True);argv=list(map(str,args))
 with (root/('profile-commands.jsonl' if phase=='profile' else 'commands.jsonl')).open('a') as f:f.write(json.dumps({'label':label,'argv':argv,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scrubbed':True})+'\n')
 try:
  with p.with_suffix('.log').open('w') as f:r=subprocess.run(argv,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
  rc=r.returncode
 except subprocess.TimeoutExpired:rc=124
 p.with_suffix('.exit').write_text(str(rc)+'\n');status['commands'][label]=rc
 if rc and required:raise RuntimeError(label+' exit '+str(rc))
 return rc
logger=None;log=None;err=None
try:
 if phase=='unprofiled':
  run('preflight/id',['id']);run('preflight/nvidia-smi-q',['nvidia-smi','-q']);assert 'H100' in (root/'preflight/nvidia-smi-q.log').read_text() and 'H200' not in (root/'preflight/nvidia-smi-q.log').read_text()
  run('preflight/versions',['bash','-c','nvcc --version; cat /etc/os-release; lscpu'])
  run('preflight/persistence-before',['nvidia-smi','--query-gpu=persistence_mode','--format=csv,noheader'])
  run('preflight/query-fields',['nvidia-smi','--help-query-gpu'])
  fields=(root/'preflight/query-fields.log').read_text();reason='clocks_event_reasons.active' if 'clocks_event_reasons.active' in fields else 'clocks_throttle_reasons.active'
  query='timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,'+reason;status['clock_query']=query;status['clock_timezone']='UTC via TZ=UTC'
  run('preflight/logger-smoke',['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'])
  row=next(csv.reader((root/'preflight/logger-smoke.log').read_text().splitlines()));assert len(row)==6
  for value in row[1:5]:float(value)
  int(row[5].strip(),16)
  log=(root/'clocks.csv').open('w');err=(root/'clocks.stderr').open('w');logger=subprocess.Popen(['nvidia-smi','-lms','100','--query-gpu='+query,'--format=csv,noheader,nounits'],env=env,stdout=log,stderr=err)
  time.sleep(1);assert logger.poll() is None and len((root/'clocks.csv').read_text().splitlines())>=3,'mandatory logger unavailable'
  status['logger_started']=True
  gen=base/'generated';legacy=base/'legacy';gen.mkdir(exist_ok=True);legacy.mkdir(exist_ok=True)
  run('build/legacy-generator',['g++','-std=c++17','-O1','-I'+str(code),code/'110_hammer_bench_codegen.cc','-o',base/'legacy-generator'])
  run('build/legacy-plans',[base/'legacy-generator','--out',legacy,'--v1-sizes','256,259,4096,4099'])
  run('build/remat-generator',['g++','-std=c++17','-O1','-I'+str(code),prep/'generator.cc','-o',base/'remat-generator'])
  run('build/remat-plans',['python3',prep/'build_registry.py','--generator',base/'remat-generator','--out',gen])
  run('build/hand-plans',['python3',prep/'build_hand_registry.py','--out',gen])
  hashes={}
  for policy in ['auto','force','never']:
   for w in ['help','tie','lose']:
    rel=pathlib.Path(policy)/('hammer_remat_'+w+'_selected.cuh');blob=(gen/rel).read_bytes();assert blob==(prep/'generated'/rel).read_bytes(),str(rel);hashes[str(rel)]=hashlib.sha256(blob).hexdigest()
  (root/'header-hashes.json').write_text(json.dumps({'all_nine_match_committed':True,'sha256':hashes},indent=2)+'\n')
  flags=['nvcc','-std=c++17','-O3','-arch=sm_90','-Xptxas','-v','-I'+str(code),'-I'+str(prep),'-I'+str(gen),'-I'+str(legacy)]
  run('build/harness',flags+[prep/'bench_remat.cu','-o',base/'bench-remat'])
  run('build/profile-helper',flags+[helpers/'profile_help.cu','-o',base/'profile-help'])
  run('build/trivial',flags+[repo/'validation/part8/session3-preparation/trivial_kernel.cu','-o',base/'trivial'])
  assert logger.poll() is None,'mandatory logger stopped before timing'
  run('primary',[base/'bench-remat','--json',root/'remat-pairs.json','--reps','100','--warmup','10'])
  primary=json.loads((root/'remat-pairs.json').read_text());assert primary['complete'] and primary['generated_complete'] and primary['hands']=='not requested' and len(primary['pairs'])==3
  assert logger.poll() is None,'mandatory logger failed during primary'
  for pair in primary['pairs']:assert pair['system']=='hammer' and len(pair['abba_ratios'])==50 and len(pair['recompute_us'])==100 and len(pair['materialise_us'])==100
  payload={'n':primary['n'],'ratios':{p['workload']:p['ratio_recompute_over_materialise'] for p in primary['pairs']}}
  (root/'evaluator-input.json').write_text(json.dumps(payload,indent=2)+'\n');run('evaluator',['python3',prep/'evaluate_ratios.py',root/'evaluator-input.json'])
  digest=hashlib.sha256((root/'remat-pairs.json').read_bytes()).hexdigest();(base/'primary-ready').write_text(digest+'\n')
  # The orchestrator retrieves and verifies primary bytes before acknowledging hand execution.
  stop=time.monotonic()+180
  while not (base/'primary-retrieved').exists():
   if logger.poll() is not None or time.monotonic()>stop:raise RuntimeError('primary retrieval acknowledgement or mandatory logger failed')
   time.sleep(1)
  assert (base/'primary-retrieved').read_text().strip()==digest
  status['primary_copied_off_before_hands']=True
  rc=run('hands',[base/'bench-remat','--json',root/'remat-pairs-hands.json','--reps','100','--warmup','10','--hands'],False)
  h=json.loads((root/'remat-pairs-hands.json').read_text());assert h['generated_complete'],'generated failure in descriptive process; stop'
  if rc:assert h['hands']=='failed','unknown hand process failure; stop'
  status['hands_status']=h['hands'];assert logger.poll() is None,'mandatory logger failed during hand timing'
  time.sleep(.3);logger.terminate();logger.wait();logger=None;log.close();err.close();log=None;err=None
  run('derive-drift',['python3',helpers/'derive_drift.py',root]);drift=json.loads((root/'drift.json').read_text());assert not drift['invalid_clock_rows'] and all(r['clock_samples'] for r in drift['rows']),'mandatory clock coverage incomplete'
  status['complete']=True
 elif phase=='profile':
  receipt=base/'unprofiled-committed.txt';assert receipt.exists(),'raw unprofiled data must be pushed before any profiler'
  status['unprofiled_evidence_commit']=receipt.read_text().strip()
  if not shutil.which('ncu',path=env['PATH']):raise RuntimeError('ncu absent; no install or retry')
  run('ncu/version',['ncu','--version'])
  rc=run('ncu/smoke',['ncu','--clock-control','none','--section','SpeedOfLight',base/'trivial'],False,120)
  text=(root/'ncu/smoke.log').read_text();status['smoke_exit']=rc;status['counter_permission_refused']='ERR_NVGPUCTRPERM' in text
  if rc:raise RuntimeError('single counter smoke failed; stop profiling')
  assert 'Duration' in text or 'Speed Of Light' in text,'smoke has no metric evidence'
  for policy,namespace,kernel in [('force','remat_help_auto','s'),('never','remat_help_never','t')]:
   regex='regex:.*'+namespace+'::k_remat_help_selected_'+kernel+'_lane4.*'
   run('ncu/help-'+policy,['ncu','--clock-control','none','--metrics','dram__bytes_read.sum,dram__bytes_write.sum','--kernel-name-base','demangled','--kernel-name',regex,'--launch-count','1','--csv',base/'profile-help','--policy',policy],True,240)
  status['complete']=True
 else:raise RuntimeError('unknown phase')
except Exception as e:
 status['complete']=False;status['error']=str(e)
finally:
 if logger is not None:logger.terminate();logger.wait()
 if log is not None:log.close()
 if err is not None:err.close()
 run(('ncu/' if phase=='profile' else 'preflight/')+'state-after',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
 status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(root/('profile-stage-status.json' if phase=='profile' else 'stage-status.json')).write_text(json.dumps(status,indent=2)+'\n')
 if phase=='unprofiled':
  shutil.copytree(gen,root/'generated-source',dirs_exist_ok=True) if 'gen' in globals() and gen.exists() else None
  (base/'unprofiled-ready').write_text('ready\n')
 else:(base/'profile-ready').write_text('ready\n')
raise SystemExit(0 if status.get('complete') else 1)
