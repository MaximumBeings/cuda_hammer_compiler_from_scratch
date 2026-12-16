#!/usr/bin/env python3
"""Unprofiled descriptive arms first. No package installs or repairs during GPU time."""
from pathlib import Path
import datetime,json,os,re,shutil,subprocess,sys,time
from preflight import should_smoke
repo=Path(sys.argv[1]).resolve();base=repo.parent;prep=repo/'validation/part8/session4-preparation';code=repo/'docs/part8/code';out=repo/'validation/part8/results/h100-session4';out.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,CUDA_MODULE_LOADING='EAGER');env.pop('HAMMER_PROFILE_RANGES',None)
core=min(os.sched_getaffinity(0));status={'source_commit':(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() if shutil.which('git') else (base/'source-commit.txt').read_text().strip()),'provider':'Modal (explicit user steering)','budget_usd':10,'lifetime_limit_seconds':2700,'cpu_limit':4,'memory_limit_mib':16384,'stages':{},'remat':'DEFERRED before data; no emitted GPU plans or ratios','firstcall_and_coldl2_descriptive':True}
def run(label,args,required=True,clean=False,timeout=600):
 p=out/label;p.parent.mkdir(parents=True,exist_ok=True);args=list(map(str,args))
 with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'label':label,'argv':args,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scrubbed':clean})+'\n')
 e={'PATH':env['PATH'],'HOME':'/tmp','LD_LIBRARY_PATH':env.get('LD_LIBRARY_PATH',''),'CUDA_MODULE_LOADING':'EAGER'} if clean else env
 try:
  with p.with_suffix('.log').open('w') as f:r=subprocess.run(args,cwd=repo,env=e,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
  result=r.returncode
 except subprocess.TimeoutExpired:result=124
 p.with_suffix('.exit').write_text(str(result)+'\n');status['stages'][label]=result
 if required and result:raise RuntimeError(label+' exit '+str(result))
 return result

def clock_load(label):
 p=out/'preflight';log=(p/(label+'-clocks.csv')).open('w');err=(p/(label+'-clocks.stderr')).open('w')
 proc=subprocess.Popen(['nvidia-smi','-lms','100','--query-gpu=timestamp,clocks.sm','--format=csv,noheader,nounits'],env=dict(env,TZ='UTC'),stdout=log,stderr=err)
 try:run('preflight/'+label,[base/'warm_and_query'])
 finally:proc.terminate();proc.wait();log.close();err.close()
 rows=(p/(label+'-clocks.csv')).read_text().splitlines();values=[]
 for row in rows:
  try:values.append(int(row.rsplit(',',1)[1].strip()))
  except (ValueError,IndexError):pass
 rc=run('preflight/'+label+'-performance',['nvidia-smi','-q','-d','PERFORMANCE'],False)
 performance=(p/(label+'-performance.log')).read_text().lower()
 throttle=any(('thermal' in x or 'power cap' in x) and re.search(r':\s*active\b',x) for x in performance.splitlines())
 good=rc==0 and len(values)>=300 and set(values)=={1350} and not throttle
 status[label]={'samples':len(values),'clocks':sorted(set(values)),'throttle_active':throttle,'constant_at_requested_clock':good}
 return good
try:
 run('preflight/id',['id']);run('preflight/nvidia-smi-q',['nvidia-smi','-q'])
 hardware=(out/'preflight/nvidia-smi-q.log').read_text();assert 'H100' in hardware and 'H200' not in hardware,'wrong GPU class; stop without retry'
 run('preflight/environment',['bash','-lc','nvcc --version; cat /etc/os-release; lscpu'])
 run('preflight/profiling-param',['bash','-lc','grep -i profil /proc/driver/nvidia/params'],False)
 run('preflight/persistence-before',['nvidia-smi','--query-gpu=persistence_mode','--format=csv,noheader'])
 run('preflight/persistence-enable',['nvidia-smi','-pm','1'],False)
 run('preflight/supported-clocks',['nvidia-smi','-q','-d','SUPPORTED_CLOCKS'],False)
 lock=run('preflight/lock',['nvidia-smi','-lgc','1350,1350'],False);status['graphics_lock_exit']=lock
 gen=base/'gen';gen.mkdir(exist_ok=True)
 run('preflight/gemm-codegen-build',['g++','-std=c++17','-O2',code/'114_hammer_gemm_codegen.cc','-o',base/'gemm_codegen'])
 run('preflight/gemm-codegen',[base/'gemm_codegen','--out',gen])
 flags=['nvcc','-std=c++17','-O3','-arch=sm_90','-Xptxas','-v','-I'+str(code),'-I'+str(gen),'-I'+str(prep)]
 run('preflight/build-arms',flags+[prep/'projection_arms.cu','-lcublasLt','-ldl','-o',base/'session4-arms'])
 run('preflight/build-original',flags+[code/'125_bench_lt_projection.cu','-lcublasLt','-ldl','-o',base/'bench_lt'])
 run('preflight/build-helper',flags+[repo/'validation/part8/followup-2026-12-12/warm_and_query.cu','-lcublasLt','-ldl','-o',base/'warm_and_query'])
 run('preflight/build-smoke',flags+[repo/'validation/part8/session3-preparation/trivial_kernel.cu','-o',base/'trivial_kernel'])
 run('preflight/build-reference',['g++','-std=c++17','-O3','-I'+str(code),'-I'+str(prep),prep/'fixture_tool.cpp','-o',base/'fixture-tool'])
 clock_ok=clock_load('warmup-60s') if lock==0 else False
 for tool in ['ncu','nsys']:
  if shutil.which(tool):run('preflight/'+tool+'-version',[tool,'--version'],False)
 if should_smoke(shutil.which('ncu')):
  rc=run('preflight/ncu-smoke',['ncu','--section','SpeedOfLight',base/'trivial_kernel'],False,True,120)
  text=(out/'preflight/ncu-smoke.log').read_text();status['ncu_smoke_exit']=rc;status['ncu_permission_refused']='ERR_NVGPUCTRPERM' in text
  status['ncu_smoke_passed']=rc==0 and not status['ncu_permission_refused'] and ('Speed Of Light' in text or 'SM Frequency' in text or 'Duration' in text)
 else:status['ncu_smoke_passed']=False;status['ncu_skipped']='ncu executable absent; no installation during GPU time'
 # Smoke may change clocks: revalidate, never retry the one lock command.
 if clock_ok:clock_ok=clock_load('post-smoke-warmup-60s')
 status['clock_validation_passed']=clock_ok
 run('baseline/phase-a',[base/'bench_lt','--phases','correctness,identity,capture','--cpu',core,'--json',out/'baseline/results.json'])
 a=json.loads((out/'baseline/results.json').read_text());assert a['complete'] and not a.get('stopped')
 for shape in ['P1','D1','D2']:
  run('firstcall/'+shape,[base/'session4-arms','--arm','firstcall','--shape',shape,'--json',out/('firstcall/'+shape+'.json')],False)
 run('coldl2/P1',[base/'session4-arms','--arm','coldl2','--shape','P1','--reps','100','--json',out/'coldl2/P1.json'],False)
 if shutil.which('compute-sanitizer'):
  run('coldl2/memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',base/'session4-arms','--arm','coldl2','--shape','P1','--reps','2','--json',out/'coldl2/memcheck.json'],False)
 has_torch=run('torch_bf16/availability',['python3','-c','import torch;print(torch.__version__)'],False)==0
 if has_torch:
  for shape in ['P1','D1','D2']:
   run('torch_bf16/native-'+shape,[base/'session4-arms','--arm','context','--shape',shape,'--reps','100','--json',out/('torch_bf16/native-'+shape+'.json')],False)
   run('torch_bf16/torch-'+shape,['python3',prep/'torch_context.py','--tool',base/'fixture-tool','--shape',shape,'--reps','100','--scratch',base/'private-fixtures','--out',out/('torch_bf16/torch-'+shape+'.json')],False)
 else:status['torch_skipped']='PyTorch not in image; no GPU-time installation'
 if clock_ok:
  log=(out/'lockedclock');log.mkdir(exist_ok=True);csv=(log/'clocks.csv').open('w');err=(log/'clocks.stderr').open('w')
  proc=subprocess.Popen(['nvidia-smi','-lms','100','--query-gpu=timestamp,clocks.sm','--format=csv,noheader,nounits'],env=dict(env,TZ='UTC'),stdout=csv,stderr=err)
  try:rc=run('lockedclock/phase-b',[base/'bench_lt','--phases','latency','--cpu',core,'--reps','1600','--json',log/'results.json'],False)
  finally:proc.terminate();proc.wait();csv.close();err.close()
  if rc==0:run('lockedclock/frozen-evaluator',['python3',code/'117_collect_results.py','--lt',out/'baseline/results.json','--lt-timing',log/'results.json','--clocks',log/'clocks.csv','--out',log/'verdicts.md'],False)
 else:status['locked_A4']='SKIPPED: one lock refused or constant-clock validation failed; no unlocked repeat'
 status['unprofiled_complete']=True
except Exception as e:
 status['unprofiled_complete']=False;status['error']=str(e)
finally:
 if status.get('graphics_lock_exit')==0:run('preflight/reset-after-unprofiled',['nvidia-smi','-rgc'],False)
 run('preflight/state-after',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
 prior=(out/'preflight/persistence-before.log').read_text() if (out/'preflight/persistence-before.log').exists() else ''
 if 'Disabled' in prior:run('preflight/persistence-restore',['nvidia-smi','-pm','0'],False)
 shutil.copytree(code,out/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
 status['finished_unprofiled_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(out/'stage-status.json').write_text(json.dumps(status,indent=2)+'\n')
 if status.get('unprofiled_complete'):(base/'session4-unprofiled-ready').write_text('ready\n')
