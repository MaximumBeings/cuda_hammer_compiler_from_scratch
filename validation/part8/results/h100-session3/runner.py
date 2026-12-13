#!/usr/bin/env python3
"""Short fallback: no timing reruns, no workload profiling, all control outcomes retained."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
repo=Path(sys.argv[1]).resolve();base=repo.parent;src=repo/'docs/part8/code';prep=repo/'validation/part8/session3-preparation'
out=repo/'validation/part8/results/h100-session3'
for name in ['preflight','race-p1','lockedclock','remat','ncu','exploratory']:(out/name).mkdir(parents=True,exist_ok=True)
env=dict(os.environ,CUDA_MODULE_LOADING='EAGER');env.pop('HAMMER_PROFILE_RANGES',None)
core=min(os.sched_getaffinity(0));status={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'mode':'permission-free fallback; no provider-documented accessible clock/counter host','budget_usd':10,'max_minutes':60,'control_runs':[]}
def run(label,args,check=True,clean=False):
 args=list(map(str,args));p=out/label;p.parent.mkdir(parents=True,exist_ok=True)
 with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'label':label,'argv':args,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'scrubbed_environment':clean})+'\n')
 with p.with_suffix('.log').open('w') as f:r=subprocess.run(args,cwd=repo,env=({'PATH':env['PATH'],'HOME':'/tmp','LD_LIBRARY_PATH':env.get('LD_LIBRARY_PATH',''),'CUDA_MODULE_LOADING':'EAGER'} if clean else env),stdout=f,stderr=subprocess.STDOUT,timeout=600)
 p.with_suffix('.exit').write_text(str(r.returncode)+'\n')
 if check and r.returncode:raise RuntimeError(label+' exit '+str(r.returncode))
 return r.returncode
try:
 run('preflight/id',['id']);run('preflight/nvidia-smi-q',['nvidia-smi','-q'])
 run('preflight/profiling-param',['bash','-lc',"grep -i profil /proc/driver/nvidia/params"],False)
 run('preflight/environment',['bash','-lc','nvcc --version; cat /etc/os-release; lscpu'])
 run('preflight/persistence-before',['nvidia-smi','--query-gpu=persistence_mode','--format=csv,noheader'])
 run('preflight/persistence-enable',['nvidia-smi','-pm','1'],False)
 run('preflight/supported-clocks',['nvidia-smi','-q','-d','SUPPORTED_CLOCKS'])
 status['graphics_lock_exit']=run('preflight/lock',['nvidia-smi','-lgc','1350,1350'],False)
 status['locked_A4']='SKIPPED: no eligible documented provider; fallback runs no timing phases, never repeats unlocked runs'
 status['remat']='DEFERRED: nine GPU plans not implemented'
 for tool in ['ncu','nsys']:
  if shutil.which(tool):run('preflight/'+tool+'-version',[tool,'--version'],False)
 flags=['nvcc','-std=c++17','-O3','-arch=sm_90','-Xptxas','-v','-I'+str(src),'-I'+str(base/'gen')]
 (base/'gen').mkdir(exist_ok=True)
 run('preflight/generator-build',['g++','-std=c++17','-O2',src/'114_hammer_gemm_codegen.cc','-o',base/'gemm_codegen'])
 run('preflight/generator',[base/'gemm_codegen','--out',base/'gen'])
 for name,extra in [('production',[]),('profile',['-lineinfo']),('control',['-DHAMMER_EXPLORATORY_SHARED_WORKSPACE'])]:
  run('preflight/build-'+name,flags+extra+[src/'125_bench_lt_projection.cu','-lcublasLt','-ldl','-o',base/name])
 run('preflight/build-smoke',flags+[prep/'trivial_kernel.cu','-o',base/'trivial_kernel'])
 # The fallback is not a profiling-qualified host. Do not run an older NCU than NSYS.
 import re
 def ver(tool):
  p=out/'preflight'/(tool+'-version.log');text=p.read_text() if p.exists() else '';m=re.search(r'(20\d\d)\.(\d+)\.(\d+)',text);return tuple(map(int,m.groups())) if m else None
 cv,sv=ver('ncu'),ver('nsys')
 if cv and sv and cv>=sv:
  rc=run('preflight/counter-smoke',['ncu','--section','SpeedOfLight',base/'trivial_kernel'],False,True)
  status['counter_smoke_exit']=rc
  status['counter_access_refused']='ERR_NVGPUCTRPERM' in (out/'preflight/counter-smoke.log').read_text()
 else:status['counter_smoke']='SKIPPED: current NCU/NSYS versions unavailable or NCU older than NSYS'
 status['ncu_workload_profiles']='SKIPPED: permission-free fallback; no profiling-qualified provider'
 args=['--phases','correctness,identity,capture','--cpu',str(core)]
 shutil.copytree(src,out/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
 run('race-p1/phase-a',[base/'production']+args+['--json',out/'race-p1/results.json'])
 a=json.loads((out/'race-p1/results.json').read_text());assert a['complete'] and not a.get('stopped')
 assert a['capture_p1']['two_streams_bitwise_equal_to_serial']
 status['capture_p1']=a['capture_p1']
 run('race-p1/memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',base/'production']+args+['--json',out/'race-p1/memcheck.json'])
 for i in range(1,11):
  label='exploratory/control-run'+str(i);p=out/(label+'.json')
  rc=run(label,[base/'control','--phases','identity,capture','--cpu',str(core),'--json',p],False)
  row={'run':i,'exit':rc}
  if p.exists():
   x=json.loads(p.read_text());row.update(complete=x.get('complete'),stopped=x.get('stopped'),capture_p1=x.get('capture_p1'),capture=x.get('capture'),algorithms_equal_to_production=({r['shape']:r['algo_hammer'] for r in x.get('identity',{}).get('rows',[])}=={r['shape']:r['algo_hammer'] for r in a['identity']['rows']}))
  status['control_runs'].append(row)
 status['complete']=True
except Exception as e:
 status['complete']=False;status['error']=str(e);raise
finally:
 if status.get('graphics_lock_exit')==0:run('preflight/graphics-reset',['nvidia-smi','-rgc'],False)
 run('preflight/state-after',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
 old=(out/'preflight/persistence-before.log').read_text() if (out/'preflight/persistence-before.log').exists() else ''
 if 'Disabled' in old:run('preflight/persistence-restore',['nvidia-smi','-pm','0'],False)
 status['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());(out/'stage-status.json').write_text(json.dumps(status,indent=2)+'\n')
