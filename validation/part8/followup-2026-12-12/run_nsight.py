#!/usr/bin/env python3
"""Profiling only, and only after the unprofiled record has been committed."""
import csv,hashlib,json,os,pathlib,re,shutil,sqlite3,subprocess,sys,time
from derive_nsys import derive
repo=pathlib.Path(sys.argv[1]).resolve();base=repo.parent
receipt=base/'stableclock-committed.txt';assert receipt.exists(),'timing evidence must be committed before profiling'
out=repo/'validation/part8/results/h100-nsight';out.mkdir(parents=True,exist_ok=True)
private=base/'private-profiles';private.mkdir(exist_ok=True);pathlib.Path('/tmp/nsysh').mkdir(parents=True,exist_ok=True)
code=repo/'docs/part8/code';helpers=repo/'validation/part8/followup-2026-12-12';gen=base/'profile-gen';gen.mkdir(exist_ok=True)
core=3 if 3 in os.sched_getaffinity(0) else min(os.sched_getaffinity(0))
status={'timing_evidence_commit':receipt.read_text().strip(),'profile_build':'separate production -O3/-arch=sm_90 binary; -lineinfo added, no benchmark/evaluator source edits','profiled_timings_are_not_performance_results':True,'ncu_targets':[]}
def run(label,args,check=True):
 args=list(map(str,args))
 with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'label':label,'argv':args,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})+'\n')
 with (out/(label+('.csv' if label.endswith('-csv') else '.txt'))).open('w') as f:r=subprocess.run(args,cwd=repo,stdout=f,stderr=subprocess.STDOUT)
 (out/(label+'.exit')).write_text(str(r.returncode)+'\n')
 if check and r.returncode:raise RuntimeError(label+' exit '+str(r.returncode))
 return r.returncode
scrub=['env','-i','PATH='+os.environ['PATH'],'HOME=/tmp/nsysh','LD_LIBRARY_PATH='+os.environ.get('LD_LIBRARY_PATH',''),'CUDA_MODULE_LOADING=EAGER']
def stats(prefix,args,nvtx=False):
 extras=['HAMMER_PROFILE_RANGES=1'] if nvtx else []
 run(prefix+'-capture',scrub+extras+['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--stats=false','--force-overwrite=true','-o',private/prefix]+args,False)
 report=private/(prefix+'.nsys-rep');assert report.exists(),'no Nsight report: '+prefix
 database=private/(prefix+'.sqlite')
 run(prefix+'-export',['nsys','export','--type','sqlite','--force-overwrite=true','-o',database,report])
 for name in ['cuda_gpu_kern_sum','cuda_gpu_trace','cuda_api_sum','cuda_gpu_mem_time_sum','cuda_gpu_mem_size_sum','osrt_sum']:
  run(prefix+'-'+name,['nsys','stats','--report',name,'--format','csv','--output',out/(prefix+'-stats'),database],False)
 bench=out/(prefix+'-application.json')
 derive(str(database),str(out),prefix,str(bench) if 'diamond' in prefix or 'chain8' in prefix else None)
 return database

def trace(prefix):
 with (out/(prefix+'_kernel_trace.csv')).open() as f:
  rows=list(csv.DictReader(f))
 for row in rows:row['start']=int(row['start']);row['end']=int(row['end'])
 return rows

def cuda_selection(prefix,plan):
 with (out/(prefix+'_timed_plan_kernels.csv')).open() as f:rows=list(csv.DictReader(f))
 candidates=[r for r in rows if r['plan']==plan and int(r['repetition'])==0]
 assert candidates,'target plan absent '+plan
 chosen=max(candidates,key=lambda r:int(r['stage'])) if plan=='diamond_fused_v2' else min(candidates,key=lambda r:int(r['stage']))
 allrows=trace(prefix);name=chosen['name'];start=int(chosen['start'])
 return name,sum(r['name']==name and r['start']<start for r in allrows),{'trace':prefix,'plan':plan,'timed_repetition':0,'stage':int(chosen['stage']),'kernel':name}

def library_selection(shape):
 with (out/'nsys_lt_identity_identity_ranges.csv').open() as f:rows=list(csv.DictReader(f))
 chosen=[r for r in rows if r['range']=='identity/'+shape+'/direct'];assert len(chosen)==1,chosen
 chosen=chosen[0];name=chosen['name'];start=int(chosen['start'])
 return name,sum(r['name']==name and r['start']<start for r in trace('nsys_lt_identity')),{'trace':'nsys_lt_identity','range':chosen['range'],'kernel':name}

try:
 run('state-before-profiling',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'])
 run('profiler-install',['bash','-lc','apt-get update && apt-get install -y --no-install-recommends nsight-systems-2025.6.3 libnvtoolsext1'])
 run('nsys-version',['nsys','--version'])
 if shutil.which('ncu') is None:
  run('ncu-install',['bash','-lc',"package=$(apt-cache search --names-only '^nsight-compute-[0-9]' | awk '{print $1}' | sort -V | tail -1); test -n \"$package\" && apt-get install -y --no-install-recommends \"$package\""],False)
 ncu_available=shutil.which('ncu') is not None
 if ncu_available:
  run('ncu-version',['ncu','--version'],False);run('ncu-help',['ncu','--help'],False)
 else:
  status['ncu_unavailable']=True;(out/'ncu-help.txt').write_text('ncu unavailable after installation attempt\n')
 run('codegen-build',['g++','-std=c++17','-O2','-I'+str(code),code/'110_hammer_bench_codegen.cc','-o',base/'profile-codegen'])
 run('codegen',[base/'profile-codegen','--out',gen,'--v1-sizes','4096'])
 run('gemm-codegen',[base/'gemm_codegen','--out',gen])
 flags=['nvcc','-std=c++17','-O3','-lineinfo','-arch=sm_90','-I'+str(code),'-I'+str(gen),'-Xptxas','-v']
 run('build-cuda',flags+[code/'111_bench_cuda.cu','-o',base/'bench_cuda_li'])
 run('cutlass-checkout',['git','clone','--depth','1','--branch','v4.3.2','https://github.com/NVIDIA/cutlass.git',base/'cutlass'])
 run('build-gemm',flags+['-DHAMMER_WITH_CUTLASS','-I'+str(base/'cutlass/include'),code/'113_bench_gemm.cu','-lcublas','-lcublasLt','-o',base/'bench_gemm_li'])
 run('build-lt',flags+[code/'125_bench_lt_projection.cu','-lcublasLt','-ldl','-o',base/'bench_lt_li'])
 shutil.copytree(gen,out/'generated-source',dirs_exist_ok=True)
 shutil.copytree(code,out/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
 stats('nsys_diamond',[base/'bench_cuda_li','--sizes','16777216','--reps','20','--warmup','5','--workloads','diamond','--json',out/'nsys_diamond-application.json'])
 stats('nsys_chain8',[base/'bench_cuda_li','--sizes','1048576','--reps','20','--warmup','5','--workloads','chain8','--json',out/'nsys_chain8-application.json'])
 stats('nsys_lt_identity',[base/'bench_lt_li','--phases','identity','--cpu',core,'--json',out/'nsys_lt_identity-application.json'],True)
 helptext=(out/'ncu-help.txt').read_text()
 # The unsupported source-folding CLI flag is never passed. Historical captures stay immutable.
 status['source_folding_cli_flag_passed']=False
 if ncu_available:
  def tool_version(path):
   match=re.search(r'(20\d\d)\.(\d+)\.(\d+)',path.read_text())
   return tuple(map(int,match.groups())) if match else None
  cv=tool_version(out/'ncu-version.txt');sv=tool_version(out/'nsys-version.txt')
  status['profiler_versions_compatible']=bool(cv and sv and cv>=sv)
  if not status['profiler_versions_compatible']:
   ncu_available=False;status['ncu_skipped']='NCU version unavailable or older than NSYS; no counter targets run'

 targets=[('fused_diamond',lambda:cuda_selection('nsys_diamond','diamond_fused_v2'),[base/'bench_cuda_li','--sizes','16777216','--reps','20','--warmup','5','--workloads','diamond']),('unfused_diamond',lambda:cuda_selection('nsys_diamond','diamond_unfused_v2'),[base/'bench_cuda_li','--sizes','16777216','--reps','20','--warmup','5','--workloads','diamond']),('gemm128',None,[]),('gemm64',None,[]),('library_P1',lambda:library_selection('P1'),[base/'bench_lt_li','--phases','identity','--cpu',core]),('library_D1',lambda:library_selection('D1'),[base/'bench_lt_li','--phases','identity','--cpu',core])]
 for label,select,args in (targets if ncu_available else []):
  if label.startswith('gemm'):
   shape='4096x4096x4096' if label=='gemm128' else '1024x1024x1024';needle='hammer_gemm_v2_t128x128(' if label=='gemm128' else 'hammer_gemm_v2_t64x128('
   prefix='selection_'+label;args=[base/'bench_gemm_li','--shapes',shape,'--reps','3','--warmup','3']
   stats(prefix,args+['--json',out/(prefix+'-application.json')])
   rows=trace(prefix);index=next(i for i,r in enumerate(rows) if needle in r['name'] and i>0 and 'spin_kernel(' in rows[i-1]['name'])
   name=rows[index]['name'];skip=sum(r['name']==name for r in rows[:index]);selection={'trace':prefix,'kernel':name,'shape':shape,'first_timed_launch':True}
  else:name,skip,selection=select()
  selection.update(label=label,launch_skip=skip,launch_count=1,clock_control='base',set='full')
  status['ncu_targets'].append(selection);(out/'selection-manifest.json').write_text(json.dumps(status,indent=2)+'\n')
  extra=['HAMMER_PROFILE_RANGES=1'] if label.startswith('library') else []
  args=args+['--json',out/(label+'-ncu-application.json')]
  rc=run(label+'-ncu',scrub+extra+['ncu','--set','full','--import-source','yes','--clock-control','base','--kernel-name-base','demangled','--launch-skip',str(skip),'--launch-count','1','-k','regex:'+re.escape(name),'-f','-o',private/label]+args,False)
  text=(out/(label+'-ncu.txt')).read_text(errors='replace')
  if 'ERR_NVGPUCTRPERM' in text:
   status['counter_access_refused']=True;status['ncu_stopped_after']=label;break
  report=private/(label+'.ncu-rep')
  if rc or not report.exists():status['ncu_capture_failed']=label;break
  run(label+'-details',['ncu','--import',report,'--page','details'],False)
  run(label+'-raw-csv',['ncu','--import',report,'--page','raw','--csv'],False)
  if '--print-source' in helptext:run(label+'-cuda-sass',['ncu','--import',report,'--page','source','--print-source','cuda,sass'],False)
  for section in ['SpeedOfLight','MemoryWorkloadAnalysis','WarpStateStats','Occupancy','LaunchStats','SpeedOfLight_RooflineChart','SourceCounters']:
   run(label+'-'+section,['ncu','--import',report,'--section',section,'--page','details'],False)
 status['complete']=True
except Exception as e:
 status['complete']=False;status['error']=str(e);raise
finally:
 run('state-after-profiling',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
 (out/'stage-status.json').write_text(json.dumps(status,indent=2)+'\n')
