#!/usr/bin/env python3
"""Unprofiled timing first; logs every command and preserves every run."""
import hashlib,json,os,pathlib,shutil,subprocess,sys,time
repo=pathlib.Path(sys.argv[1]).resolve(); base=repo.parent
out=repo/'validation/part8/results/h100-posthoc3-stableclock';out.mkdir(parents=True,exist_ok=True)
code=repo/'docs/part8/code'; helpers=repo/'validation/part8/followup-2026-12-12'
gen=base/'gen';gen.mkdir(exist_ok=True)
env=dict(os.environ,CUDA_MODULE_LOADING='EAGER');env.pop('HAMMER_PROFILE_RANGES',None)
core=3 if 3 in os.sched_getaffinity(0) else min(os.sched_getaffinity(0))
def run(label,args,check=True):
    with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'label':label,'argv':list(map(str,args)),'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})+'\n')
    with (out/(label+'.log')).open('w') as f:r=subprocess.run(list(map(str,args)),cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT)
    (out/(label+'.exit')).write_text(str(r.returncode)+'\n')
    if check and r.returncode:raise RuntimeError(label+' exit '+str(r.returncode))
    return r.returncode
status={'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'pinned_cpu':core,'runs_planned':5,'reps':1600,'host_groups':600,'nsight_profiler_runs_before_timing':False}
locked=False
try:
    run('environment',['bash','-lc','date -u; nvidia-smi; nvcc --version; cat /etc/os-release; lscpu; cat /sys/fs/cgroup/cpu.max; cat /sys/devices/system/cpu/cpu'+str(core)+'/cpufreq/scaling_governor'],False)
    run('state-before',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'])
    run('persistence-before',['nvidia-smi','--query-gpu=persistence_mode','--format=csv,noheader'])
    status['persistence_enable_exit']=run('persistence-enable',['nvidia-smi','-i','0','-pm','1'],False)
    status['graphics_lock_exit']=run('graphics-lock',['nvidia-smi','-i','0','-lgc','1350,1350'],False)
    locked=status['graphics_lock_exit']==0
    status['graphics_clock_requested_mhz']=1350
    run('state-after-lock',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'])
    run('gemm-codegen-build',['g++','-std=c++17','-O2',code/'114_hammer_gemm_codegen.cc','-o',base/'gemm_codegen'])
    run('gemm-codegen',[base/'gemm_codegen','--out',gen])
    flags=['nvcc','-std=c++17','-O3','-arch=sm_90','-I'+str(code),'-I'+str(gen),'-Xptxas','-v']
    run('projection-build',flags+[code/'125_bench_lt_projection.cu','-lcublasLt','-ldl','-o',base/'bench_lt'])
    run('helper-build',flags+[helpers/'warm_and_query.cu','-lcublasLt','-ldl','-o',base/'warm_and_query'])
    shutil.copytree(code,out/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
    shutil.copytree(gen,out/'gen',dirs_exist_ok=True)
    run('phase-a',[base/'bench_lt','--phases','correctness,identity,capture','--cpu',core,'--json',out/'results_lt_a.json'])
    a=json.loads((out/'results_lt_a.json').read_text())
    assert a['complete'] and not a.get('stopped') and a['correctness']['failed']==0 and a['correctness']['fixtures_error']==0
    assert all(all(r[k] for k in ['bitwise_equal','algo_equal','kernel_sequence_equal','captures_ok']) for r in a['identity']['rows'])
    run('memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',base/'bench_lt','--phases','correctness,identity,capture','--cpu',core,'--json',out/'results_lt_memcheck.json'])
    run('warmup-60s',[base/'warm_and_query'])
    expected={r['shape']:r['algo_hammer'] for r in a['identity']['rows']}
    for n in range(1,6):
        clock_file=(out/f'clocks_run{n}.csv').open('w');clock_err=(out/f'clocks_run{n}.stderr').open('w')
        cmd=['nvidia-smi','-lms','100','--query-gpu=timestamp,clocks.sm','--format=csv,noheader,nounits']
        with (out/'commands.jsonl').open('a') as f:f.write(json.dumps({'label':f'clock-run{n}','argv':cmd,'TZ':'UTC'})+'\n')
        clock=subprocess.Popen(cmd,env=dict(env,TZ='UTC'),stdout=clock_file,stderr=clock_err)
        try:
            run(f'phase-b-run{n}',[base/'bench_lt','--phases','latency,host,incumbent','--cpu',core,'--reps','1600','--host-groups','600','--json',out/f'results_lt_b_run{n}.json'])
        finally:
            clock.terminate();clock.wait();clock_file.close();clock_err.close()
        b=json.loads((out/f'results_lt_b_run{n}.json').read_text())
        assert b['complete'] and not b.get('stopped') and 'capture' in b
        assert {r['shape']:r['algo_hammer'] for r in b['identity']['rows']}==expected,'cross-process algorithm mismatch'
        assert all(all(r[k] for k in ['bitwise_equal','algo_equal','kernel_sequence_equal','captures_ok']) for r in b['identity']['rows'])
        run(f'evaluator-run{n}',['python3',code/'117_collect_results.py','--lt',out/'results_lt_a.json','--lt-timing',out/f'results_lt_b_run{n}.json','--clocks',out/f'clocks_run{n}.csv','--out',out/f'lt_verdicts_run{n}.md'])
        print('finished stable timing run',n,flush=True)
    status['complete']=True
except Exception as e:
    status['complete']=False;status['error']=str(e)
    raise
finally:
    run('state-after-timing',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
    if locked:status['graphics_reset_exit']=run('graphics-reset',['nvidia-smi','-i','0','-rgc'],False)
    run('state-after-reset',['nvidia-smi','-q','-d','CLOCK,PERFORMANCE,POWER,TEMPERATURE'],False)
    status['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    (out/'stage-status.json').write_text(json.dumps(status,indent=2)+'\n')
