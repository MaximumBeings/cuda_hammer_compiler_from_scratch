#!/usr/bin/env python3
"""Mutate disposable copies only; compilation errors are errors, not caught defects."""
import argparse,concurrent.futures,pathlib,re,shutil,subprocess,tempfile
p=argparse.ArgumentParser();p.add_argument('--gen',required=True);p.add_argument('--old-gen',required=True);p.add_argument('--jobs',type=int,default=3);a=p.parse_args();prep=pathlib.Path(__file__).resolve().parent;code=prep.parents[2]/'docs/part8/code';gen=pathlib.Path(a.gen).resolve();oldgen=pathlib.Path(a.old_gen).resolve()
# name, target (relative to temporary root), old literal, new literal, test kind, optional plan
CASES=[
 ('ABBA becomes AABB','prep/paired_timing.hpp','call(false),call(true),call(true),call(false)','call(true),call(true),call(false),call(false)','timing',''),
 ('force flag ignored','prep/generator.cc','stats,policy=="force")','stats,false)','models',''),
 ('never silently becomes auto','prep/generator.cc','if(policy=="never")return;','if(false)return;','models',''),
 ('tie d declared scalar','prep/workloads.hpp','{"d",true}},[]','{"d",false}},[]','models',''),
 ('lose e declared scalar','prep/workloads.hpp','{"e",true}},[]','{"e",false}},[]','models',''),
 ('scalar guard removed','prep/workloads.hpp','if(!kv.second)throw','if(false)throw','models',''),
 ('CLI force silently parsed as auto','prep/generator.cc','policy=a.substr(8);','policy="auto";','cli',''),
 ('canonical symbol depends on policy','prep/generator.cc','w.name+"_selected");','w.name+"_"+policy+"_selected");','cli',''),
 ('byte identity comparator disabled','prep/build_registry.py','if a!=b:','if False:','identity',''),
 ('help upper band widened','prep/evaluate_ratios.py','(.65,.85)','(.65,.90)','evaluator',''),
 ('force bypasses clone budget','code/110_hammer_bench_codegen.cc','cost <= cloneBudget','true','legality',''),
 ('force bypasses cone size','code/110_hammer_bench_codegen.cc','static_cast<int>(nodes.size()) <= maxConeOps','(force || static_cast<int>(nodes.size()) <= maxConeOps)','legality',''),
 ('help recompute output term dropped','gen/auto/hammer_remat_help_selected.cuh','const float step3 = sc0 + step2;','const float step3 = sc0;','shim','remat_help_force'),
 ('tie forced reduction contributes zero','gen/force/hammer_remat_tie_selected.cuh','atomicAdd(out, sh[0])','atomicAdd(out, 0.f)','shim','remat_tie_force'),
 ('lose forced d*e contribution dropped','gen/force/hammer_remat_lose_selected.cuh','const float step1_x = v2.x * v3.x;','const float step1_x = 0.f;','shim','remat_lose_force'),
 ('help materialised final vector skipped','gen/never/hammer_remat_help_selected.cuh','i < n4;','i < n4 - 1;','shim','remat_help_never'),
 ('tie materialised sum dropped','gen/auto/hammer_remat_tie_selected.cuh','atomicAdd(out, sh[0])','atomicAdd(out, 0.f)','shim','remat_tie_never'),
 ('lose materialised scalar tail skipped','gen/auto/hammer_remat_lose_selected.cuh','i < n;','i < n - 1;','shim','remat_lose_never'),
 ('hand recompute ignores d','prep/hand_twins.cuh','if constexpr(W==1)return a*c+d;','if constexpr(W==1)return a*c;','shim','remat_tie_hand_force'),
 ('hand materialised output ignores intermediate','prep/hand_twins.cuh','else v=t[i];','else v=0.f;','shim','remat_lose_hand_never'),
]
def run(cmd,timeout=240):return subprocess.run(list(map(str,cmd)),capture_output=True,text=True,timeout=timeout)
def one(case):
 name,file,before,after,kind,plan=case
 with tempfile.TemporaryDirectory(prefix='remat-mutation-') as temp:
  root=pathlib.Path(temp);shutil.copytree(prep,root/'prep',ignore=shutil.ignore_patterns('cpu','generated','__pycache__'));shutil.copytree(code,root/'code');shutil.copytree(gen,root/'gen')
  target=root/file;s=target.read_text();count=s.count(before)
  if not count:return name,'ERROR','mutation anchor missing'
  target.write_text(s.replace(before,after));pr=root/'prep';cg=root/'code';gg=root/'gen';exe=root/'test'
  flags=['c++','-std=c++17','-O0','-pthread','-I'+str(cg),'-I'+str(pr),'-I'+str(gg),'-I'+str(oldgen)]
  if kind in ('models','legality','cli','shim','timing'):
   src=pr/({'models':'models_test.cc','legality':'legality_test.cc','cli':'generator.cc','shim':'shim_test.cc','timing':'timing_test.cc'}[kind]);cmd=flags+[src]
   if kind=='shim':cmd+=[pr/'interpreter.cc']
   compiled=run(cmd+['-o',exe])
   if compiled.returncode:return name,'ERROR','mutant did not compile: '+compiled.stderr[-500:]
  if kind in ('models','legality','timing'):cmd=[exe]
  elif kind=='cli':cmd=['python3',pr/'build_registry.py','--generator',exe,'--out',root/'emitted']
  elif kind=='shim':cmd=[exe,plan]
  elif kind=='identity':cmd=['python3',pr/'test_identity.py']
  else:cmd=['python3',pr/'test_evaluator.py',pr/'evaluate_ratios.py']
  try:r=run(cmd);rc=r.returncode;out=r.stdout+r.stderr
  except subprocess.TimeoutExpired:return name,'CAUGHT-ONLY-TIMEOUT','execution timeout (not a wrong-output detection)'
  if rc==0:return name,'MISSED','test exited zero'
  why='crash' if rc<0 else 'test rejection/wrong output'
  lines=[x for x in out.splitlines() if 'FAIL' in x or 'Error' in x or 'scalar' in x or 'force bypassed' in x]
  return name,('CAUGHT-ONLY-CRASH' if rc<0 else 'CAUGHT'),f'{count} edits, exit {rc}, {why}: '+(' | '.join(lines[-2:]) or out[-150:])
with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:results=list(pool.map(one,CASES))
for name,status,detail in results:print(status,name+'\n  '+detail,flush=True)
caught=sum(x[1].startswith('CAUGHT') for x in results);special=sum(x[1].startswith('CAUGHT-ONLY') for x in results)
print(f'{len(results)} new mutations; {caught} caught; {special} only by crash/timeout; {sum(x[1]=="MISSED" for x in results)} missed; {sum(x[1]=="ERROR" for x in results)} errors')
raise SystemExit(0 if caught==len(results) else 1)
