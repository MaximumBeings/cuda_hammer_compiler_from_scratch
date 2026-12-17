#!/usr/bin/env python3
"""Actual kernel corruption plus the harness's real scheduling helper. No GPU timing."""
import pathlib,shutil,subprocess,tempfile,json
repo=pathlib.Path(__file__).resolve().parents[3];prep=repo/'validation/part8/remat-preparation';code=repo/'docs/part8/code';old=pathlib.Path('/private/tmp/hammer-followup-preflight/gen')
with tempfile.TemporaryDirectory() as t:
 root=pathlib.Path(t)
 for case in ['baseline','corrupt-generated','corrupt-twin']:
  out=root/case;shutil.copytree(prep,out,ignore=shutil.ignore_patterns('cpu','__pycache__'))
  if case=='corrupt-generated':
   p=out/'generated/auto/hammer_remat_lose_selected.cuh';s=p.read_text();assert 'atomicAdd(out, sh[0])' in s;p.write_text(s.replace('atomicAdd(out, sh[0])','atomicAdd(out, 0.f)'))
  if case=='corrupt-twin':
   p=out/'hand_twins.cuh';s=p.read_text();assert 'else v=t[i];' in s;p.write_text(s.replace('else v=t[i];','else v=0.f;'))
  binary=out/'gate';cmd=['c++','-std=c++17','-O1','-pthread','-I'+str(code),'-I'+str(out),'-I'+str(out/'generated'),'-I'+str(old),str(out/'gate_mutation_test.cc'),'-o',str(binary)]
  subprocess.run(cmd,check=True)
  for hands in [False,True]:
   r=subprocess.run([str(binary)]+(['--hands'] if hands else []),capture_output=True,text=True);d=json.loads(r.stdout)
   if case=='corrupt-generated':assert r.returncode!=0 and d['generated_failed'] and d['generated_pairs']==0 and not d['generated_saved'] and d['hand_pairs']==0
   elif case=='corrupt-twin' and hands:assert r.returncode!=0 and d['generated_pairs']==3 and d['generated_saved'] and d['hands']=='failed' and d['hand_pairs']==0
   else:assert r.returncode==0 and d['generated_pairs']==3 and d['generated_saved'] and d['hand_pairs']==(3 if hands else 0) and d['hands']==('complete' if hands else 'not requested')
   print('PASS',case,'hands='+str(hands),json.dumps(d),flush=True)
print('6 scheduling/kernel scenarios passed; 4 corruption scenarios detected as required; no timings or GPUs')
