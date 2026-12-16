#!/usr/bin/env python3
"""Generate all nine actual sources and a namespaced registry; fail on any byte mismatch."""
import argparse,hashlib,json,pathlib,subprocess
POLICIES=('auto','force','never');WORKLOADS=('remat_help','remat_tie','remat_lose')
def verify_identity(root):
 results=[]
 for w,selected in zip(WORKLOADS,('force','never','never')):
  a=(root/'auto'/('hammer_'+w+'_selected.cuh')).read_bytes();b=(root/selected/('hammer_'+w+'_selected.cuh')).read_bytes()
  if a!=b:raise RuntimeError('auto source differs from '+selected+': '+w)
  results.append({'workload':w,'selected':selected,'byte_identical':True,'sha256':hashlib.sha256(a).hexdigest()})
 return results

def main():
 p=argparse.ArgumentParser();p.add_argument('--generator',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=pathlib.Path(a.out);root.mkdir(parents=True,exist_ok=True)
 plans=[];seen={};text='#pragma once\n#include "hammer_registry.cuh"\n'
 for policy in POLICIES:
  out=root/policy;subprocess.run([a.generator,'--out',str(out),'--remat='+policy],check=True)
  for d in json.loads((out/'manifest.json').read_text())['plans']:
   w=d['workload'];expected_inputs=['a','c','d','e'][:WORKLOADS.index(w)+2];expected_recompute=policy=='force' or (policy=='auto' and w=='remat_help');expected_traffic=({'remat_help':5,'remat_tie':7,'remat_lose':9} if expected_recompute else {'remat_help':7,'remat_tie':7,'remat_lose':8})[w]
   if d['inputs']!=expected_inputs or any(d['scales'][d['names'].index(x)]!=1 for x in expected_inputs):raise RuntimeError('scalar frontier slip: '+w)
   if d['kernels']!=(2 if expected_recompute else 3) or d['floats_per_element']!=expected_traffic:raise RuntimeError('wrong mode selection/traffic: '+w+'/'+policy)
   ns=w+'_'+policy;content=(out/('hammer_'+w+'_selected.cuh')).read_bytes()
   if content in seen:text+='namespace '+ns+' = '+seen[content]+';\n'
   else:
    text+='namespace '+ns+' {\n#include "'+policy+'/hammer_'+w+'_selected.cuh"\n}\n';seen[content]=ns
   names=','.join(json.dumps(v) for v in d['names']);kind=','.join(map(str,d['kind']));scales=','.join(map(str,d['scales']));text+=f'static const char* const names_{ns}[]={{{names}}};\nstatic const int kind_{ns}[]={{{kind}}};\nstatic const int scales_{ns}[]={{{scales}}};\n'
   plans.append(f'{{"{ns}","{w}","{policy}",0,{d["kernels"]},{d["floats_per_element"]},{len(d["names"])},names_{ns},kind_{ns},scales_{ns},{ns}::hammer_run_{w}_selected}}')
 identity=verify_identity(root)
 text+='static const HammerPlan remat_plans[]={\n'+',\n'.join(plans)+'\n};\nstatic const int remat_num_plans=9;\n'
 (root/'remat_registry.cuh').write_text(text);(root/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
 print('PASS: all nine emitted; 3/3 auto selections byte-identical (no normalization)')
if __name__=='__main__':main()
