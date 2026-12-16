#!/usr/bin/env python3
import argparse,pathlib
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=pathlib.Path(a.out);root.mkdir(parents=True,exist_ok=True)
s='#pragma once\n#include "hand_twins.cuh"\n';rows=[]
for w,i in [('remat_help',0),('remat_tie',1),('remat_lose',2)]:
 for mode,recompute in [('force',True),('never',False)]:
  ident=w+'_hand_'+mode;names=['a','c','d','e'][:i+2]+([] if recompute else ['t'])+['sum','y'];kind=[0]*(i+2)+([] if recompute else [2])+[2,3];scales=[1]*(len(names)-2)+[0,1]
  s+='static const char* const hn_'+ident+'[]={'+','.join('"'+x+'"' for x in names)+'};\n'
  for prefix,values in [('hk',kind),('hs',scales)]:s+='static const int '+prefix+'_'+ident+'[]={'+','.join(map(str,values))+'};\n'
  traffic=([5,7,9] if recompute else [7,7,8])[i];kernels=2 if recompute else 3
  rows.append(f'{{"{ident}","{w}","hand_{mode}",0,{kernels},{traffic},{len(names)},hn_{ident},hk_{ident},hs_{ident},hand_remat_run<{i},{str(recompute).lower()}>}}')
s+='static const HammerPlan remat_hand_plans[]={\n'+',\n'.join(rows)+'\n};\nstatic const int remat_hand_num_plans=6;\n';(root/'remat_hand_registry.cuh').write_text(s)
