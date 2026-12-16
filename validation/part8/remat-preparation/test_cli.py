#!/usr/bin/env python3
import argparse,pathlib,subprocess,tempfile
p=argparse.ArgumentParser();p.add_argument('--generator',required=True);a=p.parse_args()
with tempfile.TemporaryDirectory() as d:
 for args in [[],['--out',d],['--out',d,'--remat=all'],['--out',d,'--remat=bogus'],['--out',d,'--remat'],['--unexpected','force']]:
  r=subprocess.run([a.generator,*args],capture_output=True,text=True)
  assert r.returncode!=0,args
print('PASS 6 invalid/missing CLI configurations rejected')
