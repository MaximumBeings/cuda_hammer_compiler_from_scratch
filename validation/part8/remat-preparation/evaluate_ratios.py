#!/usr/bin/env python3
"""Frozen Chapter 42.7.2 bands; consumes ratios, never changes LT evaluation."""
import argparse,json,math
N=1<<26
BANDS={'remat_help':(.65,.85),'remat_tie':(.97,1.03),'remat_lose':(1.,None)}
def evaluate(payload):
 if payload.get('n')!=N:raise ValueError('ratios must be measured at n=2^26')
 ratios=payload.get('ratios')
 if not isinstance(ratios,dict) or set(ratios)!=set(BANDS):raise ValueError('exactly help, tie and lose ratios required')
 result=[]
 for workload,(lo,hi) in BANDS.items():
  value=ratios[workload]
  if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError('positive finite ratio required: '+workload)
  inside=(value>lo) if hi is None else lo<=value<=hi
  result.append({'workload':workload,'ratio_recompute_over_materialise':value,'band':{'lower':lo,'upper':hi,'lower_inclusive':hi is not None,'upper_inclusive':hi is not None},'position':'inside' if inside else 'outside'})
 return {'n':N,'criterion':'Chapter 42.7.2; unchanged registered bands','results':result}
def main():
 p=argparse.ArgumentParser();p.add_argument('input');a=p.parse_args()
 try:
  with open(a.input) as f:payload=json.load(f)
  print(json.dumps(evaluate(payload),indent=2,allow_nan=False))
 except (ValueError,TypeError,KeyError) as e:p.error(str(e))
if __name__=='__main__':main()
