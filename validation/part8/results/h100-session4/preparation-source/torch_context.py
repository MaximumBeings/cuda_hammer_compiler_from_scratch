#!/usr/bin/env python3
"""Descriptive context, same native reference; never a performance verdict."""
import argparse,array,json,pathlib,subprocess,time,sys

def verify_native(tool,shape,prefix,output,kind,run=subprocess.run):
 r=run([str(tool),'check',shape,str(prefix),str(output),kind],capture_output=True,text=True,check=False)
 if r.returncode:raise RuntimeError('native frozen reference rejected torch output: '+r.stdout+r.stderr)
 d=json.loads(r.stdout)
 if not d['correct']:raise RuntimeError('native reference marked incorrect')
 return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tool',required=True);ap.add_argument('--shape',required=True);ap.add_argument('--out',required=True);ap.add_argument('--reps',type=int,default=100);ap.add_argument('--scratch',required=True);a=ap.parse_args()
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 if a.reps<1:raise ValueError('positive reps required')
 directory=pathlib.Path(a.scratch);directory.mkdir(parents=True,exist_ok=True);pathlib.Path(a.out).parent.mkdir(parents=True,exist_ok=True);checks=[];shape=None
 for kind in ['exact','random']:
  prefix=directory/(a.shape+'-'+kind)
  r=subprocess.run([a.tool,'export',a.shape,str(prefix),'-',kind],capture_output=True,text=True,check=True);shape=json.loads(r.stdout);M,N,K=[shape[k] for k in ['M','N','K']]
  def load(suffix,dimensions):
   b=bytearray(pathlib.Path(str(prefix)+suffix).read_bytes());return torch.frombuffer(b,dtype=torch.bfloat16).reshape(dimensions).clone().cuda()
  x=load('-x.bin',(M,K));w=load('-w.bin',(N,K));y=torch.empty((M,N),device='cuda',dtype=torch.bfloat16)
  y.fill_(float('nan'));torch.mm(x,w.t(),out=y);torch.mm(x,w.t(),out=y);torch.cuda.synchronize()
  output=directory/(a.shape+'-'+kind+'-output.bin');host=y.cpu().contiguous().view(torch.uint16)
  with output.open('wb') as f:f.write(bytes(host.untyped_storage()))
  checks.append(verify_native(a.tool,a.shape,prefix,output,kind))
  for suffix in ['-x.bin','-w.bin']:pathlib.Path(str(prefix)+suffix).unlink()
  output.unlink()
 weights=[w]+[w.clone() for _ in range(shape["weight_buffers"]-1)]
 for i in range(20):torch.mm(x,weights[i%len(weights)].t(),out=y)
 torch.cuda.synchronize();samples=[]
 for i in range(2*a.reps):
  t=time.perf_counter_ns();torch.mm(x,weights[i%len(weights)].t(),out=y);torch.cuda.synchronize();samples.append((time.perf_counter_ns()-t)/1000)
 result={'system':'torch_bf16','descriptive':True,'registered_threshold':None,'shape':a.shape,**shape,'torch_version':torch.__version__,'torch_cuda_version':torch.version.cuda,'allow_bf16_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,'device':torch.cuda.get_device_name(),'method':'host monotonic call plus device synchronization; warmups excluded','cache_protocol':'weights_rotated_no_explicit_flush','reference_checks':checks,'samples_us':samples,'median_us':sorted(samples)[len(samples)//2],'complete':True}
 pathlib.Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
