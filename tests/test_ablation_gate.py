"""Regression checks for fail-closed parsing of compiled ablation resources."""
import contextlib,importlib.util,io,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ablation',ROOT/'docs/part8/code/119_gemm_ablation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class GateTests(unittest.TestCase):
 def resources(self,changed=False):
  out=[]
  for name in ['full','fma8','gload_l1']:
   stack=0 if changed and name=='fma8' else 24
   out.extend([f"ptxas info : Compiling entry function 'abl_{name}' for 'sm_90'",f"{stack} bytes stack frame, {stack} bytes spill stores, {stack} bytes spill loads",'Used 128 registers'])
  return '\n'.join(out)
 def test_resource_fields_survive_register_line(self):
  r=m.ptxas_resources(self.resources())['abl_full']
  self.assertEqual(r,dict(stack=24,spill_st=24,spill_ld=24,regs=128))
 def test_failed_gate_does_not_launch_binary(self):
  with tempfile.TemporaryDirectory() as td:
   d=Path(td);gen=d/'gen';gen.mkdir()
   kernel=m.KERNEL_BEGIN+'\n__global__ void '+m.KERNEL_NAME+'(){\n    float acc[8][8];\nacc[i][j] += af[i] * bf[j];\naPtr += BK; bPtr += static_cast<size_t>(BK) * N;\n}\n'+m.KERNEL_END
   (gen/'hammer_gemm_generated.cuh').write_text(kernel)
   counts={f'abl_{name}':Counter(FFMA=64 if name=='fma8' else 512,LDS=32,LDG=20,STS=10,BAR=2,STL=6,LDL=6,**{'LDS.128':32}) for name in ['full','fma8','gload_l1']}
   def fake_run(cmd,**kw):
    self.assertEqual(cmd[0],'nvcc','rejected gate must not launch any timing executable')
    return subprocess.CompletedProcess(cmd,0,'',self.resources(changed=True))
   with patch.object(sys,'argv',['ablation','--gen',str(gen),'--out',str(d/'out')]),patch.object(m.subprocess,'run',side_effect=fake_run),patch.object(m,'sass_counts',return_value=counts),contextlib.redirect_stdout(io.StringIO()):
    self.assertEqual(m.main(),1)
   self.assertFalse((d/'out/ablation_results.json').exists())
 def test_failed_sass_dump_is_not_accepted(self):
  with patch.object(m.subprocess,'run',side_effect=subprocess.CalledProcessError(1,['cuobjdump'])):
   with self.assertRaises(subprocess.CalledProcessError):m.sass_counts('binary','cuobjdump')
if __name__=='__main__':unittest.main()
