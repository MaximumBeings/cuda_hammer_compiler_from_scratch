#!/usr/bin/env python3
import importlib.util,json,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[3];HERE=pathlib.Path(__file__).resolve().parent

def load(name):
 s=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('preflight');assert m.should_smoke('/bin/ncu') and not m.should_smoke(None)
assert not m.combined_versions_ok((2025,1,1),(2025,6,3));assert m.combined_versions_ok((2025,6,3),(2025,6,3))
t=load('torch_context');calls=[]
class Reply:returncode=0;stdout='{"correct":true,"checked":10}';stderr=''
def fake(args,**kw):calls.append(args);return Reply()
assert t.verify_native('tool','D1','p','y','random',fake)['correct'] and calls[0][1]=='check'
Reply.returncode=1
try:t.verify_native('tool','D1','p','y','random',fake)
except RuntimeError:pass
else:raise AssertionError('bad torch output accepted')
text=(ROOT/'docs/part8/code/125_bench_lt_projection.cu').read_text();a=text.index('struct Sampled {');b=text.index('\n// ------------------------------------------------',a)
assert (HERE/'sampled_checker.hpp').read_text().split('#include "122_bf16_reference.hpp"\n')[1].strip()==text[a:b].strip()
with tempfile.TemporaryDirectory() as temp:
 for name in ['test_observer','test_reference']:
  exe=pathlib.Path(temp)/name
  subprocess.run(['clang++','-std=c++17','-O1','-pthread','-fsanitize=address,undefined,float-cast-overflow','-fno-sanitize-recover=all','-I'+str(ROOT/'docs/part8/code'),'-I'+str(HERE),str(HERE/(name+'.cc')),'-o',str(exe)],check=True)
  subprocess.run([str(exe)],check=True)
print('PASS: observer, frozen reference, torch rejection path, and NCU-only smoke eligibility (CPU only)')
