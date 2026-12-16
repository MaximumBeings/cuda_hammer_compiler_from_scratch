#!/usr/bin/env python3
"""Target the new boundary recorder and full-output nonfinite rejection."""
from pathlib import Path
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
cases=[('missing create boundary','observed_backend.hpp','create_times.push_back({stamp()-t});','', 'test_observer.cc'),('missing workspace boundary','observed_backend.hpp','allocation_times.push_back({stamp()-t});','', 'test_observer.cc'),('missing submission boundary','observed_backend.hpp','submission_times.push_back({stamp()-t});','', 'test_observer.cc'),('unobserved NaN outside sampled positions','sampled_checker.hpp','for (uint16_t v : got) if (!std::isfinite(bf16ref::to_float(v))) { r.ok = false; ++r.bad; r.note = "non-finite registered output"; return r; }','', 'test_reference.cc')]
for label,header,old,new,test in cases:
 with tempfile.TemporaryDirectory() as temp:
  d=Path(temp);source=(H/header).read_text();assert source.count(old)==1,label
  (d/header).write_text(source.replace(old,new));(d/test).write_text((H/test).read_text());exe=d/'check'
  c=subprocess.run(['clang++','-std=c++17','-O1','-pthread','-I'+str(d),'-I'+str(ROOT/'docs/part8/code'),str(d/test),'-o',str(exe)],capture_output=True,text=True);assert c.returncode==0,c.stderr
  r=subprocess.run([str(exe)],capture_output=True,text=True);assert r.returncode>0,label+' missed'
  print('CAUGHT',label,'exit',r.returncode)
print('4 new-arm mutations, 4 caught, 0 missed')
