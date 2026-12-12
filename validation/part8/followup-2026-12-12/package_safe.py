#!/usr/bin/env python3
"""Package only public evidence; never copy raw profiler containers."""
from pathlib import Path
import collections,hashlib,json,re,subprocess,sys,tarfile
root=Path(sys.argv[1]).resolve();archive=Path(sys.argv[2]).resolve()
raw={'.nsys-rep','.ncu-rep','.sqlite'}
credential=re.compile(rb'(?:rpa_|rps_|hf_|gh[pousr]_)[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')
if len(sys.argv)>3:
 private=Path(sys.argv[3]);inventory=[]
 for p in sorted(private.glob('*')):
  if not p.is_file():continue
  blob=p.read_bytes()
  # Equivalent to grep -aEio of the requested broad expression; never expose matching lines/values.
  scan=subprocess.run(['grep','-aEio','key|token|secret|runpod|credential|password',str(p)],capture_output=True)
  words=scan.stdout.splitlines()
  inventory.append({'file':p.name,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'broad_grep_matches':dict(collections.Counter(w.decode().lower() for w in words)),'credential_pattern_matches':len(credential.findall(blob)),'published':False})
 (root/'private-report-scan.json').write_text(json.dumps(inventory,indent=2)+'\n')
files=[p for p in root.rglob('*') if p.is_file() and p.name not in ['checksums-public.json','safe-scan.json']]
assert not any(p.suffix in raw for p in files),'raw profiler container in public tree'
bad=[str(p.relative_to(root)) for p in files if credential.search(p.read_bytes())]
assert not bad,'credential pattern found in public evidence files: '+str(bad)
(root/'safe-scan.json').write_text(json.dumps({'files_scanned':len(files),'credential_pattern_matches':0,'raw_containers_excluded':True},indent=2)+'\n')
files.append(root/'safe-scan.json')
ledger={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(root/'checksums-public.json').write_text(json.dumps(ledger,indent=2)+'\n')
with tarfile.open(archive,'w:gz') as t:t.add(root,arcname=root.name)
print(json.dumps({'archive_bytes':archive.stat().st_size,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'capture_files':len(ledger)}))
