#!/usr/bin/env python3
"""One approved Modal Sandbox, strict H100, bounded lifetime, no secret-bearing output."""
import argparse,datetime,json,pathlib,sys
import modal
STATE=pathlib.Path('/private/tmp/hammer-modal-remat-state.json')
p=argparse.ArgumentParser();p.add_argument('action',choices=['create','status','exec','pull','push','stop']);p.add_argument('--commit');p.add_argument('--command');p.add_argument('--remote');p.add_argument('--local');a=p.parse_args()
if a.action=='create':
 if STATE.exists():raise RuntimeError('state already exists; inspect it before creating another sandbox')
 if not a.commit:raise RuntimeError('pushed Stage 0 commit required')
 image=modal.Image.from_registry('pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel',add_python='3.11')
 app=modal.App.lookup('hammer-remat-20261216',create_if_missing=True)
 requested=datetime.datetime.now(datetime.timezone.utc).isoformat()
 with modal.enable_output():sb=modal.Sandbox.create('sleep','2700',app=app,image=image,gpu='H100!',cpu=(4,4),memory=(16384,16384),timeout=2700,secrets=[],include_oidc_identity_token=False)
 state={'id':sb.object_id,'requested_utc':requested,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'commit':a.commit,'gpu':'H100!','timeout_seconds':2700,'cpu_limit':4,'memory_limit_mib':16384,'budget_usd':10};STATE.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
else:
 state=json.loads(STATE.read_text());sb=modal.Sandbox.from_id(state['id'])
 if a.action=='status':print(json.dumps({'id':state['id'],'exit_code':sb.poll()}))
 if a.action=='exec':
  process=sb.exec('bash','-lc',a.command,timeout=30);print(process.stdout.read());print(process.stderr.read(),file=sys.stderr);print('EXEC_EXIT',process.wait())
 if a.action=='push':
  sb.filesystem.copy_from_local(a.local,a.remote)
  print('Uploaded',pathlib.Path(a.local).stat().st_size,'bytes')
 if a.action=='pull':
  sb.filesystem.copy_to_local(a.remote,a.local)
  print('Downloaded',pathlib.Path(a.local).stat().st_size,'bytes')
 if a.action=='stop':
  result=sb.terminate(wait=True);state['terminated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();state['exit_code']=sb.poll();state['terminate_result']=result;STATE.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
