#!/usr/bin/env python3
"""Safe selected-field exports; plan attribution checks the harness's timed-spin markers."""
import csv,json,sqlite3,statistics,sys
from pathlib import Path

def union_length(spans):
    total=0; left=right=None
    for a,b in sorted(spans):
        if left is None:left,right=a,b
        elif a<=right:right=max(right,b)
        else:total+=right-left;left,right=a,b
    return total+(0 if left is None else right-left)
def summary(values):
    return {'count':len(values),'min_ns':min(values) if values else None,'median_ns':statistics.median(values) if values else None,'max_ns':max(values) if values else None}
def attribute(kernels,rows):
    spins=[i for i,k in enumerate(kernels) if 'spin_kernel(' in k['name']]
    expected=sum(r['reps'] for r in rows if r.get('correct'))
    assert len(spins)==expected, f'spin markers {len(spins)} != expected timed repetitions {expected}'
    cursor=0; assigned=[];reports=[]
    for row in rows:
        if not row.get('correct'):continue
        spans=[];internal=[];inter=[];previous=None;names={}
        for rep in range(row['reps']):
            i=spins[cursor];cursor+=1
            selected=kernels[i+1:i+1+row['kernels']]
            assert len(selected)==row['kernels'] and all('spin_kernel(' not in x['name'] and 'flush_read_kernel(' not in x['name'] for x in selected),'unexpected helper inside plan'
            for stage,k in enumerate(selected):
                assigned.append(dict(k,plan=row['plan'],workload=row['workload'],repetition=rep,stage=stage,n=row['n']))
                names[k['name']]=names.get(k['name'],0)+1
            for a,b in zip(selected,selected[1:]):internal.append(max(0,b['start']-a['end']))
            if previous is not None:inter.append(max(0,selected[0]['start']-previous))
            previous=selected[-1]['end'];spans.append([selected[0]['start'],selected[-1]['end']])
        reports.append({'plan':row['plan'],'n':row['n'],'kernel_names':names,'within_invocation_kernel_gaps':summary(internal),'between_invocation_kernel_gaps':summary(inter),'between_invocation_warning':'includes intentional flush/spin and possible other activity; not GPU idle or a pure host-launch latency'})
    return assigned,reports

def derive(database,out,prefix,benchmark=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(database)
    tables={x[0] for x in db.execute("select name from sqlite_master where type='table'")}
    q='SELECT k.start,k.end,s.value,k.correlationId,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start'
    ks=[dict(zip(['start','end','name','correlation_id','grid_x','grid_y','grid_z','block_x','block_y','block_z','registers','dynamic_shared'],r)) for r in db.execute(q)]
    def write(name,rows):
        with (out/name).open('w') as f:
            if rows:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(prefix+'_kernel_trace.csv',ks)
    spans=[(k['start'],k['end']) for k in ks]
    for table in ['CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
        if table in tables:spans+=list(db.execute('SELECT start,end FROM '+table))
    start=min(a for a,b in spans);end=max(b for a,b in spans);duration=end-start
    result={'scope':'whole captured GPU activity span, including setup, probes, warmups, CPU reference gaps and deliberate flush/spin kernels; not an unprofiled performance claim','duration_ns':duration,'all_gpu_activity_busy_ns':union_length(spans),'all_gpu_activity_idle_fraction':1-union_length(spans)/duration,'kernel_only_idle_fraction':1-union_length([(k['start'],k['end']) for k in ks])/duration}
    if benchmark:
        rows=json.loads(Path(benchmark).read_text())['results'];assigned,reports=attribute(ks,rows)
        write(prefix+'_timed_plan_kernels.csv',assigned);result['plans']=reports
    (out/(prefix+'_derived.json')).write_text(json.dumps(result,indent=2)+'\n')
    if 'NVTX_EVENTS' in tables:
        q="SELECT n.text,k.start,k.end,s.value FROM NVTX_EVENTS n JOIN CUPTI_ACTIVITY_KIND_RUNTIME a ON a.globalTid=n.globalTid AND a.start>=n.start AND a.end<=n.end JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=a.correlationId JOIN StringIds s ON s.id=k.demangledName WHERE n.text LIKE 'identity/%' ORDER BY k.start"
        labelled=[dict(zip(['range','start','end','name'],r)) for r in db.execute(q)]
        write(prefix+'_identity_ranges.csv',labelled)
    return result
if __name__=='__main__':derive(*sys.argv[1:])
