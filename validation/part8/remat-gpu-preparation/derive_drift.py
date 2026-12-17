#!/usr/bin/env python3
"""Descriptive, no trimming: join UTC clock rows with recorded timing windows."""
import csv,datetime,json,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1]);samples=[];invalid=[]
for number,row in enumerate(csv.reader((root/'clocks.csv').read_text().splitlines()),1):
 try:
  if len(row)!=6:raise ValueError('expected six fields')
  stamp=datetime.datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()*1e6
  samples.append({'unix_us':stamp,'sm_mhz':float(row[1]),'memory_mhz':float(row[2]),'power_w':float(row[3]),'temperature_c':float(row[4]),'throttle_mask':row[5].strip()})
 except ValueError as e:invalid.append({'row':number,'reason':str(e)})
rows=[]
for file in ['remat-pairs.json','remat-pairs-hands.json']:
 if not (root/file).exists():continue
 d=json.loads((root/file).read_text())
 for pair in d.get('pairs',[]):
  start=pair['timing_window_start_unix_us'];end=pair['timing_window_end_unix_us'];selected=[s for s in samples if start<=s['unix_us']<=end];ratios=pair['abba_ratios']
  if len(ratios)!=50:raise ValueError('all fifty rounds required')
  # Match the frozen harness's upper-middle median convention, not averaged middle values.
  median=lambda a:sorted(a)[len(a)//2] if a else None
  rows.append({'file':file,'workload':pair['workload'],'system':pair['system'],'start_unix_us':start,'end_unix_us':end,'clock_samples':len(selected),'sm_mhz_median':median([s['sm_mhz'] for s in selected]),'sm_mhz_min':min([s['sm_mhz'] for s in selected],default=None),'sm_mhz_max':max([s['sm_mhz'] for s in selected],default=None),'first_25_ratio_median':median(ratios[:25]),'last_25_ratio_median':median(ratios[25:]),'rounds_included':50,'throttle_masks':sorted(set(s['throttle_mask'] for s in selected))})
result={'descriptive_only':True,'trimmed_rounds':0,'reweighted_rounds':0,'clock_log_timezone':'UTC','invalid_clock_rows':invalid,'rows':rows};(root/'drift.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['| File / system / workload | Clock samples | SM MHz median [min,max] | First 25 ratio | Last 25 ratio |','|---|---:|---|---:|---:|']
for r in rows:lines.append(f"| {r['file']} / {r['system']} / {r['workload']} | {r['clock_samples']} | {r['sm_mhz_median']} [{r['sm_mhz_min']},{r['sm_mhz_max']}] | {r['first_25_ratio_median']:.9f} | {r['last_25_ratio_median']:.9f} |")
(root/'drift.md').write_text('\n'.join(lines)+'\n');print('Descriptive drift rows',len(rows),'clock rows',len(samples),'invalid',len(invalid))
