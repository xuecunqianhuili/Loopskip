"""Reconcile exported table counts and y diagnostics with actual keys. No model dependencies."""
import csv,math
from collections import defaultdict
import numpy as np,pyarrow.parquet as pq
from base12 import *
def reconcile(manifest):
    package=read(manifest)
    table_path=OUT/package['per_task']['path']
    assert digest(table_path)==package['per_task']['sha256']
    with table_path.open() as f:rows=list(csv.DictReader(f))
    tasks={r['task']:r for r in rows}
    assert len(rows)==len(tasks)==40
    windows=pq.read_table(OUT/'plans/windows.parquet',columns=['episode_key','key_sha256','split','task_id','suite'])
    groups=defaultdict(set)
    trajectories=defaultdict(set)
    for w in windows.to_pylist():
        t=f"{w['suite']}/{w['task_id']:02d}"
        group=t,w['split']
        groups[group].add(w['key_sha256'].encode());trajectories[group].add(w['episode_key'])
    counts={}
    for split,shards in package['splits'].items():
        values={}
        for shard in shards:
            data=unpack(OUT/shard['labels']['path'])
            for k,y,x in zip(data['key'],data['y'],data['delta_E6']):
                assert k not in values
                values[k]=(float(y),float(x))
        counts[split]=len(values)
        assert set(values)==set().union(*(groups[t,split] for t in tasks))
        for t,row in tasks.items():
            labels=np.array([values[k] for k in sorted(groups[t,split])])
            y,x=labels.T
            assert len(y)==int(row[split+'_windows']) and len(trajectories[t,split])==int(row[split+'_trajectories'])
            controls=dict(y_mean=math.fsum(y)/len(y),y_positive=(y>0).mean(),y_negative=(y<0).mean(),
                y_near_zero=(np.abs(y)<=.001).mean(),y_q50=np.median(y),grip_direction_flip=((y*x)<0).mean())
            for name,v in controls.items():assert abs(float(row[split+'_'+name])-v)<1e-10,(t,name)
            assert float(row[split+'_request_ms'])>=float(row[split+'_main_ms'])>0
            if split=='dev':assert int(row['dev_audit_n'])==len(y)
    assert counts==package['counts']
    return dict(status='PASS',version=package['version'],fast=package['fast'],counts=counts,tasks=len(tasks),
                manifest_sha256=digest(manifest),table_sha256=digest(table_path))
