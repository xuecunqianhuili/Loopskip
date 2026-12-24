"""Summarize only completed monitor intervals, with the same schedule mixture as reference."""
import json,math,statistics,sys
from pathlib import Path
from collections import defaultdict,Counter
T=Path(__file__).resolve().parent
def load(p):
    return [json.loads(line) for line in p.open() if line.endswith('\n')]
def total(r):
    return r['local']+.5*r['end']+.1*r['grip']+.5*r['anchor']
def mean(rows,key=total):
    return round(statistics.fmean(key(r) for r in rows),6)
def process():
    events=[e for e in load(T.parent/'logs/health.jsonl') if e['name']=='train' and 'update' in e]
    dest=T/'intervals.jsonl'
    done={m['ts'] for m in load(dest)} if dest.exists() else set()
    rec=load(T/'checkpoints'/'metrics.jsonl')
    reference=defaultdict(list)
    for r in rec[2170:4340]:
        reference[r['schedule']].append(r)
    baseline={k:mean(v) for k,v in reference.items()}
    prev={}
    for e in events:
        first=prev.get(e['run'],json.loads((T.parent/f"raw/run_{e['run']}.json").read_text())['baseline'])
        end=e['update']
        prev[e['run']]=end
        if end<=first or e['ts'] in done:continue
        rows=rec[first:end]
        assert rows[0]['update']==first+1 and rows[-1]['update']==end
        avg=mean(rows)
        compare=mean(rows,lambda r:baseline[r['schedule']])
        result=dict(ts=e['ts'],time_utc=e['utc'],run=e['run'],start=first+1,update=end,loss=avg,
            loss_vs_epoch2_same_mix=round(avg/compare,4),epoch2_same_mix=compare,
            grad_max=round(max(r['grad_norm'] for r in rows),5),
            clipped=sum(r['grad_norm']>1. for r in rows),peak_mib=max(r['peak_mib'] for r in rows),
            measured_sec_per_update=mean(rows,lambda r:r['seconds']),finite=e['bad_loss_or_grad']==0,
            **{k:mean(rows,lambda x:x[k]) for k in ['local','end','grip','anchor','grad_norm']})
        print(json.dumps(result),flush=True)
        with dest.open('a') as f:print(json.dumps(result),file=f)
if __name__=='__main__':process()
