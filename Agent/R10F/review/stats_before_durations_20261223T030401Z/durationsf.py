"""Durations from this run only. All intervals UTC, all durations seconds."""
from common import *
import datetime
def stamp(v):return datetime.datetime.fromisoformat(v).timestamp()
def lines(f):return [json.loads(x) for x in (LOG/f).read_text().splitlines() if x.strip()]
def estimate():
    hist=lines('stages.jsonl')
    runs=lines('execution.jsonl')
    wait=[dict(stage=a['stage'],start=a['utc'],end=b['utc'],seconds=stamp(b['utc'])-stamp(a['utc'])) for a,b in zip(hist,hist[1:]) if a['stage'].startswith('WAIT_')]
    assert all(a['seconds']>=0 for a in wait)
    busy=[]
    admission_receipts=[]
    for path in sorted((LOG/'eval').glob('*/*/*/execution.json')):
        r=read(path)
        start=stamp(r['utc'])
        busy.append((start,start+r['elapsed']))
        if 'launcher_sha256' in r:
            assert r['launcher_sha256']==digest(OUT/'src/rollingf.py')
            assert r['gate_sha256']==digest(C/f"restart_{r['case']}.json")
            spans=sorted((proc['start_s'],proc['end_s']) for proc in r['processes'].values())
            assert all(0<=l<=h<=r['elapsed']+.001 for l,h in spans)
            observed=0.;high=0.
            for l,h in spans:
                observed+=max(0,h-max(l,high))
                high=max(high,h)
            admission_receipts.append(dict(case=r['case'],attempt=r['attempt'],path=str(path.relative_to(OUT)),
                elapsed=r['elapsed'],worker_union_s=observed,management_s=r['elapsed']-observed,admissions=r['admissions']))
    for r in runs:
        if r['label'] in ('B1','B1_EARLY','TRAIN','DEPLOY') and not r['rc']:
            busy.append((stamp(r['started']),stamp(r['ended'])))
    merged=[]
    for a,b in sorted(busy):
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    for w in wait:
        a,b=stamp(w['start']),stamp(w['end'])
        w['concurrent_s']=sum(max(0,min(b,h)-max(a,l)) for l,h in merged)
        w['idle_wait_s']=max(0.,w['seconds']-w['concurrent_s'])
    train=[x for x in runs if x['label']=='TRAIN']
    tc=[x for x in lines('commands.jsonl') if x['label']=='TRAIN']
    span=stamp(train[-1]['ended'])-stamp(tc[0]['started'])
    ex=sum(x['elapsed'] for x in train)
    assert span+0.01>=ex and train[-1]['rc']==0
    gd=sum(x['elapsed'] for x in runs if x['label'].startswith('G3_'))
    details={}
    for case in read(OUT/'plans/design.json')['reference']+read(OUT/'plans/design.json')['formal']:
        group=read(OUT/f'results/{case}/run.json')
        gate=read(C/f'G4_{case}.json')['cases'][case]
        details[case]=dict(g4_s=gate['selfcheck_execution_s'],reused=group['reused'],interruption_s=0. if group['reused'] else group['interruption_s'],
              full_elapsed_s=0. if group['reused'] else group['full_elapsed_s'],net_execution_s=0. if group['reused'] else group['net_execution_s'])
    return dict(status='PASS',unit='s',intervals=wait,raw_wait_s=sum(x['seconds'] for x in wait),resource_wait_s=sum(x['idle_wait_s'] for x in wait),staggered=admission_receipts,
        train_interruption_s=max(0.,span-ex),train_wall_s=span,train_execute_s=ex,
        eval_interruption_s=sum(a['interruption_s'] for a in details.values()),
        g3_s=gd,g4_s=sum(a['g4_s'] for a in details.values()),cases=details,
        train_started=tc[0]['started'],train_ended=train[-1]['ended'],unclosed_attempts=len(tc)-len(train),
        definition='WAIT_ stages only after subtracting concurrent worker, training, deployment and B1 intervals. Training wall less execution includes downtime and overlap with admission waits. Missing end records cannot be counted as measured execution.')
if __name__=='__main__':
    q=estimate();save(C/'durations.json',q);print(q)
