"""Aggregate real occupancy, not peak FLOPs. Ground the calculation in completed process and update records."""
from common13 import *
import numpy as np
from collections import defaultdict
def stamp_s(x):return datetime.datetime.fromisoformat(x).timestamp()
def lines(p):
    if not p.exists():return
    with p.open('rb') as f:
        for l in f:
            if l.endswith(b'\n'):yield json.loads(l)
def account(d):
    now=time.time()
    logs=d/'logs';r=d/'run';plan=read(d/'plans/schedule.json')
    jobs={j['pid']:j for fname in ('jobs.jsonl','ahead_jobs.jsonl') for j in lines(logs/fname)}
    for key in ['job','sidejob','ahead_job']:
        j=maybe(r/f'{key}.json')
        if j and j['pid'] not in jobs:jobs[j['pid']]=j
    budget=defaultdict(lambda:dict(seconds=0.,gpu_h=0.,starts=0,observed_peak_mib=0))
    train=[];gate=[];inputs=[]
    for j in jobs.values():
        k=j.get('kind','prefetch')
        begin=stamp_s(j['start'])
        elapsed=j.get('seconds',max(0.,now-begin))
        v=budget[k]
        v['seconds']+=elapsed;v['gpu_h']+=elapsed*len(j['device']);v['starts']+=1
        v['observed_peak_mib']=max(v['observed_peak_mib'],j.get('peak_mib',0))
        if k=='train':train.append((begin,begin+elapsed))
        if k in ['gates','g4']:gate.append((begin,begin+elapsed))
        if k in ['rms','frames','text']:inputs.append((begin,begin+elapsed))
    for v in budget.values():v['gpu_h']/=3600
    train.sort()
    if not train:return
    trace={}
    for row in lines(logs/'updates.jsonl'):trace[row['step']]=row
    current=int(maybe(r/'progress.json',{}).get('step',0))
    if not current or current not in trace:return
    assert all(i in trace for i in range(1,current+1))
    rows=[trace[i] for i in range(1,current+1)]
    active_s=sum(x['step_s'] for x in rows)
    wait_or_vae=sum(x['wait_and_encode_s'] for x in rows)
    first=train[0][0];last=train[-1][-1]
    prep_s=first-1798114080
    paused=sum(max(0.,r[0]-l[1]) for l,r in zip(train,train[1:]))
    e=maybe(r/'eval.json',{})
    events=[v for v in lines(logs/'events.jsonl') if v['stage']=='EVAL']
    timing=dict(beijing=stamp(),step=current,formal_batch=GB,jobs=budget,step_gpu_peak_allocated_mib=max(g['alloc_mib'] for x in rows for g in x['devices']),
        prep_including_gates_wait_s=prep_s,gpu_prep_active_s=sum(b-a for a,b in inputs),gate_active_s=sum(b-a for a,b in gate),first_train_start_bjt=datetime.datetime.fromtimestamp(first,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        formal_occupied_s=sum(v-u for u,v in train),train_between_processes_s=paused,
        formal_wall_s=last-first,accepted_steps_s=active_s,input_wait_including_vae_s=wait_or_vae,global_samples_per_active_s=current*GB/active_s,
        global_samples_per_formal_wall_s=current*GB/(last-first),last_100_samples_s=len(rows[-100:])*GB/sum(x['step_s'] for x in rows[-100:]),
        eval_stage=e.get('stage'),eval_wall_s=None if not events else stamp_s(e.get('time',stamp()))-stamp_s(events[0]['beijing']))
    w=np.load(d/'plans/windows.npy',mmap_mode='r')[:current]
    n=len(w.reshape(-1));num=int(w['future'].sum())
    assert sum(x['n_future'] for x in rows)==num and n==current*128
    assert (w['sc'].sum(1)==32).all()
    assert all(x['step']==i+1 and x['sample_key']==sig(list(range(i*GB,(i+1)*GB))) and x['batch_plan']==plan['sha256']['windows.npy'] for i,x in enumerate(rows))
    a=np.load(d/'plans/anchors.npy',mmap_mode='r')[:n]
    coverage=dict(positions=n,episodes=int(np.unique(w['episode']).size),future=num,repeat_fraction=1-np.unique(a).size/n,epochs=n/plan['windows'])
    details=dict(timing=timing,coverage=coverage)
    write(d/'review/account.json',details)
    print(d.name,canonical(coverage),round(timing['last_100_samples_s'],3))
if __name__=='__main__':
    for b in DOMAINS:account(OUT/b)
