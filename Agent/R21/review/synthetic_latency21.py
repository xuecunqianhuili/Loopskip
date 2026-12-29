"""Exercise the paired-summary logic entirely on synthetic in-memory clock values."""
import contextlib, io, tempfile
from pathlib import Path
from unittest.mock import patch
from collections import Counter

import numpy as np
import latency21 as L
from budget21 import deck

proto=dict(rounds=120,warmup=20,seed=42,bootstrap=20000,counts=[3000,5000,2000],eta=0.)
manifest=L.read(L.INPUT_PLAN)['spec']['inputs']
real_read=L.read
def read(path):
    if path==L.D/'plans/deployment.json':return proto
    return real_read(path)


def samples(j,phase):
    row=manifest[j]
    draw=int(deck(L.key(row),proto['counts'])[0])
    assert draw==L.first_draw(row,proto['counts'])
    u=1+j%20
    adaptive=[39,42,45][j%3]
    g=.1 if j%2 else -.1
    budgets=dict(F60=60,P42=42,**{'BS2-42':42},R17=42,Adaptive=adaptive,Shuffle=draw,**L.FORCED)
    values=[]
    for i,k in enumerate(L.order(j)):
        a=1+i*10000000
        b=a+100000+200*j+1000*L.CASES.index(k)
        count=budgets[k]
        path={'P42':0,'BS2-42':1,'F60':'F60'}.get(k,{39:u+20,42:u if g>0 else 0,45:u+40}[count if count!=60 else 42])
        slots=L.LOGICAL21[path] if type(path)==int else [list(range(30))]*2
        hashes={k:'TEST' for k in ('command','normalized','physical','features','scores','hidden')}
        v=dict(start_ns=a,end_ns=b,ms=(b-a)*1e-6,case=k,calls=count,path_id=path,slots=slots,
               args_sha256=['TEST'],hashes=hashes,U=list(L.PATHS[u]) if k in L.DYNAMIC else None)
        if k in L.DYNAMIC:v.update(routing=dict(proposal=u,gate=g,gap=.1,score=.2))
        if k in L.NEW:v.update(adaptive=adaptive,q=[float(adaptive==39),max(g,0.),float(adaptive==45)])
        if phase=='replay':
            host='input lookup noise_draw gripper final_sync return_cpu'.split()
            stream='vae state_minmax proprio vision_prepare attention_mask vision_prefill scheduler action_context inverse_minmax 1.update 2.update return_cpu'.split()
            if k in L.DYNAMIC:
                host+=['path_host_wait','path_dispatch']
                stream+='pool normalize selector gate path_copy dispatch'.split()
            if k in L.NEW:stream+=['budget']
            v.update(cpu_ns=[[label,a+1,b-1] for label in host],cuda_ms=[[label,0.001*t] for t,label in enumerate(stream)],
                     states=['TEST','TEST'],velocities=['TEST','TEST'])
        values.append(v)
    return values


with tempfile.TemporaryDirectory(prefix='synthetic-clock-',dir=L.D/'tmp') as tmp:
    root=Path(tmp)
    res=root/'results'
    folder=res/'latency_raw/0'
    folder.mkdir(parents=True)
    sig=L.canonical(proto)
    uuid=L.MAP[0]['visible']
    pick=dict(gpu=0,uuid=uuid,signature=sig)
    for name in ('device','selected'):L.atomic(folder.parent/(name+'.json'),pick)
    for phase in ('plain','replay'):
        warm=folder/f'SYNTHETIC_{phase}_warm.json'
        L.atomic(warm,dict(signature=sig,uuid=uuid,phase=phase,rounds=[samples(i,phase) for i in range(20)]))
        for j,row in enumerate(manifest):
            r=dict(signature=sig,phase=phase,j=j,session='SYNTHETIC',uuid=uuid,warm_sha256=L.digest(warm),
                   input=row['input_sha256'],samples=samples(j,phase),
                   load=dict(visible=uuid,util_percent=0,used_mib=0,available_mib=0,pids=[]),
                   device='SYNTHETIC A800 CLOCK TEST ONLY',pid=0,load_round=j,
                   input_key={k:row[k] for k in ('wave','slot','suite','task_id','episode')})
            L.atomic(folder/f'{phase}_{j:03d}.json',dict(record=r,sha256=L.canonical(r)))
    with patch.object(L,'read',read),patch.object(L,'protocol',lambda stage:proto),patch.object(L,'region',lambda stage:root),patch.object(L,'locked_inputs',lambda:({'b1':manifest},{})):
        with contextlib.redirect_stdout(io.StringIO()):
            L.publish('formal',0)
        got=L.verify()
        assert len(got['cases'])==9 and len(got['extra']['R17'])==8
        assert {k:v['n'] for k,v in got['by_tier']['Adaptive'].items()}==dict.fromkeys(['39','42','45'],40)
print('PASS synthetic CPU timing audit, raw/replay consistency, all 72 paired intervals, 120 first-draw checks and idempotent summary reload. No B1 timing measured.')
