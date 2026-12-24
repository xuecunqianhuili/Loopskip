"""Frozen path expansion. Physical E indices use compact 3+6+3 numbering.
Indices are identifiers only. Map them to actual module objects at binding.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
SUITES=('spatial','object','goal','long')
KEYS=tuple(product(SUITES,range(10),range(50)))
ORDER='A4 M1 A0 A1 A2 A3 VC V2 M2 M3 A5 A6 A7 A8 V1 V3 V4'.split()
SCHEDULES='44444 44444 44 22 42 24 44444 44444 44444 44444 44422 22444 44244 42224 44444 44444 44444'.split()
ACT_COUNTS=[150,150,60,36,48,48,150,150,150,150,126,126,138,114,150,150,150]
V_READ={'VC':'1234','V1':'2345','V2':'1235','V3':'1245','V4':'1246'}
def need(test,detail):
    if not test:raise ValueError(detail)
def specs():
    mat=json.loads(Path('plans/matrix.json').read_bytes())
    need(mat['H']==32 and mat['E']==10 and mat['aliases']==dict(M0='A4',V0='A4'),'aliases')
    need([x['id'] for x in mat['queue']]==ORDER and len(set(ORDER))==17,'order')
    for i,(x,seq) in enumerate(zip(mat['queue'],SCHEDULES)):
        k=x['id'];n=len(seq)
        src={'M1':'PP','M2':'PE','M3':'EP'}.get(k,'EE')
        v=6 if k=='V4' else 5 if k in V_READ else 4
        reads=[list(map(int,V_READ.get(k,'1234' if a=='4' else '34'))) for a in seq]
        need(x==dict(id=k,vision=src[0],action=src[1],kv=v,n=n,d=1/n,ka=list(map(int,seq)),read=reads,
                     vision_blocks=6*(v+1),action_blocks=ACT_COUNTS[i]),('matrix',k))
    return {x['id']:x for x in mat['queue']}
def physical(src,rounds):
    need(rounds in (2,4,5,6) and src in 'EP' and len(src)==1,'physical')
    if src=='P':
        need(rounds==4,'P requires all 30 independent blocks')
        return list(range(30))
    return [0,1,2]+[3,4,5,6,7,8]*rounds+[9,10,11]
def expected(x):
    vp=physical(x['vision'],x['kv'])
    steps=[]
    for a,reads in zip(x['ka'],x['read'],strict=True):
        ap=physical(x['action'],a)
        slots=[0,1,2]+[3+6*(s-1)+b for s in reads for b in range(6)]+[len(vp)-3+j for j in range(3)]
        need(len(slots)==len(ap)==6+6*a and slots==sorted(set(slots)) and min(slots)>=0 and max(slots)<len(vp),'slots')
        steps.append(dict(action=ap,slots=slots,vision=[vp[s] for s in slots]))
    need(len(steps)==x['n'] and len(vp)==x['vision_blocks'] and sum(len(s['action']) for s in steps)==x['action_blocks'],'count')
    return dict(vision=vp,steps=steps)
def validate_trace(x,trace):
    """Captured by hooks on real block objects and by identity of both K/V tensor objects."""
    need(trace==expected(x),('trace',x['id']))
def require_grid(x,times,deltas,d):
    # Preserve native float32 grid, cancellation in adjacent differences is intentional.
    import struct
    f=lambda v:struct.pack('f',v)
    need(len(times)==len(deltas)==len(d)==x['n'],'length')
    need(all(f(v)==f(1/x['n']) for v in d),'d')
    need(all(t>0 and dt<0 for t,dt in zip(times,deltas)),'Euler signs')
def plan():
    out=[]
    for i,(s,t,a) in enumerate(KEYS):
        out.append(dict(suite=s,task_id=t,init_state=a,wave=i//4,slot=i%4))
    return out
def check_plan(rows):
    need(len(rows)==len(KEYS)==len(set(KEYS))==2000,'size')
    for i,(r,k) in enumerate(zip(rows,KEYS)):
        need((r['suite'],r['task_id'],r['init_state'])==k and (r['wave'],r['slot'])==divmod(i,4),'order')
    need({r['wave'] for r in rows}==set(range(500)),'waves')
    for s in SUITES:
        need(sum(r['suite']==s for r in rows)==500,'suite')
        for t in range(10):
            need({r['init_state'] for r in rows if r['suite']==s and r['task_id']==t}==set(range(50)),'task')
def bind(names,topology):
    # Call only after read-only official task audit and physical device confirmation.
    need(topology and len({d['uuid'] for d in topology})==len(topology),'devices')
    rows=plan()
    for row in rows:
        w=row['wave']%len(topology);gpu=topology[w]
        name=names[row['suite'],row['task_id']]
        need(isinstance(name,str) and name and gpu['egl_uuid']==gpu['uuid'] and gpu['uuid'].startswith('GPU-'),'binding')
        row.update(task_name=name,worker=w,uuid=gpu['uuid'],egl=gpu['egl_uuid'])
    check_plan(rows)
    return rows
