"""Fixed root waves, independent simulator slots and immutable branch assignments."""
from pathlib import Path
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from collections import Counter,defaultdict
import time,os,signal,json
from collect17 import (lines,save_lines,canonical,read,atomic,digest,pathof,run,load,checked)
BASE=Path('collection')
W=range(640)
def signature():
    files=('checks/native_reset.json','checks/disjoint.json','checks/model_step0.json','checks/empty_intervention.json',
           'checks/restart_collection.json','checks/assets.json','plans/roots.jsonl','plans/fit_rule.json',
           'src/collect17.py','src/env17.py','src/rootutil17.py','src/dynamic17.py','src/model_step0.py',
           'src/evalproto.py','src/eval17.py','src/schedule17.py')
    spec=dict(files={k:digest(k) for k in files},intervention='once, then P42 to original deadline',
              null='17044 %100 =0 or task minimum, j=17045%k',anchor='sha256([17043,root_key,j]) modulo segment length',
              mother='P42 with frozen R16 side output',b4='original slot, pad inactive')
    return dict(status='PASS',spec=spec,signature=canonical(spec))
def null_keys(roots):
    groups=defaultdict(list);out=set()
    for r in roots:
        k=r['root_key']
        groups[r['suite'],r['task_id']].append((int(canonical([17044,k]),16),k))
    assert len(groups)==40
    for v in groups.values():
        assert len(v)==64
        out.update({k for n,k in v if n%100==0} or {min(v)[1]})
    return out
def manifest(sig,roots):
    anchors=[];branches=[];nulls=null_keys(roots);hashes=[]
    for w in W:
        path=pathof(BASE,w,-1,'mother')
        mother=load(path,sig,w,-1,'mother')['rows']
        hashes.append(digest(path))
        for i,r in enumerate(mother):
            key=r['root_key'];root=roots[4*w+i]
            assert i==r['slot']==root['slot'] and key==root['root_key']
            n=len(r['plans']);k=min(3,n);assert k
            for j in range(k):
                lo=j*n//k;size=(j+1)*n//k-lo
                p=r['plans'][lo+int(canonical([17043,key,j]),16)%size]
                uid=p['proposal']
                assert 1<=uid<=20 and p['id']==0
                a=dict(root_key=key,wave=w,slot=i,j=j,step=p['step'])
                anchors.append(dict(**a,proposal=uid))
                jobs={'u':uid}
                if root['split']=='dev' and uid!=1:jobs['123']=1
                if key in nulls and int(canonical([17045,key]),16)%k==j:jobs['null']=0
                for kind,idx in jobs.items():
                    branches.append(dict(**a,kind=kind,id=idx,key=canonical([key,p['step'],idx,'P42',sig])))
    assert len(set(z['key'] for z in branches))==len(branches)
    save_lines('plans/anchors.jsonl',anchors);save_lines('plans/branches.jsonl',branches)
    atomic(Path('checks/mothers.json'),dict(status='PASS',signature=sig,records=hashes,roots=len(roots),
        anchors=len(anchors),branches=len(branches),counts=dict(Counter(t['kind'] for t in branches)),
        anchors_sha256=digest('plans/anchors.jsonl'),branches_sha256=digest('plans/branches.jsonl')))
    return len(anchors),len(branches)

def groups(mode):
    if mode=='mother':return {w:{(-1,'mother'):None} for w in W}
    assert mode=='branch'
    assert digest('plans/branches.jsonl')==read('checks/mothers.json')['branches_sha256']
    d={w:{} for w in W}
    for x in lines('plans/branches.jsonl'):
        group=d[x['wave']].setdefault((x['j'],x['kind']),{})
        assert x['slot'] not in group
        group[x['slot']]=x
    assert all(d.values())
    return d
def serve(p,pipes,g,mode,fd):
    import torch
    assert read('checks/collection.json')==signature()
    sig=signature()['signature']
    roots=lines('plans/roots.jsonl')
    plans=groups(mode);control=Connection(int(fd))
    control.send(('ready',None))
    while True:
        w=control.recv()
        if w is None:break
        rs=roots[4*w:4*w+4]
        mom=None if mode=='mother' else load(pathof(BASE,w,-1,'mother'),sig,w,-1,'mother')['rows']
        for (j,kind),jobs in plans[w].items():
            d=run(p,pipes,g,BASE,sig,w,rs,j,kind,jobs,mom)
            control.send(('part',(w,j,kind,d['sha256'],torch.cuda.max_memory_reserved()//2**20,torch.cuda.mem_get_info()[0]//2**20)))
        control.send(('done',w))
    control.close()

def batch(c,mode,sig):
    s=c.sup;plans=groups(mode);mother=mode=='mother'
    total=sum(map(len,plans.values()))
    complete={};stats=Counter()
    def record(w,j,kind,expected=None,mem=None):
        key=w,j,kind
        if key in complete:
            if expected:assert expected==complete[key]
            return
        f=pathof(BASE,*key)
        d=checked(f,sig,*key)
        if d is None:
            if expected:raise ValueError(('bad submission',key))
            return
        if expected:assert d['sha256']==expected
        ids=plans[w][j,kind];rows=d['rows']
        assert [r['slot'] for r in rows]==(list(range(4)) if mother else sorted(ids))
        complete[key]=d['sha256']
        stats['n']+=len(rows);stats[kind]+=len(rows)
        stats['steps']+=sum(r['steps']-r['start'] for r in rows)
        stats['anchors']+=sum(min(3,len(r['plans'])) for r in rows) if mother else 0
        if expected:
            z=dict(time=s.now(),unit=key,pid=d['pid'],gpu=d['gpu'],uuid=d['device'],n=len(rows),
                   elapsed_s=d['elapsed_s'],memory=mem,sha256=digest(f),completed=d['completed'])
            s.log('logs/collection.jsonl',z)
            s.progress(last_submission=z)
    def scan_wave(w):
        for j,k in plans[w]:
            if (w,j,k) not in complete:record(w,j,k)
        return all((w,j,k) in complete for j,k in plans[w])
    todo={w for w in W if not scan_wave(w)}
    initial=stats.copy()
    units_before=len(complete)
    workers={};active={};prev={};attempts=Counter()
    start=tick=time.time();wait=0;last_scan=last_report=0;dev={}
    name='母轨迹' if mother else '分叉'
    def report():
        nonlocal last_report
        t=time.time();last_report=t
        wall=max(.01,t-start);elapsed=max(.01,wall-wait)
        dn=stats['n']-initial['n'];rate=dn/elapsed
        left=(2560 if mother else s.S['branch_total'])-stats['n']
        q=dict(detail=name+'按原槽 B4 执行' if workers or not todo else name+'等待可用 GPU',
               quarantine=sorted(c.quarantine),group_wait_s=wait,units_done=len(complete),units_total=total,
               group_compute_s=elapsed,group_start=s.now(start),group_per_h=rate*3600,eta=None,
               eta_basis='本阶段实际吞吐，扣除无卡等待，不含后续阶段')
        if len(complete)>units_before:
            q['eta']=s.now(t+(total-len(complete))*elapsed/(len(complete)-units_before))
        if mother:q.update(mothers=stats['n'],anchors=stats['anchors'],mother_steps=stats['steps'])
        else:q.update(branches=stats['n'],suffix_steps=stats['steps'],suffix_steps_per_s=(stats['steps']-initial['steps'])/elapsed,
            main_pairs=stats['u'],dev_123=stats['123'],replayed_null=stats['null'])
        s.update(**q)
        print(s.now(),mode,stats['n'],'remaining',left,'active',active,'per hour',round(rate*3600,2),'ETA',q['eta'])
    def assign(g):
        p,pipe=workers[g]
        w=None
        if todo and dev.get(g,{}).get('free',0)>=2300 and dev[g]['temp']<84:
            used={v//16 for v in active.values() if isinstance(v,int)}
            # Preserve EGL/BDDL locality. Task priority rotates through all suites independently of outcomes.
            def priority(n):
                task=n//16
                return task!=prev.get(g),task in used,task%10,task//10,n
            w=min(todo,key=priority);todo.remove(w);prev[g]=w//16
        active[g]=p.unit='draining' if w is None else w
        p.last=time.time();c.refresh()
        pipe.send(w)
    def exit_worker(g):
        p,pipe=workers.pop(g);w=active.pop(g);pipe.close()
        r=c.finish(p,False)
        if not r['rc'] and w=='draining':
            if todo:c.cooling[g]=time.time()+90
            return
        if type(w)==int and not scan_wave(w):todo.add(w)
        if r['rc']==74 and w=='loading':c.quarantine.add(g);return
        if not c.transient(r):raise RuntimeError(('hard failure',w,r))
        key=w if isinstance(w,int) else (w,g)
        if r['rc']!=75 or type(w)==int:attempts[key]+=1
        if attempts[key]>3:raise RuntimeError(('collection retry exhausted',w,r))
        s.update(retries=s.S['retries']+1)
        c.cooling[g]=time.time()+60*2**min(2,attempts[key])
    report();s.beat()
    while todo or workers:
        t=time.time()
        if not workers:wait+=t-tick
        tick=t
        if t-last_scan>=20:
            dev=c.scan();last_scan=t
            if len(c.quarantine)==8:raise RuntimeError('all collection probes failed')
            if todo and (not workers or len(todo)>3*len(workers)):
                available=c.ready(dev,11100)
                for g in available[:max(0,min(3,len(todo)-sum(v=='loading' for v in active.values())))]:
                    a,b=Pipe()
                    p=c.spawn(mode+'_gpu'+str(g),['src/collect17.py',os.getpid(),mode,b.fileno()],g,(b.fileno(),))
                    b.close();workers[g]=(p,a);active[g]='loading'
        for g,(p,pipe) in list(workers.items()):
            if p.poll() is not None:
                exit_worker(g);continue
            if active[g]!='draining' and pipe.poll():
                try:
                    kind,v=pipe.recv();p.last=time.time()
                    if kind=='ready':
                        assert active[g]=='loading'
                        assign(g)
                    elif kind=='part':
                        w,j,k,sha,peak,free=v
                        assert w==active[g]
                        record(w,j,k,sha,dict(peak_reserved_mib=peak,free_mib=free))
                        if g in dev:dev[g]['free']=free
                    elif kind=='done':
                        assert v==active[g] and scan_wave(v)
                        assign(g)
                    else:raise ValueError(kind)
                except (EOFError,BrokenPipeError,ConnectionResetError):
                    if p.poll() is None:
                        try:p.wait(10)
                        except Exception:os.killpg(p.pid,signal.SIGTERM)
                    exit_worker(g);continue
            if time.time()-max(p.last,p.path.stat().st_mtime)>1800:
                s.log('logs/stall.jsonl',dict(time=s.now(),pid=p.pid,gpu=c.scan().get(g),wave=active[g],log=str(p.path)))
                if p.poll() is None and os.getpgid(p.pid)==p.pid:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(15)
                    except Exception:
                        if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
        if time.time()-last_report>10:report()
        if workers:time.sleep(.15)
        elif todo:time.sleep(60);last_scan=0
    report()
    assert len(complete)==total
    s.update(wait_s=s.S['wait_s']+wait,eta=None)
    s.log('logs/collection_stages.jsonl',dict(mode=mode,start=start,end=time.time(),initial=initial,final=stats,wait_s=wait))
    s.beat()
    return stats
def main(c):
    s=c.sup;info=signature()
    c.run('recheck_roots',['src/recheck_roots17.py'])
    atomic(Path('checks/collection.json'),info)
    sig=info['signature']
    assert read('checks/disjoint.json')['count']==2560
    roots=lines('plans/roots.jsonl')
    s.update(mother_total=2560,anchor_cap=7680,eta=None)
    s.phase('P42_ROLLOUT','冻结 P42 母轨迹与旁路提案')
    z=batch(c,'mother',sig)
    assert z['n']==2560
    a,b=manifest(sig,roots)
    assert z['anchors']==a
    s.progress(anchors=a,anchor_total=a,branch_total=b,eta=None)
    s.phase('BRANCH','仅干预一次，随后恢复 P42')
    k=batch(c,'branch',sig)
    assert k['n']==b and k['u']==a
    atomic(Path('checks/branches.json'),dict(status='PASS',signature=sig,counts=dict(k),
            mothers=digest('checks/mothers.json'),files={p.name:digest(p) for p in sorted((BASE/'branch').glob('*.json'))}))
    s.release('downstream')
    import downstream17
    downstream17.main(c)
