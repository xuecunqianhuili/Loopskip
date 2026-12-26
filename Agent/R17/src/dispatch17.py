"""Isolated engineering waves, including interruption and restart in fresh processes."""
from collect17 import smoke_base,smoke_spec,read,digest,canonical,atomic,load,pathof,Path
from collections import Counter
import time,os
def check():
    base=smoke_base()
    checks=[]
    for w in range(4):
        out=read(base/f'pass{w}.json')
        assert out['signature']==base.name and out['status']=='PASS' and out['n']==12
        for j,kind,h in [(-1,'mother',out['mother']),(1,'u',out['intervention'])]+[(j,'null',h) for j,h in enumerate(out['nulls'])]:
            assert load(pathof(base,w,j,kind),base.name,w,j,kind)['sha256']==h
        checks.append(out)
    assert len(set(v['suite'] for v in checks))==4 and checks[0]['restart']['no_duplicate'] and any(v['gripper'] for v in checks)
    atomic(Path('checks/empty_intervention.json'),dict(status='PASS',source=smoke_spec(),waves=checks,nulls=48,errors=0))
    atomic(Path('checks/restart_collection.json'),dict(status='PASS',**checks[0]['restart']))

def main(c,future,tests):
    s=c.sup;base=smoke_base();running={};tries=Counter()
    while True:
        if future.done():future.result()
        else:
            n=sum(1 for k in ('train','dev') for _ in Path('checkpoints/roots',k).glob('*.json'))
            if n>s.S['roots']:s.progress(roots=n)
        for w,(p,cut) in list(running.items()):
            if p.poll() is None:
                if time.time()-p.path.stat().st_mtime>1800:raise RuntimeError(('stalled smoke',p.path,c.scan()))
                continue
            del running[w];r=c.finish(p,False)
            if cut and r['rc']==77 and (base/'cut.json').exists():
                s.update(last_failure=None,restart_test='interrupted');continue
            if r['rc']:
                if r['rc']==74:c.quarantine.add(p.card)
                elif c.transient(r) and tries[w]<3:
                    tries[w]+=1;c.cooling[p.card]=time.time()+60*2**tries[w]
                    s.update(retries=s.S['retries']+1)
                else:raise RuntimeError(r)
            else:assert (base/f'pass{w}.json').exists();s.progress()
        todo=[w for w in range(4) if w not in running and not (base/f'pass{w}.json').exists()]
        if not todo and not running:break
        if todo:
            dev=c.scan();free=c.ready(dev)
            if not free and not running:
                if len(c.quarantine)==8:raise RuntimeError('all cards quarantined')
                s.update(detail='工程波等待显存',wait_s=s.S['wait_s']+60);time.sleep(60);continue
            for w,g in zip(todo,free):
                cut=w==0 and not (base/'cut.json').exists()
                p=c.spawn('empty%d'%w,['src/collect17.py',os.getpid(),'smoke',w,'cut' if cut else 'resume'],g)
                running[w]=(p,cut)
        s.update(detail='工程波逐位重放与中断续接',smoke_waves=4-len([i for i in range(4) if not (base/f'pass{i}.json').exists()]))
        time.sleep(6)
    check()
    s.progress(smoke_waves=4,empty_intervention='PASS',detail='空干预与重启已通过，检查全量独立根',last_failure=None)
    while not future.done():
        n=sum(1 for k in ('train','dev') for _ in Path('checkpoints/roots',k).glob('*.json'))
        if n>s.S['roots']:s.progress(roots=n)
        time.sleep(4)
    future.result()
    tests.result()
    s.release('schedule')
    import schedule17
    schedule17.main(c)
