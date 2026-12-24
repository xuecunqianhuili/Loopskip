"""Admit individual self-check workers in place. No changes to fixed waves, signed executor or formal scoring."""
from launch10 import log as record, RUN, invoke
from common import *
import os,time,sys,fcntl
from devices import now
from monitor09 import resources
def candidate():
    plan=read(OUT/'plans/design.json')
    for case in plan['reference']+plan['formal']:
        path=C/f'G4_{case}.json'
        if not path.exists():break
        assert read(path)['status']=='PASS'
    else:return 'done'
    if (C/f'repeat_{case}.json').exists() or not (OUT/'results'/case/'spec.json').exists():return
    if any(C.glob(f'repeat_{case}_failure_*.json')):raise RuntimeError('self-check mismatch')
    schedule=read(OUT/'plans/waves.json')['protocol']
    ids=schedule['repeat']
    assert [schedule['waves'][w]['gpu'] for w in ids]==list(range(8))
    ready=resources()['eligible']
    for st,seq in [('repeatA',ids[:4]),('repeatA',ids[4:]),('repeatB',ids)]:
        def exists(w):
            return (C/f'repeat/{case}/{st}/wave_{w:03d}.json').is_file()
        missing=[w for w in seq if not exists(w)]
        if not missing:continue
        new=[w for w in missing if schedule['waves'][w]['gpu'] in ready]
        if not new or len(new)==len(missing):return
        saved=[w for w in ids if exists(w)]
        return dict(case=case,stage=st,new=new,saved=saved,missing=missing,ready=ready)
def dispatch():
    import evalf as ef
    with (RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk);ef.recover_orphans()
        pl=ef.verified()
        d=candidate()
        if not isinstance(d,dict):return
        c,st,ws=d['case'],d['stage'],d['new']
        assert c in ef.CASES and st in ('repeatA','repeatB')
        assert all(read(C/f'G4_{z}.json')['status']=='PASS' for z in ef.CASES[:ef.CASES.index(c)])
        meta=ef.spec(c,pl)
        assert meta==read(ef.RESULTS/c/'spec.json')
        if st=='repeatB':
            for w in pl['protocol']['repeat']:ef.committed(c,'repeatA',meta,pl,w)
        saved={w:digest(ef.wave_path(c,st,w)) for w in d['saved']}
        assert not any(ef.wave_path(c,st,w).exists() for w in ws)
        record('g4_dispatch.jsonl',dict(**d,utc=now(),pid=os.getpid(),signature=read(ef.EVAL_PLAN)['adapter_sha256'],src=digest(__file__)))
        ef.launch(c,st,sorted(d['saved']+ws),pl,lk.fileno())
        for w in ws:ef.committed(c,st,meta,pl,w)
        assert all(digest(ef.wave_path(c,st,w))==v for w,v in saved.items())
        ef.progress(c,st,pl['protocol']['repeat'],ef.span(c,st))
        print('completed fixed self-check wave(s)',c,st,ws,flush=True)
def monitor():
    with (RUN/'g4dispatch.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (C/'G4.json').exists():
            s=read(LOG/'stagef.json')['stage']
            if s in ('COMPLETE','BLOCKED'):return
            if s.startswith('WAIT_HISTORY') or s.startswith('WAIT_EVAL_'):
                d=candidate()
                if d=='done':return
                if d:
                    env=os.environ.copy();env.pop('CUBLAS_WORKSPACE_CONFIG',None)
                    rc=invoke([env['EASY'],'src/g4dispatch.py','selfcheck'],env,'G4_DISPATCH',lk.fileno())
                    if rc not in (0,75):raise RuntimeError(rc)
            time.sleep(66)
if __name__=='__main__':
    if sys.argv[1:]==['selfcheck']:dispatch()
    elif sys.argv[1:]==['monitor']:monitor()
    else:print(candidate())
