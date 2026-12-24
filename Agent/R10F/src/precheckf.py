"""Run only the still-missing non-scoring G4 checks while another group awaits its assigned GPU(s)."""
from common import *
from launch10 import RUN,invoke,log as receipt
from monitor09 import resources
from devices import now
import fcntl,time
def pick():
    stages=read(LOG/'stagef.json')['stage']
    if not stages.startswith(('WAIT_HISTORY','WAIT_EVAL_')):return
    design=read(OUT/'plans/design.json')
    schedule=read(OUT/'plans/waves.json')['protocol']
    order=design['reference']+design['formal']
    ids=schedule['repeat']
    assert [schedule['waves'][w]['gpu'] for w in ids]==list(range(8))
    available=resources()['eligible']
    if not available:return
    active=[case for case in order if not (C/f'G4_{case}.json').exists()]
    # Current group always has priority. Leave all formal jobs exclusively to the signed supervisor.
    if len(active)<2 or (C/f'repeat_{active[0]}.json').exists():return
    for case in active:
        if (C/f'repeat_{case}.json').exists():continue
        if any(C.glob(f'repeat_{case}_failure_*.json')):raise RuntimeError('G4 discrepancy')
        for stage,group in [('repeatA',ids[:4]),('repeatA',ids[4:]),('repeatB',ids)]:
            saved=[w for w in ids if (C/f'repeat/{case}/{stage}/wave_{w:03d}.json').exists()]
            missing=[w for w in group if w not in saved]
            if not missing:continue
            new=[w for w in missing if schedule['waves'][w]['gpu'] in available]
            if not new:break
            if case==active[0]:return
            return dict(case=case,stage=stage,new=new,saved=saved,priority=active[0],ready=available)
def work():
    import evalf as ef
    with (RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk);ef.recover_orphans()
        pl=ef.verified()
        assert read(C/'engineering.json')['status']=='PASS' and read(C/'eval_prepared.json')['plan_sha256']==digest(ef.EVAL_PLAN)
        d=pick()
        if not d:return
        case,st,ws=d['case'],d['stage'],d['new']
        assert case in ef.CASES and st in ('repeatA','repeatB') and not (ef.RESULTS/case/'run.json').exists()
        meta=ef.spec(case,pl)
        ef.atomic(ef.RESULTS/case/'spec.json',meta)
        if st=='repeatB':
            for w in pl['protocol']['repeat']:ef.committed(case,'repeatA',meta,pl,w)
        signed=read(ef.EVAL_PLAN)['adapter_sha256']
        old={w:digest(ef.wave_path(case,st,w)) for w in d['saved']}
        assert not any(ef.wave_path(case,st,w).exists() for w in ws)
        receipt('g4_precheck.jsonl',dict(**d,utc=now(),pid=os.getpid(),signature=signed,src=digest(__file__)))
        ef.launch(case,st,sorted(d['saved']+ws),pl,lk.fileno())
        for w in ws:ef.committed(case,st,meta,pl,w)
        assert all(digest(ef.wave_path(case,st,w))==v for w,v in old.items())
        ef.progress(case,st,pl['protocol']['repeat'],ef.span(case,st))
        print('G4 non-scoring checks',case,st,ws,flush=True)
def monitor():
    with (RUN/'precheck.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (C/'G4.json').exists():
            if read(LOG/'stagef.json')['stage'] in ('BLOCKED','COMPLETE'):return
            d=pick()
            if d:
                e=os.environ.copy();e.pop('CUBLAS_WORKSPACE_CONFIG',None)
                rc=invoke([e['EASY'],'src/precheckf.py','run'],e,'G4_PREP',lk.fileno())
                if rc not in (0,75):raise RuntimeError(rc)
            time.sleep(62)
if __name__=='__main__':
    if sys.argv[1:]==['monitor']:monitor()
    elif sys.argv[1:]==['run']:work()
    else:print(pick())
