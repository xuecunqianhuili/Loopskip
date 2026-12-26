"""One tick run from the active controller's progress hook. Existing controller remains lease owner."""
from progress import *
import sys,signal,subprocess
PLAN=D/'plans/scope_1900.json'
def occupied(k):
    with (RT/f'{k}.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def tick():
    from fleet import launch,scan,bj
    scope=read(PLAN)
    master=read(RT/'master.json')
    assert alive(master['pid'])
    lock=(RT/'tick.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert occupied('scope') and all(occupied(c) for c in scope['defer'])
    assert all(not (R/c/'spec.json').exists() for c in scope['defer'])
    prior=read(RT/'owners.json',{})
    queue=[c for c in scope['priority'] if not (R/c/'run.json').exists()]
    state=read(RT/'scope_tick.json',{})
    launched=state.get('launched',{})
    bench={g:'bench' for g,c in prior.items() if c=='bench'}
    dev=scan()
    allowed=[str(g) for g,d in dev.items() if str(g) not in bench and (C/f'gpu{g}.json').exists()
           and not (RT/f'quarantine{g}.json').exists() and d['temp']<83]
    owners=dict(bench)
    if queue:
        case=queue[0]
        owners.update({g:case for g in allowed})
        status=read(RT/f'status_{case}.json',{})
        if len(queue)>1 and status.get('stage')=='formal' and status.get('waves',0)>440:
            active={g for g,w in status['running'].items() if w!='draining'}
            for g in allowed:
                if g not in active:owners[g]=queue[1]
    if owners!=prior:
        write(RT/'owners.json',owners)
        with (L/'scope.jsonl').open('a') as f:print(json.dumps(dict(at=bj(),master=master['pid'],prior=prior,owners=owners)),file=f)
    for case in set(owners.values())-{'bench'}:
        if case=='P42' or occupied(case):continue
        if time.time()-launched.get(case,0)<110:continue
        proc=launch(['src/case14.py',case],L/f'{case}.log')
        launched[case]=time.time()
        with (L/'scope.jsonl').open('a') as f:print(json.dumps(dict(at=bj(),master=master['pid'],case=case,pgid=proc.pid)),file=f)
    write(RT/'scope_tick.json',dict(time=bj(),queue=queue,owners=owners,launched=launched))
if __name__=='__main__':tick()
