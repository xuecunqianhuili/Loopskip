"""Recovery, quota and scope tests on ordinals alone. Never create a scene or a score."""
from base19 import *
import dev200 as dev
import sys,fcntl
from unittest.mock import patch
from collections import Counter

def startup():
    dev.goal()
    state=read(dev.PUB)
    check(state.get('split')==SPLIT and state.get('denominator')==200,'protocol scope')
    items=list(dev.tasks(set()))
    check(len(items)==len({tuple(q.values()) for q in items})==800,'ceiling')
    check(Counter(q['case'] for q in items)=={c:200 for c in CASES},'per-path target')
    check(all(q['stop']==q['start']+1 and q['start']==i//400 and q['cell']==i//2%100 and
              q['case']==dev.PAIRS[(i//200)%2][i%2] for i,q in enumerate(items)),'matched order')
    failures=0
    for bad in [{('F60',0,2)},{('P42',100,0)},{('F10850',1,0)}]:
        try:list(dev.tasks(bad))
        except ValueError:failures+=1
    for bad in [dict(domain='robotwin',stage='gate'),dict(domain='robotwin',stage='score',case='P42',cell=0,start=0,stop=10),dict(domain='robotwin',stage='timing')]:
        try:dev.envelope(bad)
        except (ValueError,KeyError):failures+=1
    check(failures==6,'retired jobs admitted')
    done=set()
    for i,x in enumerate(items):
        check(next(dev.tasks(done))==x,'restart')
        done.add((x['case'],x['cell'],x['start']))
    check(not list(dev.tasks(done)),'no automatic expansion')
    if state['status']=='READY':dev.lock_split()
    else:
        import tick
        g=dict(id=6,uuid='fixture')
        check(not any(x['domain']=='robotwin' for x in tick.candidates(g,[],[])),'pending cannot run')
    return sig(items)
def tests():
    order=startup()
    fresh=subprocess.check_output([sys.executable,'-B',__file__,'startup'],text=True).strip()
    check(order==fresh,'restart identity')
    with tempfile.TemporaryDirectory(dir=A/'tmp') as d:
        fake=Path(d)/'robotwin_dev200_v1.lock'
        with patch.object(dev,'LOCK',fake),patch.object(dev,'envelope'),patch.object(dev,'peer_services',return_value=[]):
            j=dict(domain='robotwin')
            with dev.quota(j):
                try:
                    with dev.quota(j):raise AssertionError('parallel service')
                except BlockingIOError:pass
            with dev.quota(j) as locks:check(len(locks)==1,'release')
        with patch.object(dev,'LOCK',fake),patch.object(dev,'envelope'),patch.object(dev,'peer_services',return_value=[1]):
            try:
                with dev.quota(j):raise AssertionError('ignored peer')
            except BlockingIOError:pass
    data=dict(result='PASS',split=SPLIT,scored=False,time=now(),scope='ordinal scheduling only',
              paths=4,per_path=200,ceiling=800,per_pass=400,restart_points=801,fresh_process_matches=True,
              rejected_invalid=6,peer_and_quota_exclusion=True,plan_order_sha256=order,goal=sha(dev.GOAL),
              code={str(p.name):sha(p) for p in [Path(dev.__file__),A/'src/tick.py',A/'src/jobs19.py',A/'src/episodes19.py']})
    write(A/'checks/robotwin/queue.json',data)
    print('PASS Dev200, 801 interruption boundaries, cold process, quota and retired retry rejection')
if __name__=='__main__':
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','no GPU')
    if len(sys.argv)>1:print(startup())
    else:tests()
