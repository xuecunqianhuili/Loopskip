"""Offer a disjoint Shuffle shard to capacity-based workers alongside the full original queue."""
from pathlib import Path
import os,time,json,traceback,sys,contextlib
import fairb as f
from fairb import M,workers,path,commit,process,assign,tick,read,active,live
from fairlease import measure,sample,choose,GL,MODEL,write
from evalproto import atomic,canonical,digest
root=Path.cwd()
out=Path('FLEX_STATUS.json')
def state(status,hold):
    info=dict(kind='shuffle_shard',owner=os.getpid(),pid=os.getpid(),keep=[list(z) for z in sorted(hold)],at=M.bj(),status=status)
    write(f.protection,info)
def run():
    original=read(f.protection)
    if original.get('kind')=='shuffle_shard':
        assert not live(original['owner'])
    else:
        assert not live(original['owner'])
        atomic(root/'logs/incumbent_initial.json',original)
    for k in f.cases:f.proof[k]=f.evalb.signature(k,'formal')
    assert read('plans/run.json')['spec']['inference']==f.proof
    if any((root/'recordings/Shuffle').glob('wave_*.json')):return
    lead=read('FAIR_STATUS.json');assert live(lead['pid'])
    s={('Shuffle',i)for i in range(250)}
    state('active',s)
    stop=False;scan=report=0;starts={};stressed=set()
    while True:
        c=process();t=time.time()
        manager=read('FAIR_STATUS.json')
        if (not live(manager['pid']) or manager['progress_by_case'].get('Adaptive',0)>=460
                or t>=M.deadline-115 or (root/'run/finish_shard').exists()):stop=True
        remaining=s-f.done-{p.busy for p in workers.values() if p.busy}
        if stop:remaining.clear()
        assign(remaining,not stop)
        if (not remaining or stop) and not workers:break
        if t>=scan or c:
            scan=t+15
            try:
                raw=tick()
                view=f.view
                for g,d in view.items():
                    if d['free']<1200:
                        f.cool[g]=t+35
                        # Keep resident models; the latest unit finishes its current wave before any withdrawal.
                        q=[p for p in workers.values() if not p.exit and (p.card==g or g in p.gl)]
                        if q and g in stressed:
                            p=max(q,key=lambda p:p.t0)
                            if not getattr(p,'retire',False):M.log('logs/soft_pressure.jsonl',dict(at=M.bj(),gpu=g,pid=p.pid,free=d['free']))
                            p.retire=True
                        stressed.add(g)
                    else:stressed.discard(g)
                if not stop and len(remaining)>sum(not p.ready for p in workers.values()):
                    blocked={g for g,at in f.launches.items()if t-at<15}
                    for _ in range(len(remaining)-sum(not p.ready for p in workers.values())):
                        ticket=choose(view,blocked,f.cool)
                        if not ticket:break
                        f.start(ticket,'Shuffle')
                        blocked.add(ticket.card);view=measure()
                f.view=view
            except Exception:M.log('logs/shard_issues.jsonl',dict(at=M.bj(),error=traceback.format_exc()))
        if t-report>=5 or c:
            report=t;write(out,dict(pid=os.getpid(),at=M.bj(),ts=t,active=active(),done=len(f.done),capacity=f.view))
        time.sleep(.2)
    for ticket in f.retired:ticket.release()
    state('returned',set())
    write(out,dict(pid=os.getpid(),at=M.bj(),ts=time.time(),active={},done=len(f.done),capacity=f.view,returned=True))
if __name__=='__main__':run()
