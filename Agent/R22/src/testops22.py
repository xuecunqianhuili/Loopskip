"""Scheduler-only checks. No GPU or simulator request and no changes to real work records."""
from common22 import *
import control22,ops22,jobs22

def run():
    phase_check()
    assert not ops22.placements([0],{0:11849},4250,5000,2600)
    assert ops22.placements([0],{0:11850},4250,5000,2600)==[(0,0)]
    assert ops22.placements([0,4,1],{0:5000,4:2600,1:4250},4250,5000,2600)==[(1,0)]
    assert ops22.placements([3,4],{3:22300,4:6050},14600,5000,2600)[0]==(3,4)
    assert not ops22.placements([0,4,1],{0:5000,4:-2,1:4250},4250,5000,2600)
    assert not ops22.timeout({'kind':'model','started':0},True,30000)
    assert ops22.timeout({'kind':'model','started':0},False,1300)
    assert ops22.timeout({'kind':'text','started':0},False,630)
    assert ops22.timeout({'kind':'render','started':0},False,1230)
    hits=[]
    data=jobs22.Ledger(pulse=lambda:hits.append(1))
    assert len(hits)==len(data.done)
    work=data.work
    assert len(work)==5876 and len(set(work))==len(work)
    # Only in-memory scheduling, never writing or dispatching a job.
    before=ops22.candidates(data,work,set(),{},0)
    if before:
        retry={}
        name=ops22.defer(before[0],retry,0)
        assert name==canon(jobs22.assigned(before[0])[0])
        assert all(name!=canon(k) for row in ops22.candidates(data,work,set(),retry,10) for k in jobs22.assigned(row))
        assert list(map(canon,jobs22.assigned(ops22.candidates(data,work,set(),retry,125)[0])))==[name]
        assert all(name!=canon(k) for row in ops22.candidates(data,work,{tuple(json.loads(name))},retry,250) for k in jobs22.assigned(row))
    job=control22.Supervisor.__new__(control22.Supervisor)
    job.jobs={'test':dict(kind='model',pid=os.getpid(),birth=birth(os.getpid()),device=0,collection=ident())}
    job.collection=ident()
    job.terminate('test','foreign token rejection')
    assert 'terminated' not in job.jobs['test']
    print('PASS scheduling only, cooldown, alive ownership, warm resume, headroom edges, collection',ident())
if __name__=='__main__':run()
