"""Use audited admission-only entry, preserving original worker and multi-process semantics."""
import os,time
from multiprocessing import Pipe
import pipeline as c
from evalproto import read,digest,canonical
def create(M,ticket,case):
    j=read('checks/dispatch_entry.json')
    assert canonical(j['spec'])==j['signature'] and digest('src/entry_fair.py')==j['spec']['entry']
    assert digest('src/evalb.py')==j['spec']['base'] and read('plans/deployment.json')['signature']==j['spec']['deployment']
    a,b=Pipe()
    os.environ['R21B_EGL_GPUS']=','.join(map(str,ticket.gl))
    try:p=c.spawn('formal',['src/entry_fair.py','formal',time.time_ns(),os.getpid(),b.fileno(),case],ticket.card,(b.fileno(),))
    finally:os.environ.pop('R21B_EGL_GPUS',None)
    M.log('logs/placement.jsonl',dict(at=M.bj(),stage='formal',pid=p.pid,gpu=ticket.card,render=ticket.gl,entry=j['signature'],lease_id=ticket.id))
    p.gl=ticket.gl
    b.close();p.pipe=a;p.ready=False;p.busy=None;p.exit=False;p.lastjob=None
    return p
