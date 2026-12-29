"""Serial assessments with GPU lease checks. Only R21B child groups can be revoked."""
import time,os,sys
from pathlib import Path
from collections import deque
import pipeline as c
from fleet import admit
from evalproto import read
def command(M,item):
    job=item['name'];args=item['args']
    M.update(stage=job,eta=None,phase_done=0,phase_total=1,rate_per_hour=None,keys_pending=1)
    prefix=item.get('timing_path')
    M.pulse()
    if prefix and (Path(prefix)/'latency.json').is_file():
        c.run(job+'_check',[*args,'--verify']);return True
    if not item.get('gpu',False):
        c.run(job,args);return True
    history={i:deque(maxlen=5) for i in range(8)};beg=time.time()
    while time.time()<M.deadline-120 and not Path('run/drain').exists():
        dev=M.capacity();ready=admit(M,dev,history,{},10,solo=True)
        if prefix:
            pin=Path(prefix)/'latency_raw/device.json'
            if pin.exists():ready=[g for g in ready if g==read(pin)['gpu']]
        M.update(eligible=ready,lease_wait_s=time.time()-beg);M.pulse()
        if not ready:
            if time.time()-beg>=item.get('optional_wait',1.e9):
                M.log('logs/skipped.jsonl',dict(stage=job,why='reserve remaining time for scored rollouts'));return True
            time.sleep(10);continue
        g=ready[0];p=c.spawn(job,args,g)
        while p.poll() is None:
            M.pulse();t=time.time();dev=M.capacity()
            d=dev.get(g,{})
            if t>M.deadline-65 or d.get('reserved') or d.get('free',99999)<max(3000,2000+d.get('r22_extra',0)) or t-p.path.stat().st_mtime>1200:
                M.log('logs/yields.jsonl',dict(time=M.bj(),pid=p.pid,job=job,dev=d));p.terminate()
            try:p.wait(12)
            except c.sp.TimeoutExpired:pass
        r=c.finish(p,False)
        if r['rc']==0:
            if prefix:c.run(job+'_check',[*args,'--verify'])
            M.update(phase_done=1,keys_pending=0);M.pulse();return True
        if not c.transient(r):raise RuntimeError(r)
        c.cooling[g]=time.time()+240
        history[g].clear()
    return False
