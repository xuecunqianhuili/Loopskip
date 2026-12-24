"""Compare all ranks, all steps, then compare the complete terminal checkpoints."""
from state09 import *
import subprocess

def interrupt(path):
    assert path.is_relative_to(C)
    prev=digest(path)
    tmp=path.with_suffix(f'.{time.time_ns()}.tmp')
    # Fail a real torch.save midstream while writing in the same directory.
    code="""import os,sys,torch
class Partial:
    def __init__(self):self.f=open(sys.argv[2],'xb')
    def write(self,data):
        self.f.write(data)
        if self.f.tell()>65536:
            self.f.flush()
            os.fsync(self.f.fileno())
            os._exit(79)
        return len(data)
    def flush(self): self.f.flush()
torch.save(torch.load(sys.argv[1],map_location='cpu',weights_only=True,mmap=True),Partial())
"""
    p=subprocess.run([sys.executable,'-c',code,str(path),str(tmp)])
    assert p.returncode==79 and tmp.stat().st_size<path.stat().st_size
    assert digest(path)==prev
    obj=verified(path)
    return dict(status='PASS',step=obj['step'],path=str(path),sha256=prev,partial=str(tmp),bytes=tmp.stat().st_size,exitcode=p.returncode)

from train10 import validate10,START,M
def verify(root):
    a=root/'continuous';b=root/'split'
    crash=read(b/'interrupted.json')
    assert crash['status']=='PASS' and crash['step']==6516 and crash['exitcode']==79
    assert read(b/'reload.json')['start']==6516 and read(b/'reload.json')['pid']!=read(b/'half.json')['pid']
    assert read(a/'continuous_start.json')['resumed']==read(b/'half_start.json')['resumed']
    hashes={}
    for r in range(8):
        hashes[r]=[]
        for t in range(6511,6523):
            name=f'trace_{r}_{t:05d}.json'
            x,y=read(a/name),read(b/name)
            assert x==y,(r,t,x,y)
            hashes[r].append(canonical(x))
    u,v=[verified(p/'step_06522.pt') for p in (a,b)]
    terminal={}
    for k in u:
        if k in ('pids','elapsed'):continue
        terminal[k]=hashstate(u[k])
        assert terminal[k]==hashstate(v[k]),k
    save(C/'G3.json',dict(status='PASS',manifest=digest(M),root=str(root),traces=hashes,terminal=terminal,interrupt=crash,
        complete=read(a/'continuous.json'),reload=read(b/'reload.json'),world=8))
    print('G3 PASS',root)
if __name__=='__main__':
    p=Path(sys.argv[2])
    if sys.argv[1]=='interrupt':save(p/'split/interrupted.json',interrupt(p/'split/step_06516.pt'))
    else:verify(p)
