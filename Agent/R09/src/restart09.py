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

def verify(root):
    cfg=read(OUT/'plans/manifest.json')
    results={}
    for arm in ['C','F']:
        a=root/arm/'continuous'
        b=root/arm/'split'
        crash=read(b/'interruption.json')
        assert crash['status']=='PASS' and crash['step']==6
        assert read(b/'reload.json')['started_step']==6 and read(b/'reload.json')['step']==12
        assert read(b/'reload.json')['pid']!=read(b/'half.json')['pid']
        traces={}
        for rank in range(cfg['world']):
            signatures=[]
            for t in range(1,13):
                fname=f'trace_{rank}_{t:02d}.json'
                x,y=read(a/fname),read(b/fname)
                assert x==y,(rank,t,x,y)
                signatures.append(canonical(x))
            traces[rank]=signatures
        u,v=[verified(p/'step_00012.pt') for p in (a,b)]
        for state in (u,v):validate(state,contract(arm),12)
        checks={}
        for k in u:
            if k in ('pids','elapsed'):continue
            checks[k]=hashstate(u[k])
            assert checks[k]==hashstate(v[k]),(arm,k)
        results[arm]=dict(continuous=read(a/'continuous.json'),restored=read(b/'reload.json'),interruption=crash,
            traces=traces,final_states=checks)
    save(C/'G4.json',dict(status='PASS',root=str(root),world=cfg['world'],groups=results,strict=True))
if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='interrupt':
        save(root/'interruption.json',interrupt(root/'step_00006.pt'))
    else:verify(root)
