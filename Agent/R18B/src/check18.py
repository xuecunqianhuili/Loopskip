"""Cold-load and replay exactly the same numerical proof on each assigned GPU."""
import fcntl, os, traceback
import torch
from evalproto import D, P, BASE14, digest, make, read, region, atomic, require, occupancy
from dynamic18 import Dynamic
from step18 import prove, source, INPUT


@torch.inference_mode()
def certify(p,stage,g):
    check=region(stage)/'checks'
    base=D/'checks/model_step0.json'
    old=read(base)
    assert old['source']==source() and old['status']=='PASS'
    proof=prove(p,g)
    if old!=proof:
        atomic(check/f'device_mismatch_{g}_{os.getpid()}.json',proof)
        print('cross-device proof drift',g,flush=True)
        raise SystemExit(74)
    anchor=check/'anchor.json';card=check/f'gpu{g}.json'
    with (check/'anchor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        signature=make(stage)
        atomic(anchor,dict(status='PASS',signature=signature,fixture=digest(INPUT),
              reference=digest(BASE14/'checks/actual_trace.json'),step0=digest(base),proof=proof))
        atomic(card,dict(status='PASS',device=P['topology'][g],signature=signature,anchor_sha256=digest(anchor)))
    print('R18B cold B1/B4 heads, slots, static outputs and cross-device proof PASS',card,flush=True)
    return card


@torch.inference_mode()
def main():
    g=int(os.environ['R08_GPU'])
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    certify(Dynamic(D/'weights/router.pt'),'formal',g)
    print('peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)

if __name__=='__main__':
    try:main()
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            traceback.print_exc()
            raise SystemExit(75)
        raise
