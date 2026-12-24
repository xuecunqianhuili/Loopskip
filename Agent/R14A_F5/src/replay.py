"""Historical F5 B4 replay on each admitted physical GPU. No score is written."""
import os,sys,signal,fcntl
from pathlib import Path
import workerf as wf
from protocolf import *
from devices import require, occupancy, env_for, rendering
D=Path(os.environ['R14ROOT'])
CS=D/'checks'
pl=read(D/'plans/waves.json')
p=pl['protocol']
meta=read(CS/'protocol.json')['spec']
assert meta==read(RESULTS/'F5_42/spec.json') and canonical(p)==meta['protocol_sha256']
def receipt(g,w):
    return CS/f'transfer/gpu{g}/wave_{w:03}.json'
def compare(g,w):
    x=read(receipt(g,w))
    old=read(REC/f'F5_42/wave_{w:03}.json')
    assert x['execution']['physical']==p['topology'][g]
    assert x['execution']['signature']==meta and x['source']==digest(__file__)
    pair=[]
    for a in (x,old):
        assert canonical(a['rows'])==a['sha256']
        wave=p['waves'][w]
        validate(a['rows'],meta,wave,p['topology'][wave['worker']])
        timing(a['rows'])
        pair.append(canonical([{k:v for k,v in strip_times(r).items() if k!='physical'} for r in a['rows']]))
    assert pair[0]==pair[1],(g,w,pair)
    return dict(wave=w,gpu=g,raw_sha256=digest(receipt(g,w)),matched_sha256=pair[0],history_sha256=old['sha256'])
def gate(g):
    evidence=[compare(g,w) for w in [0,62]]
    atomic(CS/f'gpu{g}.json',dict(status='PASS',device=p['topology'][g],signature=meta,evidence=evidence))
def replay(g,waves):
    lock=open(D/f'runtime/gpu{g}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert set(waves)<=set(p['repeat'])
    os.environ.update(env_for([g]))
    before=occupancy(g)
    print(now(),g,before)
    assert before['available_mib']>=10800
    wf.C=CS
    wf.REC=D/'recordings'
    import torch
    require(g)
    rendering()
    from inference import Resident
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    assert digest(model_path('F5'))==meta['model_sha256']
    policy=Resident('F5_42',model_path('F5'),8,8,5,noise_seed=42)
    server=wf.make_server(policy)
    journal=wf.Journal(D/'logs/replay',g)
    journal.event('startup',device=before)
    with wf.clients(journal) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),clients=[proc.pid for proc in procs],physical=p['topology'][g],signature=meta,before=before)
        for w in waves:
            path=receipt(g,w)
            wave=p['waves'][w]
            if not path.exists():
                t0=time.monotonic()
                top=p['topology'][wave['worker']]
                journal.event('start',wave=w)
                rows=wf.execute(server,meta,top,wave,pipes,wf.save_inputs if w==0 else None,torch.cuda.synchronize,journal)
                atomic(path,dict(rows=rows,sha256=canonical(rows),source=digest(__file__),execution=dict(info,topology=top),
                  wave_s=time.monotonic()-t0,end=now(),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                  reserved_MiB=torch.cuda.max_memory_reserved()/2**20,after=occupancy(g)))
            print(now(),compare(g,w))
            if w==62:gate(g)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,wf.controlled_exit)
    replay(int(sys.argv[1]),list(map(int,sys.argv[2:])))
