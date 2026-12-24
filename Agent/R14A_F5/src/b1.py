"""Interleaved B1 timing in a single F5 process. Usage after lock-in: python src/b1.py GPU."""
from pathlib import Path
import fcntl, hashlib, json, os, sys, time
import numpy as np
from common import read, digest
from devices import env_for, require, occupancy, now

D=Path(__file__).resolve().parents[1]
OBS=D/'checks/b1_inputs.npz'
DEST=D/'results/b1_raw.json'
HIST=D.parent/'R10F/recordings/F5_42/wave_000.json'
ORDER=['F36','X30','R30','E30','L30','K11','B30','F150','X138','R138']


def commit(dest,data):
    assert not dest.exists()
    tmp=dest.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    assert read(tmp)==data
    os.replace(tmp,dest)
    fd=os.open(dest.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def cases():
    winners,sig={},{}
    for n in (2,5):
        f=D/f'plans/locked_N{n}.json'
        h=digest(f)
        assert h==f.with_suffix('.sha256').read_text().split()[0]
        sig[f.name]=h
        winners.update(read(f)['winner'])
    assert set(winners)=={'X30','R30','X138','R138'}
    return {c:c+'_'+winners[c] if c in winners else c for c in ORDER},sig


def inputs():
    with np.load(OBS,allow_pickle=False) as ar:
        values=[(x,y,s,str(t)) for x,y,s,t in zip(*(ar[k] for k in ('agentview','wrist','states','tasks')),strict=True)]
    assert len(values)==4
    for (x,y,s,t),row in zip(values,read(HIST)['rows'],strict=True):
        assert hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()==row['first_frame_sha256']
    return values


def probe(g):
    x=occupancy(g)
    x.update(utc=now(),cpu_load=list(os.getloadavg()))
    return x


def run(g):
    os.environ.update(env_for([g]))
    pre=probe(g)
    print(pre)
    if pre.get('available_mib',0)<8500:raise SystemExit(75)
    require(g)
    import torch
    available,total=torch.cuda.mem_get_info()
    if available < (6350+2048)*2**20:raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(6350*2**20/total,0)
    from paths14 import Resident, DEFAULT_PROMPT, SHA, WEIGHT, pool, plan_for
    from adapter.eval_libero import to_libero_actions,format_views
    step=read(D/'checks/step0.json')
    assert step['status']=='PASS' and step['paths_sha256']==digest(D/'src/paths14.py')
    assert digest(WEIGHT)==step['model']==SHA
    assert torch.cuda.device_count()==1 and os.environ['WAM_EVAL_GRAPHS']=='0'
    routes,locks=cases()
    data=inputs()
    clock=time.perf_counter_ns
    readings=dict(start=now(),gpu=g,uuid=pre['visible'],egl=pre['egl'],pgid=os.getpgrp(),pid=os.getpid(),
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),loads=[pre],
                  routes=routes,locks=locks,model=SHA,observations_sha256=digest(OBS),order=ORDER,
                  action_noise=42,graph=False,source=digest(__file__),paths=step['paths_sha256'],
                  observations='F5_42 wave 0 slots 0 to 3 repeated cyclically at B1',
                  host_ns='before format_views, inputs synchronized, plan synchronized, LIBERO commands synchronized',
                  cuda_ms='Cumulative times from policy.prefill start through VAE, video and conditioning, denoising, inverse Min-Max',
                  samples=[])
    p=Resident()
    events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    expected={}

    @torch.inference_mode()
    def request(case,j):
        route=routes[case]
        p.set_route(route)
        index=j%4
        a,w,s,t=data[index]
        torch.cuda.synchronize()
        t0=clock()
        args=p.inputs(format_views((a,w))[None],torch.as_tensor(s)[None],[DEFAULT_PROMPT.format(task=t)])
        torch.cuda.synchronize()
        t1=clock()
        pred=p.plan(args,events)
        torch.cuda.synchronize()
        t2=clock()
        cmd=to_libero_actions(pred[0].cpu().numpy())
        torch.cuda.synchronize()
        t3=clock()
        assert cmd.shape==(8,7) and np.isfinite(cmd).all()
        assert [s for s,_ in p.calls]==sum(plan_for(route)['steps_slots'],[])
        sig=hashlib.sha256(cmd.tobytes()).hexdigest()
        assert expected.setdefault((case,index),sig)==sig
        readings['samples'].append(dict(case=case,round=j,input=index,host_ns=[t0,t1,t2,t3],
            cuda_ms=[events[0].elapsed_time(e) for e in events[1:]],command=sig))

    for j in range(-20,100):
        if j%10==0:
            print(now(),'B1 round',j,flush=True)
            readings['loads'].append(probe(g))
        for c in ORDER if j%2==0 else reversed(ORDER):
            request(c,j)
    readings['loads'].append(probe(g))
    readings.update(end=now(),status='PASS',peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                    reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    commit(DEST,readings)
    print('B1 static complete',now(),flush=True)
    timing=D/'results/b1_router_raw.json'
    if not timing.exists():
        from torch import nn
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1405)
            model=nn.Sequential(nn.Linear(7176,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,6))
        fingerprint=hashlib.sha256(b''.join(p0.detach().numpy().tobytes() for p0 in model.parameters())).hexdigest()
        model.eval().requires_grad_(False).to(p.device)
        samples=[]
        with torch.inference_mode():
            for j in range(-20,100):
                a,w,s,t=data[j%4]
                args=p.inputs(format_views((a,w))[None],torch.as_tensor(s)[None],[DEFAULT_PROMPT.format(task=t)])
                frame=p.prefill(args,features=True)
                torch.cuda.synchronize()
                start=clock()
                x=pool(frame)
                y=model(x)
                mask=''.join(str(i+1) for i in sorted(torch.topk(y,3,dim=-1).indices[0].cpu().tolist()))
                p.set_route('X30_'+mask)
                torch.cuda.synchronize()
                end=clock()
                samples.append(dict(round=j,input=j%4,host_ns=[start,end],mask=mask))
        commit(timing,dict(samples=samples,sha256=fingerprint,init=1405,gpu=g,uuid=pre['visible'],
              dtype='FP32',layers=[7176,256,128,6],trained=False,activation='SiLU',
              measure='Fresh per-request video taps excluded. Pool + MLP + top3 + CPU transfer + route selection only. No policy evaluation.',
              load=probe(g),static_sha256=digest(DEST)))
    print('B1 router overhead complete',now(),flush=True)


if __name__=='__main__':
    with (D/'runtime/b1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not DEST.exists():
            gpu=int(sys.argv[1])
            with (D/f'runtime/gpu{gpu}.lock').open('a') as reserved:
                fcntl.flock(reserved,fcntl.LOCK_EX|fcntl.LOCK_NB)
                run(gpu)
        from b1_verify import verify
        verify()
