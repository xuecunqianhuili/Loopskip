"""Supplementary isolated Gloo regression. No calibration, formal updates or persistent checkpoints."""
import contextlib
import datetime
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from common import OUT,C,BASE,BASE_SHA,SEED,read,save,digest
from data08 import Frames
from future09 import Future
from policy09 import Experiment,INIT
from state09 import Optim,hashstate,publish,verified

SCRIPT = Path(__file__).resolve()
WORLD = 2
WEIGHT = .375  # fixed algebraic test coefficient, unrelated to experiment calibration
# Local B4 twice. Step two has an entirely empty rank and no real examples in either sync microbatch.
EMPTY = [-1]*4
CASES = {1: {0: [[0,53229,120538,173433],[2,53231,120540,173435]],
             1: [[5,10,90,91],[20,30,94,-1]]},
         2: {0: [[3,5,7,90],EMPTY], 1: [EMPTY,EMPTY]}}
SOURCE = [SCRIPT, INIT]+[OUT/'src'/name for name in
                         ('policy09.py','state09.py','data08.py','model08.py','future09.py')]


def setup_work(root):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert root.parent==OUT/'runtime' and root.name.startswith('gloo_cpu_')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    def guard(event,args):
        if event=='open':
            path, _, flags=args
            if isinstance(path,(str,bytes,os.PathLike)) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
                p=Path(os.fsdecode(path)).resolve()
                if p!=Path('/dev/null'):
                    assert p.is_relative_to(root),p
    sys.addaudithook(guard)


def gather(v):
    items=[None]*WORLD
    dist.all_gather_object(items,v)
    return items


def cpu_rng():
    a,b,c,d,e=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),python=random.getstate(),numpy=(a,b.tolist(),c,d,e))


def restore_rng(x):
    torch.set_rng_state(x['cpu'])
    random.setstate(x['python'])
    a,b,c,d,e=x['numpy']
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))


def make_batch(ds,future,step,rank,lane):
    ids=CASES[step][rank][lane]
    b=ds[0,ids]
    y,valid=future.targets(ids)
    # Minimal frozen context. All action layers, self-consistency targets and head are unmodified.
    g=torch.Generator().manual_seed(9800+step*4+2*rank+lane)
    def block():
        return torch.randn(4,1,1536,generator=g).bfloat16()
    cond=([block() for _ in range(30)],[block() for _ in range(30)],torch.ones(8,9,dtype=torch.bool),
          torch.ones(4,8,1,dtype=torch.bool),[(block(),block()) for _ in range(12)])
    b.update(delta=y,future_mask=valid,choice=torch.tensor([(step+rank+lane)%4]),
             aux_noise=torch.randn(4,8,7,generator=g),stub=cond)
    return b


def flatten(xs):
    return torch.cat([x.detach().reshape(-1) for x in xs])


def global_average(x):
    dist.all_reduce(x)
    return x/WORLD


def amp():
    return torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False)


def independent(net,batches,n,nf):
    """Separate pre-DDP autograd VJPs, then reduce packed FP32 tensors exactly once."""
    lora=list(net.lora.values())
    head=list(net.head.parameters())
    gm=gf=gh=0
    for b in batches:
        with amp():
            main,aux,_=net(b,'F',1.)
        gm=gm+flatten(torch.autograd.grad(main*(WORLD/n),lora))
        both=torch.autograd.grad(aux*(WORLD/nf),lora+head)
        gf=gf+flatten(both[:len(lora)])
        gh=gh+flatten(both[len(lora):])
    assert all(p.grad is None for p in net.parameters())
    return tuple(global_average(z) for z in (gm,gf,gh))


def update(net,runner,opt,arm,t,rank,batches,do_reference):
    counts=torch.tensor([sum(int(x[k].sum()) for x in batches) for k in ('valid','future_mask')])
    local=counts.tolist()
    dist.all_reduce(counts)
    n,nf=counts.tolist()
    assert (n,nf)==((15,12) if t==1 else (4,3))
    if do_reference: gm,gf,gh=independent(net,batches,n,nf)
    # Consume each CPU RNG stream to make omissions in resume visible.
    draw=(float(torch.rand(())),random.random(),float(np.random.random()))
    losses=[]
    for lane,b in enumerate(batches):
        with (runner.no_sync() if lane==0 else contextlib.nullcontext()):
            assert runner.require_backward_grad_sync==(lane==1)
            with amp():
                main,aux,stats=runner(b,arm,WEIGHT)
            (main*(WORLD/n)+aux*(WORLD/nf)).backward()
            losses.append(dict(main=main.item(),future=aux.item(),parts=stats.tolist()))
        if lane==0:
            before=flatten(x.grad for x in opt.groups[0])
            hashes=gather(hashstate(before))
            assert hashes[0]!=hashes[1]
            if t==2 and rank==1: assert not before.count_nonzero()
    assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
    g,h=[flatten(x.grad for x in group) for group in opt.groups]
    assert g.norm()>0 and h.norm()>0
    assert len(set(gather(hashstate([g,h]))))==1
    errors=None
    if do_reference:
        assert gm.norm()>0 and gf.norm()>0 and gh.norm()>0
        if arm=='C':
            assert torch.equal(g,gm)
            rel=0.
        else:
            delta=gf*WEIGHT
            rel=float((g-gm-delta).norm()/delta.norm())
            assert rel<1e-4,rel
        assert torch.equal(h,gh)
        errors=dict(policy_relative_l2=rel,head_exact=True,main_norm=gm.norm().item(),future_norm=gf.norm().item())
    rates,norms=opt.update(t,WEIGHT,True)
    assert all(p.grad is None for p in net.parameters())
    state={k:hashstate(v) for k,v in opt.dump().items()}
    assert len(set(gather(hashstate(state))))==1
    result=dict(step=t,local_counts=local,global_counts=[n,nf],draw=draw,losses=losses,
                batches=hashstate(batches),before_no_sync_reduce=hashes,policy_gradient=hashstate(g),
                head_gradient=hashstate(h),lr=rates,grad_norms=norms,states=state,rng=hashstate(cpu_rng()))
    return result,errors


def worker(root,phase,rank):
    setup_work(root)
    dist.init_process_group('gloo',init_method=(root/f'store_{phase}').as_uri(),
        timeout=datetime.timedelta(minutes=10),rank=rank,world_size=WORLD)
    try:
        torch.manual_seed(SEED)
        ds=Frames()
        future=Future(ds)
        batches={t:[make_batch(ds,future,t,rank,j) for j in (0,1)] for t in (1,2)}
        net=Experiment().train()
        net.policy.prefill=lambda batch:(batch['stub'],torch.tensor(0.))
        init=torch.load(INIT,map_location='cpu',weights_only=True)
        runner=DDP(net,broadcast_buffers=False,find_unused_parameters=True,bucket_cap_mb=32)
        response={}
        errors={}
        for arm in ('C','F'):
            net.restore(init)
            net.zero_grad(set_to_none=True)
            opt=Optim(net)
            torch.manual_seed(SEED+rank)
            random.seed(SEED+rank)
            np.random.seed(SEED+rank)
            path=root/f'restart_{arm}.pt'
            if phase=='reload':
                x=verified(path)
                assert x['step']==1 and os.getpid()!=x['pids'][rank]
                opt.restore(x)
                restore_rng(x['rng_states'][rank])
            response[arm]={}
            errors[arm]={}
            steps={'continuous':[1,2],'half':[1],'reload':[2]}[phase]
            for t in steps:
                item,err=update(net,runner,opt,arm,t,rank,batches[t],phase=='continuous')
                response[arm][t]=item
                if err is not None:errors[arm][t]=err
                if rank==0:print(phase,arm,t,'counts',item['global_counts'],'vs independent',err,flush=True)
                if phase=='half':
                    rngs=gather(cpu_rng())
                    pids=gather(os.getpid())
                    if rank==0:
                        obj=dict(**opt.dump(),rng_states=rngs,pids=pids)
                        publish(path,obj)
                        assert hashstate(verified(path))==hashstate(obj)
                    dist.barrier()
        assert not torch.cuda.is_initialized()
        save(root/f'{phase}_{rank}.json',dict(pid=os.getpid(),rank=rank,traces=response,independent=errors))
        dist.barrier()
    finally:dist.destroy_process_group()


def controller():
    started=time.monotonic()
    assert common_hash()==BASE_SHA and not torch.cuda.is_initialized()
    signatures={str(p):digest(p) for p in SOURCE}
    with tempfile.TemporaryDirectory(prefix='gloo_cpu_',dir=OUT/'runtime') as temp:
        root=Path(temp)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',TMPDIR=temp,OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',XDG_CACHE_HOME=temp,TORCH_HOME=temp,TORCHINDUCTOR_CACHE_DIR=temp)
        by_phase={}
        for mode in ('continuous','half','reload'):
            procs=[subprocess.Popen([sys.executable,'-B',str(SCRIPT),temp,mode,str(r)],cwd=root,env=env,
                                    start_new_session=True) for r in range(WORLD)]
            try:
                while any(p.poll() is None for p in procs):
                    if any(p.poll() not in (0,None) for p in procs):break
                    time.sleep(.5)
                assert all(p.poll()==0 for p in procs),[p.poll() for p in procs]
            finally:
                for p in procs:
                    if p.poll() is None:p.terminate()
                    p.wait()
            by_phase[mode]=[read(root/f'{mode}_{r}.json') for r in range(WORLD)]
        for rank in range(WORLD):
            cont,first,second=[by_phase[mode][rank] for mode in ('continuous','half','reload')]
            assert len({x['pid'] for x in (cont,first,second)})==3
            for arm in ('C','F'):
                expected=cont['traces'][arm]
                replay={**first['traces'][arm],**second['traces'][arm]}
                assert expected==replay, [(t,k) for t in expected for k in expected[t] if expected[t][k]!=replay[t][k]]
            c,f=[cont['traces'][arm]['1'] for arm in ('C','F')]
            for k in ('head_gradient','batches','losses','draw','rng'):
                assert c[k]==f[k],k
            assert c['policy_gradient']!=f['policy_gradient']
            assert c['states']['head']==f['states']['head'] and c['states']['ema']!=f['states']['ema']
    assert not root.exists() and signatures=={str(p):digest(p) for p in SOURCE}
    result=dict(status='PASS',scope='supplementary CPU Gloo B4, synthetic frozen visual and text K/V, no CUDA, not G4',
                weight=WEIGHT,calibrated=False,threads_per_rank=1,world=WORLD,microbatches=2,
                find_unused_parameters=True,real_arm_forward=True,real_optimizer=True,autocast='CPU BF16',
                test_windows=CASES,source_sha256=signatures,base_sha256=BASE_SHA,torch=str(torch.__version__),
                bitwise_continuous_vs_restarted=True,empty_rank=True,empty_final_microbatch=True,
                local_no_sync_gradients_distinct=True,post_sync_ranks_equal=True,
                elapsed_s=time.monotonic()-started,temp_removed=True,records=by_phase,
                command='source env.sh && nice -n 10 "$TRAIN" review/test_gloo_cpu09.py')
    path=OUT/'review/gloo_cpu09.json'
    if path.exists():path=path.with_name(f'gloo_cpu09_{time.time_ns()}.json')
    save(path,result)
    print('PASS',path,result['elapsed_s'])


def common_hash():
    return digest(BASE)


if __name__=='__main__':
    if len(sys.argv)==1:controller()
    else:worker(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
