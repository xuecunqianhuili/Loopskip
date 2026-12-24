"""Bitwise gates against R10F and an independent explicit-slot action core."""
import fcntl, hashlib, itertools, os, sys, time
from unittest.mock import patch
from pathlib import Path
from common import read,save,digest,OFFICIAL_STATS_SHA
from devices import env_for,require,occupancy,now
import numpy as np

OUT = Path(__file__).resolve().parents[1]
R10 = OUT.parent/'R10F'
INPUT = R10/'checks/four_suites.pt'
MERGE = R10/'checks/merge_F5.json'
MARK = OUT/'checks/step0.json'
PHYSICAL = [0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]


def explicit():
    full = list(range(30))
    k2 = [0,1,2,*range(15,30)]
    k1 = [0,1,2,*range(21,30)]
    b = [0,1,2,15,16,17,18,19,20,22,24,26,27,28,29]
    d = dict(F150=[full]*5, F36=[k2]*2, K11=[k1]*2, E30=[k2,k1], L30=[k1,k2], B30=[b]*2,
             empty5=[[*range(15),*range(21,30)]]*5)
    for triple in itertools.combinations('123456',3):
        u = ''.join(triple)
        for n,slots,suffix in ((2,k2,'30'),(5,full,'138')):
            first = [i for i in slots if i not in range(15,21) or str(i-14) in u]
            complement = [i for i in slots if i not in range(15,21) or str(i-14) not in u]
            for name,last in (('R',first),('X',complement)):
                d[name+suffix+'_'+u]=[first,last] if n==2 else [first,first,full,last,last]
    assert len(d)==87
    return d


def structural():
    from paths14 import plan_for
    for key,steps in explicit().items():
        n = len(steps)
        calls = sum(steps,[])
        assert plan_for(key)==dict(N=n,K=2 if n==2 else 4,d=1/n,steps_slots=steps,action_blocks=len(calls))
        if key.startswith('X'):
            ids = [PHYSICAL[i] for i in calls]
            assert all(ids.count(i)==(3 if n==2 else 18) for i in range(3,9))
        if '_' in key:
            assert list(map(len,steps))==([15,15] if n==2 else [27,27,30,27,27])
    for i in range(7):
        for a in itertools.combinations('123456',i):
            u=''.join(a)
            v=''.join(b for b in '123456' if b not in a)
            assert plan_for('O30_'+u+'_'+v)['action_blocks']==30


def fingerprint(t):
    bits=t.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(bits).hexdigest()


def check(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8)),(a.shape,b.shape,a.dtype,b.dtype)


class Reads:
    def __init__(self,x): self.x,self.log=x,[]
    def __getitem__(self,i):
        self.log.append(i)
        return self.x[i]


def grip(t):
    from adapter.eval_libero import to_libero_actions
    return torch.from_numpy(np.stack([to_libero_actions(row) for row in t.cpu().numpy()]))


def reference(p,frame,steps):
    """R10F native velocity for every step. Override action_core only for partial rounds."""
    z,cond,cache,_=frame
    n=len(steps)
    trace=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        times,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
        assert times.tolist()==([1000.,500.] if n==2 else [1000.,800.,600.,400.,200.])
        for j,slots in enumerate(steps):
            t=times[j].expand(len(z))
            def core(mot,tokens,freqs,tmod,mask,*kv,loops,text_kv,checkpoint_blocks=False):
                x=tokens
                for s in slots:
                    x=elastic._block(mot,PHYSICAL[s],s,x,freqs,tmod,mask,*kv,text_kv)
                return x
            k={12:1,18:2,30:4}.get(len(slots))
            if k:
                v=p.net.velocity(z,t/1000,cond,cache,loops=k,d=1/n,native_timestep=t)
            else:
                with patch.object(elastic,'action_core',core):
                    v=p.net.velocity(z,t/1000,cond,cache,loops=2 if n==2 else 4,d=1/n,native_timestep=t)
            z=z+v*dt[j]
            trace.append((times[j],dt[j],v,z))
    return trace,p.action.backward(z)


def actual(p,frame,name,steps):
    k,v,att=frame.cache
    kr,vr=Reads(k),Reads(v)
    f=frame._replace(cache=(kr,vr,att))
    handles=[]
    attn,ffn,dseq,trace=[],[],[],[]
    def record(xs,i):
        def hook(_module,_args): xs.append(i)
        return hook
    for i,b in enumerate(p.net.student_action.blocks):
        handles += [b.self_attn.q.register_forward_pre_hook(record(attn,i)),
                    b.ffn.register_forward_pre_hook(record(ffn,i))]
    handles.append(p.net.step_condition.register_forward_pre_hook(lambda mod,args:dseq.append(args[0])))
    try:
        physical=p.act(f,name,details=trace)
    finally:
        for h in handles:h.remove()
    ids=sum(steps,[])
    assert kr.log==vr.log==ids
    assert attn==ffn==[PHYSICAL[i] for i in ids]
    assert p.calls==list(zip(ids,attn))
    assert len(dseq)==len(trace)==len(steps)
    for d in dseq:check(d,d.new_full((4,),1/len(steps)))
    return trace,physical,dict(read_k=kr.log,read_v=vr.log,attn=attn,ffn=ffn,steps=steps,d=[float(d[0]) for d in dseq])


def run(data):
    from paths14 import Resident, WEIGHT, SHA, Original, pool
    h=read(MERGE)
    assert digest(WEIGHT)==SHA==h['sha256'] and h['step']==10850 and h['status']=='PASS'
    assert digest(INPUT)==read(INPUT.with_suffix('.json'))['sha256']
    assert h['torch']==str(torch.__version__)
    data.update(model=SHA,statistics=OFFICIAL_STATS_SHA,fixture=digest(INPUT),suite_ids=h['suite_ids'],
                reference=digest(MERGE),torch=str(torch.__version__),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,sdp=[torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),torch.backends.cuda.math_sdp_enabled()],
                paths_sha256=digest(OUT/'src/paths14.py'),audit_sha256=digest(__file__),
                native_sha256=digest(R10/'src/inference.py'),elastic_sha256=digest(elastic.__file__))
    obs=torch.load(INPUT,weights_only=True,map_location='cpu')
    p=Resident(route='F150')
    data['historical']={}
    noise=torch.randn((1,8,7),dtype=torch.float32,generator=torch.Generator(device='cpu').manual_seed(42))
    data['noise_sha256']=fingerprint(noise)
    for active in (1,3,4):
        images=obs['images'].clone()
        states=obs['states'].clone()
        prompts=list(obs['prompts'])
        for i in range(active,4):
            images[i]=p.pad_image
            states[i]=torch.as_tensor(p.pad_state)
            prompts[i]=p.pad_prompt
        args=p.inputs(images,states,prompts)
        check(args[-1].cpu(),noise.repeat(4,1,1))
        native=Original.plan(p,args)
        frame=p.prefill(args)
        tr=[]
        output=p.act(frame,details=tr)
        check(native,output)
        raw=dict(physical=fingerprint(output),command=fingerprint(grip(output)))
        for j,(_,_,v,z) in enumerate(tr):
            raw[f'v{j}']=fingerprint(v.float())
            raw[f'z{j}']=fingerprint(z.float())
        for k,x in raw.items():
            assert h['hashes'][f'{active}/{k}']==x,(active,k,x)
            data['historical'][f'{active}/{k}']=x
        print(now(),active,'R10F native and historical PASS',flush=True)
    extracted=p.prefill(args,features=True)
    features=pool(extracted)
    assert features.shape==(4,7176) and torch.isfinite(features).all()
    data['features_sha256']=fingerprint(features)
    for k in (0,1):
        for i in range(30):check(frame.cache[k][i],extracted.cache[k][i])
    data['traces']={}
    catalog=explicit()
    for name,steps in catalog.items():
        reference_trace,ref=reference(p,frame,steps)
        trace,out,row=actual(p,frame,name,steps)
        details=[]
        for a,b in zip(trace,reference_trace,strict=True):
            for x,y in zip(a,b,strict=True):check(x,y)
            t,dt,v,z=a
            details.append(dict(t=float(t),dt=float(dt),v=fingerprint(v),z=fingerprint(z)))
        check(ref,out)
        check(grip(ref),grip(out))
        assert torch.isfinite(out).all()
        row.update(details=details,physical=fingerprint(out),command=fingerprint(grip(out)))
        data['traces'][name]=row
        if len(data['traces'])%10==0:print(now(),name,len(data['traces']),'PASS')
    prefix={}
    for n in (2,5):
        selected=[r for r,s in catalog.items() if '_' in r and len(s)==n]
        outputs=p.many(extracted,selected)
        assert p.prefix_evals==(60 if n==2 else 140)
        prefix[n]=p.prefix_evals
        for r,z in outputs.items():
            assert fingerprint(z)==data['traces'][r]['details'][-1]['z']
    core=[r for r in catalog if r!='empty5']
    m=p.many(extracted,core)
    for r,z in m.items():
        assert fingerprint(z)==data['traces'][r]['details'][-1]['z']
        assert fingerprint(grip(p.action.backward(z)))==data['traces'][r]['command']
    check(frame.z.cpu(),noise.repeat(4,1,1))
    data.update(status='PASS',finished=now(),prefix=prefix,offline_calls=p.prefix_evals,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    return data


def verify():
    again=read(MARK)
    assert again['paths_sha256']==digest(OUT/'src/paths14.py') and again['audit_sha256']==digest(__file__)
    assert again['historical']==read(MERGE)['hashes']
    assert again['status']=='PASS' and again['prefix']=={'2':60,'5':140}
    assert set(again['traces'])==set(explicit())
    for name,s in explicit().items():
        row=again['traces'][name]
        assert sum(s,[])==row['read_v']==row['read_k']
        assert row['ffn']==row['attn']==[PHYSICAL[i] for i in sum(s,[])]
        assert [a['t'] for a in row['details']]==list(range(1000,0,-1000//len(s)))
    print('Step0 verified',MARK)


if __name__=='__main__':
    with (OUT/'runtime/step0.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='verify' or MARK.exists():
            verify()
            raise SystemExit
        i=int(sys.argv[1])
        gpu_fd=(OUT/f"runtime/gpu{i}.lock").open("a")
        fcntl.flock(gpu_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.update(env_for([i]))
        data=dict(started=now(),pid=os.getpid(),pgid=os.getpgrp(),gpu=occupancy(i))
        print(data)
        assert data['gpu']['available_mib']>=8000
        require(i)
        import torch
        from loopedwam.models import elastic
        structural()
        with torch.inference_mode():
            data=run(data)
        data['after']=occupancy(i)
        save(MARK,data)
        print(data['peak_MiB'],data['reserved_MiB'])
        verify()
