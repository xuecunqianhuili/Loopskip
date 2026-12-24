"""One-device native and explicit reference gate. Reuse its signed traces on joining devices."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import fcntl, hashlib, importlib.util, io, json, os, sys
import torch
import numpy as np
from common import digest,read
from devices import MAP,env_for,require,occupancy,now
from adapter.eval_libero import to_libero_actions
from loopedwam.models import elastic
from paths14b import Resident,Original,plan_for,CASES,WEIGHT,SHA
from pathcheck import (D,C,ANCHOR,SAMPLE,PLAN,PATHS,PHYSICAL,ROUNDS,slots,
                       seal,sealed,inspect,check,sha,frozen)

A=D.parent/'R14A_F5'
F=D.parent/'R10F'
INPUT=F/'checks/four_suites.pt'
MODEL_DIR=Path(elastic.__file__).parent


def import_r14a():
    path=A/'src/paths14.py'
    assert digest(path)==read(A/'checks/step0.json')['paths_sha256']
    spec=importlib.util.spec_from_file_location('paths14a_readonly',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stack():
    c=torch.backends.cuda
    sdpa=dict(flash=c.flash_sdp_enabled(),math=c.math_sdp_enabled(),mem_efficient=c.mem_efficient_sdp_enabled(),
              matmul_tf32=c.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
              workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    assert sdpa==read(C/'protocol.json')['sdpa']
    assert os.environ['WAM_EVAL_GRAPHS']=='0' and torch.cuda.device_count()==1
    return dict(sdpa=sdpa,torch=str(torch.__version__),cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),python=sys.version,executable=sys.executable,
                driver=Path('/proc/driver/nvidia/version').read_text(),device=torch.cuda.get_device_name(),
                deterministic=torch.backends.cudnn.deterministic,benchmark=torch.backends.cudnn.benchmark,
                cuda_graph=False,fp32_parameters=True,autocast='BF16')


def sources():
    return {str(k.resolve()):digest(k) for k in [
        D/'src/paths14b.py',D/'src/step0b.py',D/'src/pathcheck.py',A/'src/paths14.py',
        F/'src/inference.py',F/'src/adapter/eval_libero.py',MODEL_DIR/'elastic.py',
        MODEL_DIR/'action_dit.py',MODEL_DIR/'loop_mot.py',MODEL_DIR/'scheduler.py']}


def bitcheck(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype
    assert torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8))


def as_np(t):
    return t.detach().contiguous().cpu().numpy()


def hext(t):
    return sha(as_np(t.contiguous().view(torch.uint8)).tobytes())


class Reads:
    def __init__(self,items,steps,kind):
        self.items,self.steps,self.kind=items,steps,kind
    def __len__(self):
        return len(self.items)
    def __getitem__(self,k):
        self.steps[-1][self.kind].append(k)
        return self.items[k]


def capture(p,args):
    """Actual inference. Hook distinct q/FFN modules, prefill count and K/V reads per evaluation."""
    trace={'video_attn':[],'video_ffn':[],'prefills':0,'steps':[]}
    details=[]
    steps=trace['steps']
    mot=p.net.parent.mot
    original=mot.prefill_video_cache_tensor
    def audited(*a,**kw):
        trace['prefills']+=1
        k,v=original(*a,**kw)
        assert len(k)==len(v)==30
        return Reads(k,steps,'read_k'),Reads(v,steps,'read_v')
    def boundary(mod,inputs):
        steps.append(dict(d=inputs[0],read_k=[],read_v=[],attn=[],ffn=[]))
    def tap(scope,name,i):
        def observe(mod,inputs):
            (trace if scope=='video' else steps[-1])[name].append(i)
        return observe
    with ExitStack() as context:
        context.enter_context(patch.object(mot,'prefill_video_cache_tensor',audited))
        context.enter_context(p.net.step_condition.register_forward_pre_hook(boundary))
        for scope,expert in [('video',mot.mixtures['video']),('action',p.net.student_action)]:
            prefix='video_' if scope=='video' else ''
            for i,b in enumerate(expert.blocks):
                context.enter_context(b.self_attn.q.register_forward_pre_hook(tap(scope,prefix+'attn',i)))
                context.enter_context(b.ffn.register_forward_pre_hook(tap(scope,prefix+'ffn',i)))
        out=p.plan(args,details=details)
    assert torch.isfinite(out).all() and out.shape==(4,8,7)
    assert len(details)==len(steps)==p.n
    idx=0
    for s,(t,dt,z0,v,z) in zip(steps,details,strict=True):
        d=s['d']
        bitcheck(d,d.new_full((4,),1/p.n))
        calls=p.calls[idx:idx+len(s['attn'])]
        idx+=len(calls)
        s.update(t=float(t),dt=float(dt),d=float(d[0]),slot=[a for a,b in calls],
                 physical=[b for a,b in calls],round=[ROUNDS[i] for i in s['read_k']],
                 input=hext(z0),v=hext(v.float()),v_native=hext(v),v_dtype=str(v.dtype),z=hext(z))
    assert len(p.calls)==idx
    bitcheck(details[-1][-1],p.last_normalized)
    cmd=np.stack([to_libero_actions(x) for x in as_np(out)])
    trace.update(physical=hext(out),command=sha(cmd.tobytes()),
                 normalized_sha256=[sha(x.tobytes()) for x in as_np(p.last_normalized)])
    return out,cmd,details,trace


def reference(p,args,case,old):
    """Fresh prefill per comparison. Never consult candidate slots when constructing a reference."""
    steps=slots(case)
    n=len(steps)
    target=[]
    sequence=[]
    block=elastic._block
    def watch(mot,idx,slot,*a,**kw):
        sequence.append((slot,idx))
        return block(mot,idx,slot,*a,**kw)
    with patch.object(elastic,'_block',watch):
        if case in ('F36','L30','F150'):
            frame=old.Resident.prefill(p,args)
            oldplan=old.plan_for(case)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=old.Resident._steps(p,frame,oldplan,details=target)
            out=p.action.backward(z)
            method='R14A_F5'
        elif case=='F60':
            vels=[]
            native=p.net.velocity
            def collect(z,tau,*a,**kw):
                assert kw['loops']==4 and kw['d']==.5
                v=native(z,tau,*a,**kw)
                vels.append((kw['native_timestep'][0],z,v))
                return v
            with patch.object(p.net,'velocity',collect):
                out=Original.plan(p,args)
            times,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(2,args[-1].device,torch.float32,shift_override=1.)
            for j,(t,z,v) in enumerate(vels):
                bitcheck(t,times[j])
                update=z+v*dt[j]
                if j==0:bitcheck(update,vels[1][1])
                else:bitcheck(out,p.action.backward(update))
                target.append((t,dt[j],v,update))
            method='F5_native_K4N2'
        else:
            frame=old.Resident.prefill(p,args)
            z=frame.z
            with torch.autocast('cuda',dtype=torch.bfloat16):
                times,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
                for j,indices in enumerate(steps):
                    def slow(mot,tokens,freqs,tmod,mask,*cache,loops,text_kv,checkpoint_blocks=False):
                        x=tokens
                        for s in indices:
                            x=elastic._block(mot,PHYSICAL[s],s,x,freqs,tmod,mask,*cache,text_kv)
                        return x
                    with patch.object(elastic,'action_core',slow):
                        t=times[j].expand(len(z))
                        v=p.net.velocity(z,t/1000,frame.cond,frame.cache,d=1/n,native_timestep=t)
                    z=z+v*dt[j]
                    target.append((times[j],dt[j],v,z))
            out=p.action.backward(z)
            method='independent_explicit_slots'
    assert sequence==[(i,PHYSICAL[i]) for i in sum(steps,[])]
    return target,out,method


def inputs(p,obs,active):
    images=obs['images'].clone()
    states=obs['states'].clone()
    prompts=list(obs['prompts'])
    for i in range(active,4):
        images[i]=p.pad_image
        states[i]=torch.as_tensor(p.pad_state)
        prompts[i]=p.pad_prompt
    return p.inputs(images,states,prompts)


@torch.inference_mode()
def collect(p,g,anchor=None):
    plan=sealed(PLAN)
    assert set(plan)==set(CASES)==set(PATHS)
    assert plan=={c:plan_for(c) for c in CASES}
    proto=read(C/'protocol.json')
    assert SHA==proto['spec']['model_sha256']
    assert digest(INPUT)==read(INPUT.with_suffix('.json'))['sha256']
    assert MAP[g]['visible']=='GPU-'+str(torch.cuda.get_device_properties(0).uuid)
    before=occupancy(g)
    data=dict(start=now(),pid=os.getpid(),pgid=os.getpgrp(),before=before,device=MAP[g],
              stack=stack(),plans=digest(PLAN),code=sources(),model=SHA,fixture=digest(INPUT),
              stats=proto['stats_sha256'],noise=proto['spec']['noise_sha256'],
              suite_ids=read(INPUT.with_suffix('.json'))['ids'],traces={},inputs={})
    obs=torch.load(INPUT,weights_only=True,map_location='cpu')
    assert len(set(data['suite_ids']))==4
    old=import_r14a() if anchor is None else None
    raw={}
    for active in (4,3,2,1):
        k=str(active)
        data['traces'][k]={}
        shared=[]
        for case in CASES:
            p.set_route(case)
            args=inputs(p,obs,active)
            assert all(hext(x)==data['noise'] for x in args[-1])
            h=[hext(x) for x in args]
            assert data['inputs'].setdefault(k,h)==h
            out,cmd,details,trace=capture(p,args)
            inspect(case,plan[case],trace)
            if case in ('P42','P36','S36','L30'):
                if shared:
                    for a,b in zip(shared,details[0],strict=True):bitcheck(a,b)
                else:shared=list(details[0])
            if anchor is None:
                ref,expected,method=reference(p,inputs(p,obs,active),case,old)
                bitcheck(out,expected)
                assert cmd.tobytes()==np.stack([to_libero_actions(x) for x in as_np(expected)]).tobytes()
                for j,((t,dt,z0,v,z),target) in enumerate(zip(details,ref,strict=True)):
                    for x,y in zip((t,dt,v,z),target,strict=True):bitcheck(x,y)
                    bitcheck(z0,ref[j-1][-1] if j else args[-1])
                    raw[f'{active}_{case}_v{j}']=as_np(v.float())
                    raw[f'{active}_{case}_z{j}']=as_np(z)
                if active==4 and method=='R14A_F5':
                    hist=read(A/'checks/step0.json')['traces'][case]
                    assert trace['command']==hist['command'] and trace['physical']==hist['physical']
                    for x,y in zip(trace['steps'],hist['details'],strict=True):
                        assert x['v_native']==y['v'] and x['z']==y['z']
                raw[k+'_noise']=as_np(args[-1])
                raw[f'{active}_{case}_physical']=as_np(out)
                raw[f'{active}_{case}_command']=cmd
                data.setdefault('references',{})[case]=method
            else:
                assert anchor['inputs'][k]==data['inputs'][k]
                assert trace==anchor['traces'][k][case],(g,active,case)
            data['traces'][k][case]=trace
        print(now(),g,'active',active,'all paths trace PASS',flush=True)
    if anchor is None:
        buf=io.BytesIO()
        np.savez(buf,**raw)
        frozen(SAMPLE,buf.getvalue())
        data['samples']=digest(SAMPLE)
    data.update(end=now(),status='PASS',after=occupancy(g),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    return data


def gate(p,g):
    path=C/f'path_gpu{g}.json'
    a=sealed(ANCHOR)
    assert a['plans']==digest(PLAN) and a['code']==sources()
    sig=stack()
    if path.exists():
        existing=sealed(path)
        if existing['stack']!=sig:
            token=sha(json.dumps(sig,sort_keys=True).encode())[:16]
            path=C/f'path_gpu{g}_{token}.json'
    if not path.exists():
        original=p.route
        try:
            sample=collect(p,g,a)
            sample['anchor']=digest(ANCHOR)
            seal(path,sample)
        finally:
            p.set_route(original)
    row=sealed(path)
    assert row['status']=='PASS' and row['device']==MAP[g] and row['stack']==sig
    assert row['anchor']==digest(ANCHOR) and row['traces']==a['traces'] and row['inputs']==a['inputs']
    return path


def main():
    if sys.argv[1]=='verify':return check()
    g=int(sys.argv[1])
    with (D/f'runtime/gpu{g}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.update(env_for([g]))
        print(now(),occupancy(g))
        require(g)
        assert digest(WEIGHT)==SHA
        p=Resident()
        if not ANCHOR.exists():
            with (D/'runtime/step0.lock').open('a') as serial:
                fcntl.flock(serial,fcntl.LOCK_EX|fcntl.LOCK_NB)
                a=collect(p,g)
                seal(ANCHOR,a)
                seal(C/f'path_gpu{g}.json',dict(a,anchor=digest(ANCHOR)))
        print(gate(p,g))
        check()


if __name__=='__main__':main()
