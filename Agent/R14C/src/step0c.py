"""R14C per-path B4 execution gate, derived from R14B step0b and pathcheck.
Observe the slots entering elastic._block, the actual K/V reads and distinct
attention and FFN modules. Never use the route's self-reported execution log.
"""
from contextlib import ExitStack, nullcontext
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import fcntl, hashlib, io, json, os, sys
import torch
import numpy as np
from common import digest, read, canonical
from devices import MAP, now
from adapter.eval_libero import to_libero_actions
from loopedwam.models import elastic
from paths14b import plan_for, SHA

D=Path(__file__).resolve().parents[1]
C=D/'checks'
B=D.parent/'R14B'
F=D.parent/'R10F'
INPUT=F/'checks/four_suites.pt'
MODEL_DIR=Path(elastic.__file__).parent
PLAN=D/'plans/paths.json'
HIST=B/'checks/step0.json'
ACTUAL=C/'actual_trace.json'
PHYSICAL=[0,1,2,3,4,5,6,7,8,3,4,5,6,7,8,3,4,5,6,7,8,3,4,5,6,7,8,9,10,11]
ROUNDS=['pre']*3+[1]*6+[2]*6+[3]*6+[4]*6+['coda']*3
PRE=[0,1,2]
D12=PRE+list(range(21,30))
D24=PRE+list(range(9,30))
D30=list(range(30))
SLOTS={
    'P90-B':[D12,D12,D12,D24,D30],
    'P42':[D12,D30],
    'BS5-90':[D12,D12,PRE+[9,10,11]+list(range(21,30)),PRE+list(range(12,30)),D30],
    'BS2-42':[PRE+[3,4,5]+list(range(21,30)),PRE+list(range(6,30))],
}
NATIVE={'P90-B':[1,1,1,3,4], 'P42':[1,4]}
REF={'BS5-90':'P90-B', 'BS2-42':'P42'}
HALVES={'BS5-90':[(3,2,[9,10,11]),(4,2,[12,13,14])],
        'BS2-42':[(1,1,[3,4,5]),(2,1,[6,7,8])]}


def sha(data):return hashlib.sha256(data).hexdigest()


def write(path,data,immutable=True):
    buf=data if isinstance(data,bytes) else (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if immutable and path.exists():
        assert path.read_bytes()==buf,path
        return
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    tmp.chmod(0o400)
    os.replace(tmp,path)
    d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)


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
        D/'src/paths14b.py',D/'src/step0c.py',B/'src/paths14b.py',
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
        steps.append(dict(d=inputs[0],read_k=[],read_v=[],attn=[],ffn=[],slot=[],physical=[],round=[]))
    block=elastic._block
    def entering(student,index,slot,*args,**kwargs):
        assert student is p.net.student
        stage,phys=student.virtual_schedule()[slot]
        assert phys==index
        s=steps[-1]
        s['slot'].append(slot)
        s['physical'].append(index)
        s['round'].append(stage[1] if stage[0]=='core' else stage[0])
        return block(student,index,slot,*args,**kwargs)
    def tap(scope,name,i):
        def observe(mod,inputs):
            (trace if scope=='video' else steps[-1])[name].append(i)
        return observe
    with ExitStack() as context:
        context.enter_context(patch.object(elastic,'_block',entering))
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
    for s,(t,dt,z0,v,z) in zip(steps,details,strict=True):
        d=s['d']
        bitcheck(d,d.new_full((4,),1/p.n))
        s.update(t=float(t),dt=float(dt),d=float(d[0]),
                 input=hext(z0),v=hext(v.float()),v_native=hext(v),v_dtype=str(v.dtype),z=hext(z))
    bitcheck(details[-1][-1],p.last_normalized)
    cmd=np.stack([to_libero_actions(x) for x in as_np(out)])
    trace.update(physical=hext(out),command=sha(cmd.tobytes()),
                 normalized_sha256=[sha(x.tobytes()) for x in as_np(p.last_normalized)])
    return out,cmd,details,trace


def inputs(p,obs,active):
    images=obs['images'].clone()
    states=obs['states'].clone()
    prompts=list(obs['prompts'])
    for i in range(active,4):
        images[i]=p.pad_image
        states[i]=torch.as_tensor(p.pad_state)
        prompts[i]=p.pad_prompt
    return p.inputs(images,states,prompts)


def reference(p,args,case):
    """Native velocity and full loops, or a fresh explicit-slot action_core."""
    n=len(SLOTS[case])
    expected=[]
    # Reuse R14B prefill unchanged, independently of R14C path selection.
    import importlib.util
    spec=importlib.util.spec_from_file_location('r14b_checked',B/'src/paths14b.py')
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    frame=old.Resident.prefill(p,args)
    z=frame.z
    with torch.autocast('cuda',dtype=torch.bfloat16):
        times,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
        for i,indices in enumerate(SLOTS[case]):
            def slow(mot,tokens,freqs,tmod,mask,*cache,loops,text_kv,checkpoint_blocks=False):
                x=tokens
                for s in indices:
                    x=elastic._block(mot,PHYSICAL[s],s,x,freqs,tmod,mask,*cache,text_kv)
                return x
            full=case in NATIVE
            with nullcontext() if full else patch.object(elastic,'action_core',slow):
                t=times[i].expand(len(z))
                v=p.net.velocity(z,t/1000,frame.cond,frame.cache,loops=NATIVE[case][i] if full else 4,
                                 d=1/n,native_timestep=t)
            updated=z+v*dt[i]
            expected.append((times[i],dt[i],z,v,updated))
            z=updated
    return expected,p.action.backward(z)


def inspect(case,trace):
    path=SLOTS[case]
    n=len(path)
    spec=plan_for(case)
    assert spec==read(PLAN)[case]
    assert spec['steps_slots']==path and spec['depths']==list(map(len,path))
    assert spec['N']==n and spec['d']==1/n
    assert trace['prefills']==1 and trace['video_attn']==trace['video_ffn']==PHYSICAL
    halves=[]
    for j,(record,target) in enumerate(zip(trace['steps'],path,strict=True)):
        slots=record['slot']
        assert slots==record['read_k']==record['read_v']==target==sorted(set(target))
        assert record['ffn']==record['attn']==record['physical']==[PHYSICAL[i] for i in slots]
        assert record['round']==[ROUNDS[i] for i in slots]
        assert record['d']==float(np.float32(1/n)) and record['t']==1000-j*1000/n
        assert record['dt']==spec['schedule'][j]['dt'] and abs(record['dt']+1/n)<1e-7
        for r in range(1,5):
            ids=[s for s in slots if ROUNDS[s]==r]
            assert ''.join(str(PHYSICAL[s]-2) for s in ids)==spec['masks'][j][r-1]
            if 0<len(ids)<6:halves.append((j+1,r,ids))
    assert halves==HALVES.get(case,[])
    counts=Counter(s for step in trace['steps'] for s in step['slot'])
    assert counts==Counter(sum(SLOTS[REF.get(case,case)],[]))
    assert sum(counts.values())==spec['action_blocks']==(90 if n==5 else 42)
    blocks=Counter(i-2 for step in trace['steps'] for i in step['attn'] if 3<=i<=8)
    assert blocks==Counter({i:10 if n==5 else 5 for i in range(1,7)})
    return dict(halves=[dict(step=j,round=r,slots=ids) for j,r,ids in halves],
                calls_by_slot=[counts[i] for i in range(30)],calls_by_block=[blocks[i] for i in range(1,7)],
                total_calls=sum(counts.values()),depths=[len(s['slot']) for s in trace['steps']],
                skipped=[[i for i in range(30) if i not in s['slot']] for s in trace['steps']])


def history():
    assert digest(HIST)=='e479fd528a46a133c1bb89cb901fbb92f2db4c731c6e918cb5d28401b9ff7b6a'
    a=read(HIST)
    proto=read(C/'protocol.json')
    assert a['status']=='PASS' and a['model']==SHA==proto['spec']['model_sha256']
    assert a['stats']==proto['stats_sha256'] and a['noise']==proto['spec']['noise_sha256']
    assert a['fixture']==digest(INPUT) and len(set(a['suite_ids']))==4
    assert all(a['code'][k]==v for k,v in sources().items() if k in a['code'])
    return a


@torch.inference_mode()
def collect(p,case,hist):
    obs=torch.load(INPUT,weights_only=True,map_location='cpu')
    traces={}
    raw={}
    for active in (4,3,2,1):
        k=str(active)
        traces[k]={}
        for route in (REF[case],case):
            p.set_route(route)
            args=inputs(p,obs,active)
            assert [hext(x) for x in args]==hist['inputs'][k]
            assert all(hext(x)==hist['noise'] for x in args[-1])
            out,cmd,details,tr=capture(p,args)
            inspect(route,tr)
            if route in NATIVE:assert tr==hist['traces'][k][route],(route,k,'R14B mismatch')
            independent=inputs(p,obs,active)
            assert [hext(x) for x in independent]==hist['inputs'][k]
            expected,physical=reference(p,independent,route)
            bitcheck(physical,out)
            gripper=np.stack([to_libero_actions(x) for x in as_np(physical)])
            assert cmd.tobytes()==gripper.tobytes()
            for j,(actual,ref) in enumerate(zip(details,expected,strict=True)):
                for x,y in zip(actual,ref,strict=True):bitcheck(x,y)
                raw[f'{k}_{route}_v{j}']=as_np(actual[-2].float())
                raw[f'{k}_{route}_z{j}']=as_np(actual[-1])
            raw[k+'_noise']=as_np(args[-1])
            raw[f'{k}_{route}_physical']=as_np(out)
            raw[f'{k}_{route}_command']=cmd
            traces[k][route]=tr
        if case=='BS5-90':
            assert traces[k][case]['steps'][:2]==traces[k]['P90-B']['steps'][:2]
    buf=io.BytesIO()
    np.savez(buf,**raw)
    return traces,buf.getvalue()


def validate(data,hist,case,g):
    assert data['status']=='PASS' and data['case']==case and data['device']==MAP[g]
    assert data['code']==sources() and data['plans']==digest(PLAN) and data['model']==SHA
    assert data['stack']==hist['stack'] and data['inputs']==hist['inputs']
    assert data['samples']==digest(C/f'trace_{case}.npz')
    assert data['noise']==hist['noise'] and data['stats']==hist['stats']
    assert set(data['traces'])=={'1','2','3','4'}
    for k,r in data['traces'].items():
        assert r[REF[case]]==hist['traces'][k][REF[case]]
        if case=='BS5-90':assert r[case]['steps'][:2]==r[REF[case]]['steps'][:2]
        assert data['observed']==inspect(case,r[case])
        inspect(REF[case],r[REF[case]])


def gate(policy,g):
    case=policy.route
    assert case in REF
    path=C/f'path_gpu{g}_{case}.json'
    hist=history()
    assert MAP[g]['visible']=='GPU-'+str(torch.cuda.get_device_properties(0).uuid)
    assert stack()==hist['stack']
    if not path.exists():
        try:
            traces,buf=collect(policy,case,hist)
        finally:
            policy.set_route(case)
        data=dict(status='PASS',case=case,device=MAP[g],gpu=g,stack=stack(),code=sources(),
                  plans=digest(PLAN),fixture=digest(INPUT),inputs=hist['inputs'],model=SHA,
                  noise=hist['noise'],stats=hist['stats'],samples=sha(buf),traces=traces,
                  reference=REF[case],native_loops=NATIVE[REF[case]],slow='explicit original slot list',
                  observed=inspect(case,traces['4'][case]),end=now())
    else:
        data=read(path)
        buf=None
    with (D/'runtime/trace.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        actual=read(ACTUAL) if ACTUAL.exists() else {}
        if buf is not None:write(C/f'trace_{case}.npz',buf)
        validate(data,hist,case,g)
        anchor=actual.setdefault(case,data)
        assert anchor['traces']==data['traces'] and anchor['samples']==data['samples']
        if path.exists():
            recorded=read(path)
            assert recorded==data or {**recorded,'end':data['end']}==data
        else:write(path,data)
        write(path.with_suffix('.sha256'),f'{digest(path)}  checks/{path.name}\n'.encode())
        if not ACTUAL.exists() or case not in read(ACTUAL):
            write(ACTUAL,actual,immutable=False)
            print(now(),'actual_trace PASS',case,actual[case]['observed']['halves'],flush=True)
    return path


def bf16_rne(value):
    """Round finite FP32 to nearest even BF16, then expand back into FP32."""
    u=np.asarray(value,dtype=np.float32).view(np.uint32)
    return ((u+np.uint32(0x7fff)+((u>>np.uint32(16))&np.uint32(1)))&np.uint32(0xffff0000)).view(np.float32)


def verify(case):
    a=read(ACTUAL)[case]
    hist=history()
    validate(a,hist,case,a['gpu'])
    receipts=list(C.glob(f'path_gpu*_{case}.json'))
    assert receipts
    for path in receipts:
        d=read(path)
        assert digest(path)==path.with_suffix('.sha256').read_text().split()[0]
        validate(d,hist,case,d['gpu'])
        assert d['traces']==a['traces'] and d['samples']==a['samples']
    assert read(C/f"path_gpu{a['gpu']}_{case}.json")==a
    with np.load(C/f'trace_{case}.npz',allow_pickle=False) as ar:
        for active in '1234':
            for route,tr in a['traces'][active].items():
                z=ar[active+'_noise']
                assert z.shape==(4,8,7) and all(sha(x.tobytes())==a['noise'] for x in z)
                for i,step in enumerate(tr['steps']):
                    pred=ar[f'{active}_{route}_v{i}']
                    update=ar[f'{active}_{route}_z{i}']
                    assert pred.shape==update.shape==z.shape and pred.dtype==update.dtype==np.float32
                    assert sha(z.tobytes())==step['input'] and sha(pred.tobytes())==step['v']
                    assert sha(update.tobytes())==step['z']
                    assert step['v_dtype']=='torch.bfloat16' and bf16_rne(pred).tobytes()==pred.tobytes()
                    assert sha((pred.view(np.uint32)>>16).astype('<u2').tobytes())==step['v_native']
                    change=bf16_rne(pred*bf16_rne(step['dt']))
                    assert (z+change).tobytes()==update.tobytes()
                    z=update
                raw=ar[f'{active}_{route}_physical']
                cmd=raw.copy()
                cmd[...,6]=np.sign(-(2*cmd[...,6]-1))
                assert sha(raw.tobytes())==tr['physical'] and sha(cmd.tobytes())==tr['command']
                assert cmd.tobytes()==ar[f'{active}_{route}_command'].tobytes()
                assert [sha(x.tobytes()) for x in z]==tr['normalized_sha256']
    print('PASS',case,len(receipts),'device receipts',a['observed']['halves'])


if __name__=='__main__':
    assert sys.argv[1]=='verify'
    for c in (sys.argv[2:] or REF):verify(c)
