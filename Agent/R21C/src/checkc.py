"""Per-card checks for R21C. Run after dispatch has assigned a single GPU."""
import os, sys, torch
from common import read, digest, save
from pathlib import Path
from step0c import hext, as_np, INPUT, inputs, capture, bitcheck, stack
from paths14b import Resident as Static, WEIGHT, SHA
from devices import MAP
from adapter.eval_libero import to_libero_actions
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_SLOTS=[[0,1,2,13]+list(range(21,30)),[0,1,2,3,5,6,7]+list(range(9,30))]
PHYS=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]

@torch.inference_mode()
def pilot(g):
    assert digest(WEIGHT)==SHA
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==MAP[g]['visible']
    p=Static(case='pilot',route='P42')
    mem_load=torch.cuda.max_memory_reserved()/2**20
    obs=torch.load(INPUT,map_location='cpu',weights_only=True)
    args=inputs(p,obs,4)
    p.path_key=EXAMPLE_SLOTS
    out,cmd,details,trace=capture(p,args)
    for step,slots in zip(trace['steps'],EXAMPLE_SLOTS,strict=True):
        assert step['slot']==step['read_k']==step['read_v']==slots
        assert step['attn']==step['ffn']==[PHYS[s] for s in slots]
        del step['d']
    assert len(p.calls)==41
    rec=dict(gpu=g,uuid=MAP[g]['visible'],status='PASS',stack=stack(),
        fixture=digest(INPUT),model=SHA,slots=EXAMPLE_SLOTS,trace=trace,pid=os.getpid(),
        load_MiB=mem_load,first_MiB=torch.cuda.max_memory_reserved()/2**20)
    save(ROOT/'checks'/f'block_pilot_{g}.json',rec)
    print(rec,flush=True)

if __name__=='__main__' and '--pilot' in sys.argv:
    pilot(int(os.environ['R08_GPU']))
    sys.exit()

import numpy as np
import hashlib, json, fcntl, itertools
from contextlib import ExitStack
from unittest.mock import patch
from common import canonical
from step0c import Reads
from loopedwam.models import elastic
from loopedwam.data.text import DEFAULT_PROMPT
from adapter.eval_libero import format_views
import blockc as bc
import enginec as eng

R08=ROOT.parent/'R08C_150min'
def independent(code):
    # Expand original slots directly, independent of packed dispatch and bc.slots.
    return [[s for s in range(30) if s<3 or s>20 or code&(1<<(s-3))],
            [s for s in range(30) if s<3 or s>8 or code&(1<<(s+15))]]

def reference(x,price,mode):
    """Maximize conditional Q over all 42 K masks; no incremental D formula."""
    best=None
    for k in range(64):
        if k.bit_count()<3:continue
        qs=[v+(x[24+j] if j<6 and k&(1<<j) else 0.) for j,v in enumerate(x[:18])]
        keep=[j for j,v in enumerate(qs) if v>price] if mode=='Adaptive' else sorted(range(18),key=lambda j:-qs[j])[:6-k.bit_count()]
        value=sum(qs[j] for j in keep)+sum(x[18+j] for j in range(6) if k&(1<<j))
        if mode=='Adaptive':value-=price*(len(keep)+k.bit_count()-6)
        code=(k<<18)+sum(1<<j for j in keep)
        candidate=(value,-k.bit_count(),-k,code)
        if best is None or candidate>best:best=candidate
    return best[-1]

def decoder_check(device):
    gen=torch.Generator(device='cpu').manual_seed(42)
    probes=torch.cat([torch.zeros(1,30),torch.ones(1,30),-torch.ones(1,30),
                      torch.randint(-3,4,(256,30),generator=gen).float(),torch.randn(256,30,generator=gen)])
    x=probes.to(device)
    prices=[0.,1/128,.125,.25,.5,.75,1.,1.5,2.,4.,8.,32.]
    last=None
    for mode in ('Adaptive','Fixed42'):
        for price in prices if mode=='Adaptive' else [0.]:
            masks=bc.decode(x,price,mode).cpu()
            costs=36+masks.sum(dim=1)
            assert costs.min()>=39 and costs.max()<=60
            if mode=='Adaptive':
                if price==0.:assert costs[:3].tolist()==[39,60,39]
                if last is not None:assert (costs<=last).all()
                last=costs
            else:assert (costs==42).all()
            for row,bit in zip(probes.tolist(),masks.tolist(),strict=True):
                code=bc.pack(bit)
                assert bc.bits(code)==[int(x) for x in bit]
                assert bc.slots(code)==independent(code)
                assert code==reference(row,price,mode),(row,price,mode,code,reference(row,price,mode))
        for val in (float('nan'),float('inf'),-float('inf')):
            for z,pr in ((torch.full((2,30),val,device=device),0.),(x,val)):
                try:bc.decode(z,pr,mode)
                except ValueError:pass
                else:raise AssertionError('nonfinite input accepted')
    # Embed six free bits in the actual decoder. Three k's always on, all other positions off.
    x=torch.randint(-5,6,(128,30),generator=gen).float()
    x[:,3:18]=-1000.
    x[:,21:24]=1000.
    designs=torch.tensor([bc.design((56<<18)|a|(k<<18)) for a,k in itertools.product(range(8),repeat=2)])
    for mode in ('Adaptive','Fixed42'):
        opts=designs if mode=='Adaptive' else designs[designs[:,:24].sum(1)==6]
        for price in (0.,.5,3.):
            y=bc.decode(x.to(device),price,mode).cpu()
            chosen=torch.cat((y,y[:,:6]&y[:,18:]),dim=1)
            obj=(x.double() @ opts.double().T - price*(opts[:,:24].sum(1)-6)).max(1).values
            achieved=(chosen*x.double()).sum(1)-price*(y.sum(1)-6)
            assert torch.equal(obj,achieved)
    from paths21 import LOGICAL21
    assert sorted([independent(m) for m in bc.OLD])==sorted(LOGICAL21)
    assert bc.EXAMPLE not in bc.OLD and bc.slots(bc.EXAMPLE)==EXAMPLE_SLOTS
    result=dict(status='PASS',rules=bc.RULES,legal=11_010_048,legacy=61,
                trials=len(probes),prices=prices,enumerated_k=42,small_brute_force=[len(x),64],
                example=bc.EXAMPLE,slots=EXAMPLE_SLOTS,device=str(device))
    print(result,flush=True)
    return result

if __name__=='__main__' and '--cpu' in sys.argv:
    save(ROOT/'checks/block_decoder.json',decoder_check('cpu'))
    sys.exit()

def fixture(p):
    if not p.native:
        assert digest(INPUT)=='44e28523210ad2ed40aeef2da351bbeae90f6008300927c51ad8226b4c76d4da'
        return torch.load(INPUT,map_location='cpu',weights_only=True)
    path=R08/'checks/b1_inputs.npz'
    assert digest(path)==read(R08/'checks/D0/structure.json')['historical_input']
    with np.load(path,allow_pickle=False) as src:
        return dict(images=torch.stack([format_views((a,w)) for a,w in zip(src['a'],src['b'])]),
                    states=torch.as_tensor(src['c']),prompts=[DEFAULT_PROMPT.format(task=str(t)) for t in src['e']])

def _stack(p,g):
    prop=torch.cuda.get_device_properties(0)
    assert 'GPU-'+str(prop.uuid)==MAP[g]['visible']==os.environ['CUDA_VISIBLE_DEVICES']
    assert torch.cuda.device_count()==1
    if not p.native:
        rec=stack()
        assert rec==read(ROOT.parent/'R14C/checks/actual_trace.json')['BS2-42']['stack']
        return rec
    state=dict(device=prop.name,compute=[prop.major,prop.minor],torch=str(torch.__version__),
               benchmark=torch.backends.cudnn.benchmark,deterministic=torch.are_deterministic_algorithms_enabled(),
               matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
               sdpa={k:getattr(torch.backends.cuda,k+'_sdp_enabled')() for k in ['flash','math','mem_efficient','cudnn']})
    assert state==read(R08/'plans/protocol.json')['numeric']
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    return state

def _sha(data):
    return hashlib.sha256(data).hexdigest()

def _record(p,out,details):
    cmds=np.stack([to_libero_actions(row) for row in as_np(out)])
    assert torch.isfinite(out).all() and torch.isfinite(p.features).all()
    assert tuple(out.shape)==(len(p.ids),p.action_horizon,7)
    assert len(details)==2 and p.calls==[(s,PHYS[s]) for s in sum(p.batch_slots,[])]
    assert all(hext(n)==eng.NOISE[p.action_horizon] for n in p.noise)
    active=list(range(len(p.ids))) if p.active is None else p.active
    expected=[[s for s in range(30) if any(s in independent(p.ids[i])[j] for i in active)] for j in (0,1)]
    assert p.batch_slots==expected
    assert all(independent(p.ids[i])==bc.slots(p.ids[i]) for i in active)
    return dict(ids=p.ids,active=active,union=p.batch_slots,physical=len(p.calls),noise=hext(p.noise),
                v=[hext(d[3]) for d in details],z=[hext(d[4]) for d in details],action=hext(out),
                command=_sha(cmds.tobytes()),prefix=_sha(cmds[:,:p.exec_prefix].tobytes()),features=hext(p.features))

def _cohort(p):
    # Router signatures are independent of both policy and case. Hash parameters
    # and persistent buffers, including normalizers when supplied as buffers.
    if p.router is None:return None
    if hasattr(p.router,'state_dict'):
        return {k:hext(t.contiguous().reshape(-1)) for k,t in p.router.state_dict().items()}
    return type(p.router).__name__

@torch.inference_mode()
def certify(p,g,native=False):
    """Replay before assigning a new worker. Never modify older card certificates."""
    assert p.native==native and p.active is None
    saved=p.force
    folder=(ROOT/'native_e' if native else ROOT)/'checks'
    numerics=_stack(p,g)
    args=inputs(p,fixture(p),4)
    identity=dict(assets=p.assets,protocol=read(folder.parent/'plans/protocol.json')['signature'],
                  code={k:digest(ROOT/f'src/{k}.py') for k in ('enginec','blockc','checkc')},
                  numerics=numerics,router=_cohort(p),price=p.price,mode=p.mode)
    sig=canonical(identity)
    proof={}
    try:
        for key,masks,active in [('new',[bc.EXAMPLE]*4,None),
                             ('mixed',[bc.BS42,bc.EXAMPLE,bc.FULL,7<<18],[0,1,3]),
                             ('router',None,None)]:
            if p.router is None and masks is None:continue
            p.active=active;p.force=masks
            details=[]
            out=p.plan(args,details=details)
            v=_record(p,out,details)
            if p.router is not None:
                scores=p.scores.tolist()
                assert p.decoded==[reference(row,p.price,p.mode) for row in scores]
                v.update(scores=scores,decoded=p.decoded)
            if masks is None:assert p.ids==p.decoded
            else:assert p.ids==masks
            proof[key]=v
    finally:
        p.force=saved;p.active=None
    anchor=folder/f'block_anchor_{sig}.json'
    path=folder/f'block_gpu{g}_{sig}.json'
    with (folder/'block_anchor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        check=dict(signature=sig,spec=identity,proof=proof)
        if not anchor.exists():save(anchor,check)
        assert read(anchor)==check,('device drift',g,anchor)
        result=dict(status='PASS',signature=sig,anchor=str(anchor),anchor_sha256=digest(anchor),uuid=MAP[g]['visible'],gpu=g)
        if not path.exists():save(path,result)
        assert read(path)==result
    print('certified',path,flush=True)
    return path
