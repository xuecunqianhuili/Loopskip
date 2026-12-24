"""Conditional M1 export from the terminal EMA, then independent canonical and clean forward checks."""
from pathlib import Path
import os
import subprocess
import sys
import time

import torch
from common import OUT, C, STORE, OFFICIAL_STATS_SHA, read, digest, save
from policy09 import TARGETS, payload
from state09 import hashstate, publish, verified
from student11 import C3, C3_SHA, N_UPDATES, require_trigger, trace_deployment

FULL=OUT/'checkpoints/M1/step_02170.pt'
EMA=FULL.with_name('ep1_ema.pt')
M1=STORE/'M1_merged.pt'
RECEIPT=C/'matrices_M1.json'


def terminal(path):
    require_trigger()
    path=Path(path).resolve()
    assert path==FULL and digest(C3)==C3_SHA
    state=verified(path)
    assert state['step']==N_UPDATES and state['contract']['base_sha256']==C3_SHA
    assert 'head' not in state
    expected={f'{name}.{side}' for name in TARGETS for side in ('A','B')}
    assert state['ema'].keys()==state['lora'].keys()==expected and len(expected)==48
    for k,a in state['ema'].items():
        b=state['lora'][k]
        assert a.dtype==b.dtype==torch.float32 and a.shape==b.shape and a.data_ptr()!=b.data_ptr()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert hashstate(state['ema'])!=hashstate(state['lora'])
    return state


def archive(state):
    # The terminal checkpoint itself remains the permanent full archive. EMA is independently readable.
    if not EMA.with_suffix('.json').exists():
        publish(EMA,dict(step=N_UPDATES,ema=state['ema'],contract=state['contract']))
    st=verified(EMA)
    assert st['step']==N_UPDATES and st['contract']==state['contract']
    assert hashstate(st['ema'])==hashstate(state['ema'])
    return st['ema']


def same(x,y):
    return x.dtype==y.dtype==torch.float32 and x.shape==y.shape and torch.equal(x.view(torch.int32),y.view(torch.int32))


def audit(state):
    meta=read(M1.with_suffix('.json'))
    assert meta['sha256']==digest(M1) and meta['bytes']==M1.stat().st_size
    assert meta['step']==N_UPDATES and meta['path']==str(M1)
    base,dst=payload(C3),payload(M1)
    assert set(base)==set(dst) and dst['stats_sha256']==OFFICIAL_STATS_SHA
    assert dst['step']==N_UPDATES and dst['training_state']==dict(ema=True,update=N_UPDATES)
    changed={}
    unchanged=0
    aliases={}
    target={f'blocks.{i}.self_attn.{op}.weight' for i in range(3,9) for op in 'qkvo'}
    assert len(target)==24 and {x+'.weight' for x in TARGETS}==target
    for group in base:
        if group not in ('mot','step_condition','proprio_encoder','student_action'):
            if group not in ('step','training_state'):
                assert base[group]==dst[group]
            continue
        assert base[group].keys()==dst[group].keys()
        for name,w in base[group].items():
            x=dst[group][name]
            key=name.removeprefix('mixtures.action.')
            if group=='student_action':
                full_key='mixtures.action.'+name
                assert x.data_ptr()==dst['mot'][full_key].data_ptr()
                aliases[name]=full_key
            if key not in target:
                assert same(w,x),(group,name)
                unchanged+=1
                continue
            z=key.removesuffix('.weight')
            a,b=state['ema'][z+'.A'],state['ema'][z+'.B']
            assert a.shape==(32,w.shape[1]) and b.shape==(w.shape[0],32)
            assert same(w+torch.mm(b,a),x) and not same(w,x)
            if group=='student_action':
                residue=(x.double()-w.double()-torch.einsum('ir,rj->ij',b.double(),a.double())).abs().max().item()
                assert residue<1.e-6
                changed[key]=dict(sha256=hashstate(x),shape=list(x.shape),delta_norm=(x-w).norm().item(),
                                  max_fp64_error=residue)
    assert len(aliases)==338 and changed.keys()==target and unchanged>0
    result=dict(status='PASS',path=str(M1),sha256=meta['sha256'],step=N_UPDATES,
                base=str(C3),base_sha256=C3_SHA,stats_sha256=OFFICIAL_STATS_SHA,
                aliases=aliases,changed=changed,unchanged=unchanged,
                ema_sha256=hashstate(state['ema']),online_sha256=hashstate(state['lora']),
                source=digest(__file__),archives={str(p):digest(p) for p in (FULL,EMA)})
    save(RECEIPT,result)
    return result


@torch.no_grad()
def merge(checkpoint_path=FULL):
    state=terminal(checkpoint_path)
    ema=archive(state)
    if not M1.with_suffix('.json').exists():
        p=payload(C3)
        assert len(TARGETS)==len(set(TARGETS))==24
        for name in TARGETS:
            key=name+'.weight'
            w=p['student_action'][key]
            assert w.data_ptr()==p['mot']['mixtures.action.'+key].data_ptr()
            folded=w + ema[name+'.B'] @ ema[name+'.A']
            p['student_action'][key]=p['mot']['mixtures.action.'+key]=folded
        p.update(step=N_UPDATES,training_state=dict(ema=True,update=N_UPDATES))
        publish(M1,p)
        del p
    return audit(state)


@torch.no_grad()
def child(mode,receipt):
    from devices import require,MAP
    from paths11 import Resident
    require_trigger()
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ and torch.cuda.device_count()==1
    idx=int(os.environ['R08_GPU'])
    require(idx)
    meta=read(RECEIPT)
    assert meta['status']=='PASS' and meta['source']==digest(__file__)
    assert meta['sha256']==digest(M1)
    if mode=='canonical':
        # Independently fold the EMA into a freshly loaded C3 network. The M1 file supplies no tensors.
        state=terminal(FULL)
        assert meta['ema_sha256']==hashstate(state['ema'])
        p=Resident('C3_canonical',C3)
        action=p.net.student_action
        for block in range(3,9):
            for op in 'qkvo':
                key=f'blocks.{block}.self_attn.{op}'
                weight=action.get_submodule(key).weight
                a,b=state['ema'][key+'.A'],state['ema'][key+'.B']
                merged=weight.cpu()+torch.mm(b,a)
                assert hashstate(merged)==meta['changed'][key+'.weight']['sha256']
                weight.copy_(merged)
        traces=trace_deployment(p,native=True)
    else:
        assert mode=='clean'
        p=Resident('M1',M1)
        assert not any('lora' in k.lower() or 'aux' in k or 'future_head' in k for k in p.net.state_dict())
        traces=trace_deployment(p)
    save(receipt,dict(status='PASS',pid=os.getpid(),gpu=idx,uuid=MAP[idx]['visible'],
                      mode=mode,traces=traces,sha256=meta['sha256'],source=digest(__file__)))


def verify_forward():
    """Run in the easywam deployment environment, using two fresh processes on the same UUID."""
    require_trigger()
    meta=read(RECEIPT)
    assert meta['status']=='PASS' and meta['source']==digest(__file__)
    assert digest(M1)==meta['sha256']
    receipts=[]
    stamp=time.time_ns()
    for mode in ('canonical','clean'):
        path=C/f'merge_M1_{mode}_{stamp}.json'
        subprocess.run([os.environ['EASY'],str(Path(__file__).resolve()),'_child',mode,str(path)],check=True)
        receipts.append(path)
    canonical,clean=map(read,receipts)
    assert canonical['pid']!=clean['pid'] and canonical['uuid']==clean['uuid']
    assert canonical['traces']==clean['traces'] and len(clean['traces'])==24
    assert canonical['sha256']==clean['sha256']==meta['sha256']
    result=dict(status='PASS',sha256=meta['sha256'],step=N_UPDATES,base_sha256=C3_SHA,
                ema_sha256=meta['ema_sha256'],checkpoint_sha256=meta['archives'][str(FULL)],
                source=digest(__file__),aliases=len(meta['aliases']),changed=len(meta['changed']),
                unchanged=meta['unchanged'],uuid=clean['uuid'],bitwise=True,
                evidence={str(p):digest(p) for p in [RECEIPT,*receipts]})
    save(C/'merge_M1.json',result)
    return result


if __name__=='__main__':
    if sys.argv[1:]==['export']:
        print('M1 terminal EMA',merge()['sha256'])
    elif sys.argv[1:]==['verify']:
        print(verify_forward())
    elif len(sys.argv)==4 and sys.argv[1]=='_child':
        path=Path(sys.argv[3]).resolve()
        assert path.parent==C and path.name.startswith('merge_M1_') and not path.exists()
        child(sys.argv[2],path)
    else:
        raise SystemExit('expected export or verify')
