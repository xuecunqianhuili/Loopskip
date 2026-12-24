"""Conditional M1 export from the terminal EMA, then independent canonical and clean forward checks."""
from pathlib import Path
import os
import subprocess
import sys
import time

import torch
from common import OUT, C, STORE, OFFICIAL_STATS_SHA, read, digest, save, canonical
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
    cfg=state['contract']
    train=read(C/'train_M1.json')
    reg=read(C/'regression11.json')
    gpu_file=OUT/'plans/train_gpus.json'
    assert gpu_file.with_suffix('.sha256').read_text()==f'{digest(gpu_file)}  {gpu_file.name}\n'
    gpu=read(gpu_file)
    manifest=read(OUT/'plans/manifest.json')
    assert cfg['type']=='formal' and cfg['base_sha256']==C3_SHA
    assert cfg['manifest']==gpu['manifest_sha256']==digest(OUT/'plans/manifest.json')
    assert cfg['decision']==gpu['decision_sha256']==digest(OUT/'plans/decision_42.json')
    assert cfg['gpu_plan_sha256']==digest(gpu_file) and cfg['recipe']==manifest['training']
    assert cfg['world']==4 and cfg['lanes']==[[i,i+4] for i in range(4)]
    assert cfg['physical_ids']==gpu['ids']==train['ids']==reg['ids']
    assert len(set(gpu['ids']))==len(gpu['ids'])==4 and set(gpu['ids'])<=set(range(7))
    uuids={x['gpu']:x['uuid'] for x in manifest['protocol']['topology']}
    assert cfg['uuids']==[uuids[i] for i in gpu['ids']]
    assert cfg['micro']==train['micro']==reg['micro'] and cfg['micro']*cfg['accum']==32
    assert cfg['stats']==OFFICIAL_STATS_SHA and cfg['inputs']==digest(C/'inputs.json')
    assert cfg['zero_sha256']==digest(C/'zero_deployment.json')
    assert cfg['initial']==read(C/'zero_deployment.json')['initial']
    assert all(digest(OUT/f'src/{n}.py')==sha for n,sha in cfg['source'].items())
    assert train['status']==reg['status']=='PASS' and train['mode']=='formal' and reg['mode']=='verify'
    assert train['contract']==canonical(cfg) and reg['contract']==canonical(dict(cfg,type='sandbox'))
    assert train['regression_sha256']==digest(C/'regression11.json') and train['first12_exact']
    assert train['valid_windows']==277713 and train['checkpoint']==str(FULL)
    assert train['sha256']==read(FULL.with_suffix('.json'))['sha256']
    assert train['step']==state['step']==state['data_cursor']==N_UPDATES
    assert train['ema_sha256']==hashstate(state['ema']) and train['lora_sha256']==hashstate(state['lora'])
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


def check_archives():
    # Read-only validation. Never rebuild a missing permanent archive during verification.
    state=terminal(FULL)
    archived=verified(EMA)
    assert archived['step']==N_UPDATES and archived['contract']==state['contract']
    assert hashstate(archived['ema'])==hashstate(state['ema'])
    meta=read(RECEIPT)
    assert meta['status']=='PASS' and meta['source']==digest(__file__)
    assert meta['step']==N_UPDATES and meta['base_sha256']==C3_SHA
    assert meta['ema_sha256']==hashstate(archived['ema']) and meta['online_sha256']==hashstate(state['lora'])
    assert meta['archives']=={str(p):read(p.with_suffix('.json'))['sha256'] for p in (FULL,EMA)}
    assert meta['path']==str(M1) and meta['sha256']==digest(M1)
    assert read(M1.with_suffix('.json'))==dict(path=str(M1),bytes=M1.stat().st_size,
                                              step=N_UPDATES,sha256=meta['sha256'])
    return state,meta


def verify_forward():
    """Run in the easywam deployment environment, using two fresh processes on the same UUID."""
    _,meta=check_archives()
    receipts=[]
    stamp=time.time_ns()
    for mode in ('canonical','clean'):
        path=C/f'merge_M1_{mode}_{stamp}.json'
        proc=subprocess.run([os.environ['EASY'],str(Path(__file__).resolve()),'_child',mode,str(path)])
        if proc.returncode==75 or proc.returncode<0:
            raise SystemExit(75)
        proc.check_returncode()
        receipts.append(path)
    canonical,clean=map(read,receipts)
    assert canonical['status']==clean['status']=='PASS'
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
