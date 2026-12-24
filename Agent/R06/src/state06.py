"""Checkpoint schema. 'source' always identifies the upstream official policy."""
from common import meta,validate,PER_EPOCH,STEPS,atom_tensor
import csv,io,os,shutil,torch,time

def training_meta(stage,step,parent_sha256,elapsed):
    assert stage in ('P1','P2') and 1<=step<=STEPS and len(bytes.fromhex(parent_sha256))==32
    return dict(**meta(),stage=stage,step=step,parent_sha256=parent_sha256,
                epoch=step/PER_EPOCH,elapsed=elapsed)

def check_training(raw,stage,parent_sha256):
    validate(raw)
    assert raw['stage']==stage and raw['parent_sha256']==parent_sha256
    assert 1<=raw['step']<=STEPS and raw['epoch']==raw['step']/PER_EPOCH

def read_training(path,stage,parent_sha256):
    raw=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    check_training(raw,stage,parent_sha256)
    return raw

def write_restart(path,obj,trainable,ema,opt,states):
    assert set(trainable)==set(ema)
    atom_tensor(path,dict(**obj,raw={k:p.detach() for k,p in trainable.items()},
                         ema=ema,optimizer=opt.state_dict(),rng=states))
    saved=read_training(path,obj['stage'],obj['parent_sha256'])
    assert saved['step']==obj['step'] and saved['raw'].keys()==saved['ema'].keys()==trainable.keys()
    assert len(saved['rng'])==len(states)
    assert saved['optimizer']['param_groups']==opt.state_dict()['param_groups']

def restore_curve(path,step):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    keep=[r for r in rows if int(r['step'])<=step]
    assert int(keep[-1]['step'])==step
    if len(keep)==len(rows):return
    shutil.copy2(path,path.with_suffix(f'.before_resume_{time.time_ns()}.csv'))
    tmp=path.with_suffix('.pending')
    with tmp.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(keep[0]))
        w.writeheader();w.writerows(keep)
    tmp.replace(path)

