"""Durable full snapshots and standalone EMA weights with a recoverable publication journal."""
import csv,random,shutil,time
import numpy as np
import torch
from common import *
from devices import now
from model08 import evaluation_payload

LATEST=OUT/'checkpoints/latest.pt'
TEST=C/'tmp_ckpt_test'
MANIFEST=OUT/'manifest.json'
JOURNAL=LOG/'publishing.json'
MILESTONES=(10,15,20,25,30)

def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def atomic_write(path,obj):
    tmp=path.with_suffix('.pt.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    h=digest(tmp)
    return tmp,dict(sha256=h,size_bytes=tmp.stat().st_size,step=obj['step'],path=str(path))

def register(path,entry):
    key=str(path.relative_to(OUT))
    assert path.stat().st_size==entry['size_bytes']
    data=read(MANIFEST) if MANIFEST.exists() else dict(files={},source_sha256=OFFICIAL_SHA,
        stats_sha256=OFFICIAL_STATS_SHA,horizon=8)
    if path!=LATEST and key in data['files']:
        assert entry==data['files'][key]
    data['files'][key]=entry
    save(MANIFEST,data)
    tmp=OUT/'weights.sha256.tmp'
    tmp.write_text(''.join(f"{v['sha256']}  {k}\n" for k,v in sorted(data['files'].items())))
    tmp.replace(OUT/'weights.sha256')
    fsync_dir(OUT)
    with (LOG/'saves.jsonl').open('a') as f:
        print(json.dumps(dict(utc=now(),**entry)),file=f,flush=True)
        os.fsync(f.fileno())

def finish_publish(recover=False):
    j=read(JOURNAL)
    path=Path(j['entry']['path'])
    tmp=Path(j['tmp'])
    assert path.parent in (LATEST.parent,STORE) and tmp.parent==path.parent
    if tmp.exists():
        if recover: assert digest(tmp)==j['entry']['sha256']
        if path==LATEST: os.replace(tmp,path)
        else:
            if not path.exists(): os.link(tmp,path)
            assert tmp.samefile(path)
            tmp.unlink()
    if recover: assert digest(path)==j['entry']['sha256']
    fsync_dir(path.parent)
    register(path,j['entry'])
    JOURNAL.unlink()
    fsync_dir(LOG)

def publish(path,obj,trial=False):
    if not trial and path!=LATEST: assert not path.exists()
    tmp,entry=atomic_write(path,obj)
    if trial:
        os.replace(tmp,path)
        fsync_dir(path.parent)
        save(path.with_suffix('.json'),entry)
    else:
        assert not JOURNAL.exists()
        save(JOURNAL,dict(tmp=str(tmp),entry=entry))
        fsync_dir(LOG)
        finish_publish()
    return entry

def registered(path):
    record=read(MANIFEST)['files'][str(path.relative_to(OUT))]
    assert path.stat().st_size==record['size_bytes'] and digest(path)==record['sha256']
    return record

def milestones(ema,step):
    if step%PER_EPOCH or step//PER_EPOCH not in MILESTONES: return
    epoch=step//PER_EPOCH
    w=STORE/f'H8_ep{epoch}_ema.pt'
    if not w.exists(): entry=publish(w,evaluation_payload(ema,step))
    else: entry=registered(w)
    assert entry['step']==step
    idx=LATEST.parent/w.name
    if not idx.is_symlink(): idx.symlink_to('../weights/'+w.name)
    assert idx.resolve()==w
    register(idx,dict(entry,path=str(idx)))
    if epoch in (15,30):
        p=LATEST.parent/f'ckpt_ep{epoch}.pt'
        if not p.exists(): os.link(LATEST,p)
        assert p.samefile(LATEST)
        entry=read(MANIFEST)['files']['checkpoints/latest.pt']
        assert entry['step']==step
        register(p,dict(entry,path=str(p)))
    fsync_dir(LATEST.parent)

def rng_state():
    a,b,c,d,e=np.random.get_state()
    return dict(python=random.getstate(),numpy=(a,b.tolist(),c,d,e),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

def set_rng(r):
    random.setstate(r['python'])
    a,b,c,d,e=r['numpy']
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))
    torch.set_rng_state(r['cpu'])
    torch.cuda.set_rng_state(r['cuda'])

def state(net,ema,opt,sched,step,states,cfg,elapsed):
    obj=dict(model_state_dict=net.state_dict(),ema_state_dict=ema,optimizer_state_dict=opt.state_dict(),
        scheduler_state_dict=sched.state_dict(),step=step,epoch=(step-1)//PER_EPOCH+1,
        rng_states=states,config=cfg,horizon=8,stats_sha256=OFFICIAL_STATS_SHA,elapsed=elapsed)
    validate(obj,cfg)
    return obj

def validate(obj,cfg):
    if obj['stats_sha256']!=OFFICIAL_STATS_SHA or digest(STATS)!=OFFICIAL_STATS_SHA:
        raise ValueError('stats_sha256 mismatch')
    step=obj['step']
    assert obj['config']==cfg and obj['horizon']==8 and 1<=step<=STEPS
    assert obj['epoch']==(step-1)//PER_EPOCH+1 and len(obj['rng_states'])==8
    assert obj['model_state_dict'].keys()==obj['ema_state_dict'].keys()
    opt=obj['optimizer_state_dict']
    assert len(opt['state'])==len(obj['model_state_dict'])
    assert all(int(x['step'])==step for x in opt['state'].values())
    sch=obj['scheduler_state_dict']
    assert sch['step']==step and sch['lr']==[g['lr'] for g in opt['param_groups']]

def read_training(path,cfg):
    obj=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    validate(obj,cfg)
    return obj

def restore_curve(path,step):
    if not path.exists():
        assert not step
        return
    with path.open() as f:
        rows=f.readlines()
    assert len(rows)>step and (not step or int(rows[step].split(',')[0])==step)
    if len(rows)>step+1:
        shutil.copy2(path,LOG/f'metrics_before_resume_{time.time_ns()}.csv')
        tmp=path.with_suffix('.tmp')
        tmp.write_text(''.join(rows[:step+1]))
        tmp.replace(path)
