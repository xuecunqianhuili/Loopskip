"""Multi-worker F5 labeling. Every B4 row has exactly two same-input solves."""
import fcntl,time
from demoplanc import *
from demo_blockc import slots, budget, PHYS
OUT=R/'shards/demo'

def inputs():
    plan=read('plans/demo.json')
    spec=plan['spec']
    assert canon(spec)==plan['signature'] and spec['plan']==digest('plans/demo.npz')
    assert spec['source']==digest('src/demoplanc.py') and spec['samples']==digest('plans/demo_samples.jsonl')
    assert spec['policy']==WEIGHT and spec['stats']==STATS and spec['noise']==NOISE
    indices=npz('plans/demo.npz')
    assert indices['row'].shape==(N_SHARDS*SHARD,)
    assert np.array_equal(indices['shard'],np.arange(N_SHARDS*SHARD)//SHARD)
    assert np.array_equal(indices['slot'],np.arange(N_SHARDS*SHARD)%4)
    return indices

def signature():
    src=['src/democ.py','src/demoplanc.py','src/demo_blockc.py','src/demo_enginec.py','plans/demo.json',
          '../R15/src/labels.py','../R15/src/labels_features.py','../R14A_F5/src/paths14.py',
          '../R14C/src/paths14b.py','../R10F/src/inference.py','../../third_git/LoopedWAM/src/loopedwam/models/elastic.py']
    return dict(files={p:digest(p) for p in src},noise=NOISE,model=WEIGHT,stats=STATS)

def merged(rows):
    return {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}

def batch(p,data,q,j):
    import torch
    from labels import errors
    sl=slice(4*j,4*(j+1))
    d={k:v[sl] for k,v in q.items()}
    idx=d['row']
    assert np.array_equal(data.tasks[idx],d['task']) and np.array_equal(data.keys[idx].astype('U64'),d['key'])
    args=data.args(p,'R21C',j)
    frame=p.prefill(args)
    z=frame.z.cpu().numpy().copy()
    assert z.shape==(4,8,7) and all(sha(v.tobytes())==NOISE for v in z)
    result=[];normal=[];actual=[];union=[]
    for k in ('m0','m1'):
        ids=list(map(int,d[k]))
        p.force=ids.copy()
        physical=p.solve(frame)
        assert p.ids==ids and np.array_equal(z,frame.z.cpu().numpy())
        merged_id=int(np.bitwise_or.reduce(ids))
        assert p.batch_slots==slots(merged_id)
        assert p.calls==[(s,PHYS[s]) for s in sum(p.batch_slots,[])]
        assert p.last_normalized.dtype==physical.dtype==torch.float32
        assert p.last_normalized.shape==physical.shape==(4,8,7)
        result.append(physical)
        normal.append(p.last_normalized)
        actual.append(np.asarray(p.ids,np.int64))
        union.append([merged_id]*4)
        p.force=None
    raw=p.features
    assert raw.shape==(4,7176) and raw.dtype==torch.float32
    assert torch.equal(raw[:,-8:],p.state.forward(args[1]))
    d.update(x=raw.cpu().numpy(),normalized=torch.stack(normal,dim=1).cpu().numpy(),
             physical=torch.stack(result,dim=1).cpu().numpy(),masks=np.stack(actual,1),union=np.stack(union,1))
    d.update({k:v for k,v in errors(d['normalized'],d['physical'],data.gt,idx).items() if k in ('cmd','E6','Eg','E')})
    for k,v in d.items():
        if v.dtype.kind=='f':assert np.isfinite(v).all(),(j,k)
    return d

def shard(k):return OUT/f'{k:03d}.npz'
def check_shard(k,sig):
    path=shard(k);side=path.with_suffix('.sha256')
    if not side.is_file():return False
    h=side.read_text().split()
    assert len(h)==2 and h[1]==sig and path.is_file() and digest(path)==h[0],('mismatched shard / signature',path,h,sig)
    return True

def label():
    import torch
    from labels import Input
    from demo_enginec import Dynamic
    if torch.cuda.device_count()!=1:raise RuntimeError('assign exactly one GPU via R21C controller')
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    cfg=signature()
    sig=canon(cfg)
    dump('plans/demo_execution.json',dict(signature=sig,spec=cfg))
    q=inputs()
    data=Input()
    data.batches['R21C']=q['row'].reshape(-1,4)
    p=Dynamic()
    assert all(not w.requires_grad and w.dtype==torch.float32 for w in p.net.parameters())
    with torch.inference_mode():
        # Cross-card comparison of one real, deterministic mixed B4 pair.
        t0=time.monotonic()
        example=batch(p,data,q,0)
        test_hash=save_npz('checks/train_example.npz',signature=sig,**example)
        print('PASS first pair',uid,test_hash,'seconds',time.monotonic()-t0,flush=True)
        dump('checks/train_device_'+uid+'.json',dict(status='PASS',example=test_hash,signature=sig,uid=uid))
        for k in range(N_SHARDS):
            path=shard(k)
            if check_shard(k,sig):continue
            with open(R/'run'/f'demo_{k:03d}.lock','a+') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
                except BlockingIOError:continue
                if check_shard(k,sig):continue
                t0=time.monotonic()
                chunks=[example if j==0 else batch(p,data,q,j) for j in range(k*(SHARD//4),(k+1)*(SHARD//4))]
                z=merged(chunks)
                h=save_npz(path,signature=sig,noise=NOISE,**z)
                put(path.with_suffix('.sha256'),f'{h}  {sig}\n'.encode())
                print(json.dumps(dict(shard=k,rows=len(z['row']),seconds=time.monotonic()-t0,uid=uid,pid=os.getpid(),
                    sha256=h,signature=sig,time=time.time(),reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                    free_MiB=torch.cuda.mem_get_info()[0]/2**20)),flush=True)

def verify():
    q=inputs()
    cfg=read('plans/demo_execution.json')
    assert cfg['signature']==canon(cfg['spec'])
    for path,h in cfg['spec']['files'].items():
        assert digest(path)==h,('source change',path)
    gt=npz(TRUTH/'ground_truth.npz')
    chunks=[]
    files={}
    for k in range(N_SHARDS):
        assert check_shard(k,cfg['signature'])
        path=shard(k)
        files[str(path.relative_to(R))]=digest(path)
        d=npz(path)
        assert str(d.pop('signature'))==cfg['signature'] and str(d.pop('noise'))==NOISE
        for key in q:assert np.array_equal(q[key][SHARD*k:SHARD*(k+1)],d[key]),(key,k)
        assert d['x'].shape==(SHARD,7176) and d['x'].dtype==np.float32 and np.isfinite(d['x']).all()
        u=d['normalized'];a=d['physical']
        assert a.shape==u.shape==(SHARD,2,8,7) and a.dtype==u.dtype==np.float32
        assert np.isfinite(a).all() and np.isfinite(u).all()
        assert np.array_equal(d['masks'],np.stack([d['m0'],d['m1']],axis=1))
        expected=np.repeat(np.bitwise_or.reduce(d['masks'].reshape(-1,4,2),axis=1),4,axis=0)
        assert np.array_equal(d['union'],expected)
        idx=d['row']
        assert np.array_equal(d['key'],gt['key'][idx].astype('U64'))
        e6=np.abs(u[...,:6].astype('f8')-gt['u'][idx,None,:,:6]).mean((2,3))
        cmd=np.where(a[...,6]>.5,-1,np.where(a[...,6]<.5,1,0))
        eg=(cmd!=gt['cmd'][idx,None,:]).mean(2)
        assert np.array_equal(cmd,d['cmd']) and np.array_equal(e6,d['E6']) and np.array_equal(eg,d['Eg'])
        assert np.array_equal(e6+0.1*eg,d['E'])
        chunks.append({key:d[key] for key in ('x','m0','m1','masks','E','row','key','split','task')})
    return merged(chunks),files

if __name__=='__main__':
    if sys.argv[1]=='worker':label()
    elif sys.argv[1]=='verify':
        d,files=verify()
        print('PASS',len(d['key']),canon(files))
    else:raise ValueError(sys.argv)
