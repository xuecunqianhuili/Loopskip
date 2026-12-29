"""R21C immutable sampling design and optional read-only reconstruction of old paths."""
from pathlib import Path
import hashlib, json, os, io, tempfile, sys, itertools
from collections import Counter, defaultdict
import numpy as np
assert __debug__
R=Path(__file__).resolve().parents[1]
A=R.parent
TRUTH=A/'R12A/plans'
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
QUOTA={'train':256,'dev':32}
N_SHARDS=360
SHARD=32
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
WEIGHT='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
STATS='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
ROUTER17='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
SEED=2103042

def sha(buf):return hashlib.sha256(buf).hexdigest()
def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def canon(obj):return sha(encode(obj))
def read(path):return json.loads((R/path).read_bytes())
def digest(path):
    h=hashlib.sha256()
    with (R/path).open('rb') as f:
        for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
    return h.hexdigest()
def npz(file):
    with np.load(R/file,allow_pickle=False) as z:return dict(z)
def put(path,data):
    """Install once. Never replace a concurrent valid artifact."""
    p=(R/path).resolve()
    assert p.is_relative_to(R)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,prefix='.part-') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        try:os.link(f.name,p)
        except FileExistsError:pass
        finally:os.unlink(f.name)
        fd=os.open(p.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    assert p.read_bytes()==data,('different artifact exists',p)
    return sha(data)
def dump(path,obj):return put(path,encode(obj)+b'\n')
def save_npz(path,**d):
    f=io.BytesIO()
    np.savez(f,**d)
    return put(path,f.getvalue())
def unpack(ids):
    ids=np.asarray(ids,dtype=np.int64)
    assert ((ids>=0)&(ids<1<<24)).all()
    bits=(ids[...,None]>>np.arange(24))&1
    assert (bits[...,18:].sum(-1)>=3).all()
    return bits
def design(ids):
    b=unpack(ids)
    return np.concatenate([b,b[...,:6]*b[...,18:]],axis=-1)
def pack(b):
    assert len(b)==24 and b[18:].sum()>=3
    return sum(int(z)<<k for k,z in enumerate(b))

def background(rng,fixed,minimum,n):
    """Build legal base with exact cardinality, favoring 39--45."""
    allowed=[[i for i in g if i not in fixed] for g in (range(18),range(18,24))]
    forced=[sum(v for i,v in fixed.items() if (i>=18)==g) for g in range(2)]
    lo=forced[0]+max(minimum,forced[1])
    hi=sum(forced)+sum(map(len,allowed))
    n=int(np.clip(n,lo,hi))
    k=int(rng.integers(max(minimum,forced[1],n-forced[0]-len(allowed[0])),
                       min(forced[1]+len(allowed[1]),n-forced[0])+1))
    bits=np.zeros(24,np.int8)
    for i,v in fixed.items():bits[i]=v
    for group,(pool,m) in enumerate(zip(allowed,(n-k,k))):
        bits[rng.choice(pool,m-forced[group],replace=False)]=1
    assert bits.sum()==n and bits[18:].sum()>=minimum
    return bits

def pairs(count,split):
    rng=np.random.default_rng(SEED+(split=='dev'))
    nadd=round(count*2/3)
    si=np.concatenate([rng.permutation(24) for _ in range((nadd+23)//24)])[:nadd]
    schedule=rng.permutation(count)
    out=np.empty((count,2),np.int64)
    for k,h in enumerate(schedule):
        single=k<nadd
        cap=23
        target=int(rng.integers(3,7 if single else 8) if rng.random()<.8 else rng.integers(9,cap+1))
        if single:
            i=int(si[k])
            fixed={i:0}
            if i<6 or i>=18:
                fixed[(i+18)%36]=(k//24)%2
            left=background(rng,fixed,3,target)
            right=left.copy()
            right[i]=1
        else:
            i,j=map(int,rng.choice(24,2,replace=False))
            left=background(rng,{i:1,j:0},3+int(i>=18 and j<18),target)
            right=left.copy()
            right[i],right[j]=0,1
        if rng.integers(2):left,right=right,left
        out[h]=pack(left),pack(right)
    return out

def coverage(ids):
    b=unpack(ids)
    d=design(ids[:,1])-design(ids[:,0])
    flags=np.abs(d[:,:24])
    single=flags.sum(-1)==1
    swap=~single
    assert (flags[swap].sum(-1)==2).all() and (d[swap,:24].sum(-1)==0).all()
    ec={}
    for i in [*range(6),*range(18,24)]:
        select=(flags[:,i]>0)&single
        ec[str(i)]=np.bincount(b[select,0,(i+18)%36],minlength=2).tolist()
        assert min(ec[str(i)])>0
    rank=int(np.linalg.matrix_rank(d))
    assert rank==30
    row,col=np.where(flags[swap])
    a,c=col.reshape(-1,2).T
    hist=lambda x:{str(int(k)):v for k,v in sorted(Counter(x).items())}
    return dict(rank=rank,single=int(single.sum()),swap=int(swap.sum()),swap_across_steps=int(((a<18)&(c>=18)).sum()),
         swap_across_first_rounds=int(((c<18)&(a//6!=c//6)).sum()),swap_across_blocks=int((a%6!=c%6).sum()),
         singles_per_bit=flags[single].sum(0).tolist(),added=(d[:,:24]>0).sum(0).tolist(),
         removed=(d[:,:24]<0).sum(0).tolist(),changed_per_bit=flags.sum(0).tolist(),
         other_step_off_on=ec,depth=hist(36+b.sum(-1).ravel()),distinct_paths=int(len(np.unique(ids))))

def select(rows,quota):
    # Round-robin over trajectory ranks, then a stable window digest.
    grouped=defaultdict(list)
    for w in rows:grouped[w['episode_key']].append((canon(['R21C',SEED,w['key_sha256']]),w))
    selected=sorted((r,k,w) for group in grouped.values() for r,(k,w) in enumerate(sorted(group)))[:quota]
    return [w for _,_,w in selected]

def plan():
    import pyarrow.parquet as pq
    from labels_index import base_checks
    meta=base_checks()
    a=read('../R15/checks/labels.json')
    info=read('../R15/plans/labels.json')
    assert a['status']=='PASS' and a['plan']==digest('../R15/plans/labels.json')
    assert info['weight']==WEIGHT and info['noise']==NOISE and info['stats']==STATS
    assert info['source_index']==digest(TRUTH/'index.json') and info['views']==digest(A/'R12A/cache/views/ready.json')
    assert meta['counts']==a['windows']==info['windows']==dict(train=30598,dev=3372)
    assert sha(Path(__file__).read_bytes())==digest('src/demoplanc.py')
    split=read(TRUTH/'split.json')
    episodes=pq.read_table(TRUTH/'episodes.parquet',use_threads=False).to_pylist()
    assert len(episodes)==len({e['trajectory_sha256'] for e in episodes})==1712
    byep={e['episode_key']:e for e in episodes}
    assert set(split['train']).isdisjoint(split['dev']) and set(byep)==set(split['train']+split['dev'])
    batches=npz(TRUTH/'batches.npz')
    obs=npz(TRUTH/'observation.npz')
    gt=npz(TRUTH/'ground_truth.npz')
    table=pq.read_table(TRUTH/'windows.parquet',use_threads=False).to_pylist()
    windows=defaultdict(list)
    for i,w in enumerate(table):
        e=byep[w['episode_key']]
        assert w['row']==i==batches[w['split']][w['batch'],w['slot']] and w['split']==e['split']
        assert w['episode_key'] in split[w['split']] and w['valid']==8
        assert w['key_sha256']==sha(w['window_key'].encode()) and gt['key'][i]==obs['key'][i]==w['key_sha256'].encode()
        assert np.array_equal(gt['cmd'][i],np.sign(1-2*gt['physical'][i,:,6]))
        windows[w['split'],10*SUITES.index(w['suite'])+w['task_id']].append(w)
    assert len(table)==len({w['key_sha256'] for w in table})==33970
    samples=[]
    report={}
    for split_name,n in QUOTA.items():
        tab=[select(windows[split_name,t],n) for t in range(40)]
        assert all(len(z)==n for z in tab)
        collected=sum(tab,[])
        ids=pairs(len(collected),split_name)
        report[split_name]=dict(available=[len(windows[split_name,t]) for t in range(40)],
              trajectories=[len({w['episode_key'] for w in q}) for q in tab],count=len(collected),
              trajectories_selected=len({w['episode_key'] for w in collected}),**coverage(ids))
        for i,w in enumerate(collected):
            k=len(samples)
            samples.append(dict(split=split_name,key=w['key_sha256'],episode_key=w['episode_key'],row=w['row'],
                task=10*SUITES.index(w['suite'])+w['task_id'],source_batch=w['batch'],source_slot=w['slot'],
                t=w['t'],slot=k%4,batch=k//4,shard=k//SHARD,m0=int(ids[i,0]),m1=int(ids[i,1])))
    assert len(samples)==SHARD*N_SHARDS==len({w['key'] for w in samples})
    fields=('split','key','row','task','source_batch','source_slot','slot','batch','shard','m0','m1')
    data={k:np.asarray([w[k] for w in samples]) for k in fields}
    sample_hash=put('plans/demo_samples.jsonl',b''.join(encode(w)+b'\n' for w in samples))
    plan_hash=save_npz('plans/demo.npz',**data)
    spec=dict(seed=SEED,policy=WEIGHT,stats=STATS,noise=NOISE,history=a['signature'],
              index=info['source_index'],views=info['views'],plan=plan_hash,samples=sample_hash,
              shards=N_SHARDS,rows_per_shard=SHARD,source=digest('src/demoplanc.py'),quotas=QUOTA,
              per_task='rank within trajectory by window SHA256, then interleave by rank and stable hash',
              slots='new fixed B4 by manifest order, same two masks share slot, same noise and prefill',
              design='2:1 single vs swap, near-budget mixture 0.8, all 24 singles balanced, alternating R1 background',
              mask='24-bit integer LSB first a11..a36,k1..k6; implicit 36 fixed slots',counts=report)
    dump('plans/demo.json',dict(signature=canon(spec),spec=spec))
    print('plan',canon(spec),report,flush=True)

def old():
    # R21's verifier follows the exact file pointers and compares both CSV tables.
    import subprocess
    v='src/labels21.py'
    logs=subprocess.check_output([sys.executable,'-B',v,'--readonly'],cwd=A/'R21',env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    assert b'verified 7680 pairs' in logs
    audit=put('checks/train_old_verified.log',logs)
    d=npz('../R21/results/labels.npz')
    meta=read('../R21/checks/labels.json')
    origins=read('../R17/checks/labels.json')
    run=read('../R17/plans/run.json')
    assert run['spec']['inference']['router_sha256']==ROUTER17==digest('../R17/weights/router.pt')
    assert run['spec']['inference']['model_sha256']==WEIGHT
    assert run['spec']['inference']['noise_sha256']==NOISE
    assert run['signature']==canon(run['spec'])
    assert meta['status']==origins['status']=='PASS'
    for f,h in meta['files'].items():assert digest(A/'R21'/f)==h
    p=read('../R21/plans/protocol.json')['spec']['plans']
    assert p==read('../R21B/plans/protocol.json')['spec']['plans']
    assert p[0]==[list(range(3))+list(range(21,30)),list(range(30))]
    triples=[()]+list(itertools.combinations(range(1,7),3))
    ids=[]
    for idx,(s0,s1) in enumerate(p):
        u=set(triples[1+(idx-1)%20] if idx else ())
        a={2+x for x in u} if idx<=20 or idx>40 else set()
        skip={2+x for x in u} if 1<=idx<=40 else set()
        assert s0==sorted(set(p[0][0])|a) and s1==sorted(set(p[0][1])-skip)
        ids.append(pack(np.array([int(3+i in s0) for i in range(18)]+[int(3+i in s1) for i in range(6)])))
    assert len(set(ids))==61 and np.all((d['u']>=1)&(d['u']<=20))
    old_masks=np.asarray(ids,dtype=np.int64)[np.stack([0*d['u'],d['u'],20+d['u'],40+d['u']],axis=1)]
    terminals=np.stack([d['R_'+k] for k in ('A','B','F','S')],axis=1)
    tr=d['split']=='train'
    assert tr.sum()==5760 and len(set(d['root_key'][tr]))==1920
    assert set(d['root_key'][tr]).isdisjoint(d['root_key'][~tr])
    assert (np.ptp(terminals[tr],axis=1)>0).sum()==119
    tasks=np.array([10*SUITES.index(s)+i for s,i in zip(d['suite'],d['task'])])
    olddiff=design(old_masks[tr])[:,1:]-design(old_masks[tr])[:,:1]
    assert not olddiff[:,:,6:18].any()
    file_hash=save_npz('plans/demo_old_training.npz',masks=old_masks[tr],terminal=terminals[tr],
             root=d['root_key'][tr],task=tasks[tr],step=d['step'][tr],u=d['u'][tr],
             branch_key=d['branch_key'][tr],key_F=d['key_F'][tr],key_S=d['key_S'][tr])
    report=dict(status='PASS',R17=origins['signature'],R21=meta['signature'],R17_router=ROUTER17,
               train=meta['train'],dev=meta['dev'],verifier=digest(A/'R21'/v),verification=audit,
               old_matrix=file_hash,files=meta['files'],followup='P42',anchor_order=['A','B','F','S'],
               supervision='Three distinct full contrasts (B-A,F-A,S-A) per anchor. No old hidden state reused.',
               nonzero_columns=np.where((olddiff!=0).any((0,1)))[0].tolist(),
               contrast_rank=int(np.linalg.matrix_rank(olddiff.reshape(-1,30))))
    dump('checks/train_old.json',report)
    print('old PASS',report,flush=True)

if __name__=='__main__':
    {'plan':plan,'old':old}[sys.argv[1]]()
