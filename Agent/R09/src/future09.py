"""H8 paired observations. All writes are local, all input assets are immutable."""
from common import *
from data08 import Frames, probes
import csv, time, fcntl
import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d
from loopedwam.data.text import DEFAULT_PROMPT

CAM = ('observation.images.image','observation.images.wrist_image')
VERSION = 'r09-prepared-1frame-f32-pool4x4-delta8-v1'
cache_dir = OUT/'cache'
feature_path = cache_dir/'pooled.npy'
map_path = cache_dir/'mapping.npz'
cpu_report = C/'future_cpu.json'
audit_path = C/'alignment.json'
source_report = C/'future_sources.json'
def stamp():
    return {str(p): digest(p) for p in (ROOT/'loopskip/wam/observations.py',
        UP/'scripts/precompute_latents.py',UP/'scripts/prepare_data.py',
        UP/'src/loopedwam/data/latents.py',UP/'src/loopedwam/models/donors.py',
        UP/'src/loopedwam/models/wan_video_vae.py',OUT/'src/data08.py',OUT/'src/asset09.py',Path(__file__).resolve())}

def pts(path):
    """Packet PTS only: count each expected camera frame exactly once."""
    import av
    with av.open(str(path)) as reader:
        st=reader.streams.video[0]
        assert st.average_rate==20 and st.start_time==0
        t=np.array([p.pts for p in reader.demux(st) if p.pts is not None],dtype=np.int64)
        times=np.sort(t)*float(st.time_base)
        assert st.frames==len(times) and np.max(np.abs(times-np.arange(len(t))/20))<1.e-8, path
    return times

def audit_raw():
    import pyarrow.parquet as pq
    started=time.monotonic()
    ref=read(R08/'checks/inputs.json')
    prompts=read(DATA/'prompts.json')
    episodes=read(DATA/'episodes.json')
    a=dict(np.load(DATA/'windows.npz',allow_pickle=False))
    assert len(episodes)==1712 and len(prompts)==40 and len(a['actions'])==SIZE
    assert digest(DATA/'windows.npz')==ref['windows_sha256']
    assert digest(STATS)==OFFICIAL_STATS_SHA
    raw_hash={}
    media={}
    n_episodes=seen=0
    examples=[]
    peak_error=0.
    metadata={}
    for suite_no,suite in enumerate(SUITES):
        directory=RAW/f'{suite}_no_noops_lerobot'
        info=read(directory/'meta/info.json')
        assert info['codebase_version']=='v3.0' and info['fps']==20
        fields={k:info['features'][k]['names']['motors'] for k in ('action','observation.state')}
        assert fields==ref['fields']
        count,n=info['total_episodes'],info['total_frames']
        assert info['splits']=={'train':f'0:{count}'}
        metadata[suite]=dict(episodes=count,frames=n,splits=info['splits'],sha256=digest(directory/'meta/info.json'))
        tables=sorted((directory/'data').glob('*/*.parquet'))
        epmeta=sorted((directory/'meta/episodes').glob('*/*.parquet'))
        for p in tables+epmeta+[directory/'meta/info.json']:
            raw_hash[str(p)]=digest(p)
        table=pq.read_table(tables,use_threads=False)
        rows=sorted(pq.read_table(epmeta,use_threads=False).to_pylist(),key=lambda x:x['episode_index'])
        assert len(rows)==count and len(table)==n
        arr={k:table[k].to_numpy() for k in ['index','timestamp','task_index','frame_index','episode_index']}
        assert np.array_equal(arr['index'],np.arange(n))
        sl=slice(seen,seen+n)
        for key,name in [('actions','action'),('states','observation.state')]:
            z=np.stack(table[name].to_numpy()).astype(np.float32)
            assert np.isfinite(z).all() and np.array_equal(z,a[key][sl]),name
        assert np.array_equal(arr['timestamp'].astype(np.float32),a['timestamps'][sl])
        video_times={}
        cursor=0
        for eid,r in enumerate(rows):
            base=seen+cursor
            size=int(r['length'])
            episode=episodes[n_episodes]
            assert eid==r['episode_index']==episode['episode_index'] and episode['suite']==suite
            assert r['dataset_from_index']==cursor and r['dataset_to_index']==cursor+size
            assert size==a['episode_lengths'][n_episodes] and base==a['episode_starts'][n_episodes] and size>=9
            assert list(episode['videos'])==list(CAM)
            ts=a['timestamps'][base:base+size].astype(np.float64)
            local=slice(cursor,cursor+size)
            assert (arr['episode_index'][local]==eid).all()
            assert np.array_equal(arr['frame_index'][local],np.arange(size))
            assert np.max(np.abs(ts-np.arange(size)/20))<1e-5
            assert np.max(np.abs(ts[8:]-ts[:-8]-.4))<1e-5
            prompt_id=int(a['prompt_id'][base])
            assert len(r['tasks'])==1 and DEFAULT_PROMPT.format(task=r['tasks'][0])==prompts[prompt_id]
            assert np.all(a['prompt_id'][base:base+size]==prompt_id)
            assert 10*suite_no<=prompt_id<10*(suite_no+1) and np.all(arr['task_index'][local]==prompt_id%10)
            camera_stamps={}
            for cam in CAM:
                sub='videos/'+cam+'/'
                path=directory/info['video_path'].format(video_key=cam,chunk_index=r[sub+'chunk_index'],file_index=r[sub+'file_index'])
                x=episode['videos'][cam]
                assert ROOT/x['path']==path and x['from_timestamp']==r[sub+'from_timestamp']
                if path not in video_times:
                    vt=pts(path)
                    video_times[path]=vt
                    media[str(path)]=dict(frames=len(vt),sha256=digest(path),consumed=0)
                start=int(round(x['from_timestamp']*20))
                assert start==media[str(path)]['consumed'] and abs(r[sub+'to_timestamp']-(start+size)/20)<1e-5
                timeline=video_times[path][start:start+size]
                assert len(timeline)==size
                err=float(np.max(np.abs(timeline-(ts+x['from_timestamp']))))
                assert err<1e-5,(path,eid,err)
                peak_error=max(peak_error,err)
                media[str(path)]['consumed']+=size
                camera_stamps[cam]=(str(path),start,timeline)
            if eid in (0,len(rows)//2,len(rows)-1):
                for j in (0,(size-9)//2,size-9,size-8,size-1):
                    indices=list(range(j,min(j+8,size)))
                    examples.append(dict(suite=suite,episode_index=eid,global_episode=n_episodes,
                        length=size,global_window=base+j,frame_index=j,timestamp=float(ts[j]),
                        action_frames=indices,action_times=ts[indices].tolist(),
                        target_frame=j+8 if j+8<size else None,aux_valid=j+8<size,
                        target_timestamp=float(ts[j+8]) if j+8<size else None,
                        video={key:dict(path=v[0],current_index=v[1]+j,current_pts=float(v[2][j]),
                            future_index=v[1]+j+8 if j+8<size else None,
                            future_pts=float(v[2][j+8]) if j+8<size else None) for key,v in camera_stamps.items()}))
            n_episodes+=1
            cursor+=size
        assert cursor==n
        seen+=n
        print(suite, 'episodes',count,'frames',n,'dual camera max deviation',peak_error,flush=True)
    assert n_episodes==1712 and seen==SIZE
    assert sum(v['frames'] for v in media.values())==2*SIZE and all(v['frames']==v['consumed'] for v in media.values())
    assert set(np.unique(a['actions'][:,6]))=={0.,1.} and (np.abs(a['actions'][:,:6])<=1.).all()
    inp=dict(meta=metadata,fields=fields,size=SIZE,episodes=n_episodes,tasks=len(prompts),windows_sha256=digest(DATA/'windows.npz'),action_grip=[0,1])
    assert inp==ref
    save(C/'inputs.json',inp)
    save(audit_path,dict(status='PASS',actions='t..t+7',target='t+8',resampled=False,fps=20,max_abs_pts_error_s=peak_error,
        raw_sha256=raw_hash,videos=media,examples=examples,seconds=time.monotonic()-started))

def check_windows(ds):
    all_ends=torch.unique_consecutive(ds.ends)
    counts=[]
    assert len(all_ends)==1712
    for length in range(1,10):
        batch=ds[0,(all_ends-length).tolist()]
        assert (batch['pad']==(torch.arange(8)>=length)).all()
        assert batch['action'].shape==batch['noise'].shape==(1712,8,7)
        raw=ds.a.backward(batch['action'])
        it=min(8,length)
        idx=all_ends[:,None]-length+torch.arange(it)
        assert torch.allclose(raw[:,:it],ds.actions[idx],atol=1e-6)
        if length<8:
            assert raw[:,length:,:6].abs().max()<1e-6
            assert (raw[:,length:,6]==raw[:,length-1:length,6]).all()
        counts.append(len(all_ends))
    win=dict(status='PASS',tail_tests=counts[:8],indices=probes(ds),padded_windows=int(7*len(all_ends)))
    assert win==read(R08/'checks/windows.json')
    save(C/'windows.json',win)

def build_map(ds):
    a=dict(np.load(DATA/'windows.npz',allow_pickle=False))
    n=a['episode_lengths']
    starts=a['episode_starts']
    assert np.array_equal(starts,np.cumsum(np.r_[0,n[:-1]]))
    ep=np.repeat(np.arange(len(n)),n)
    t=np.arange(SIZE)
    frame=t-starts[ep]
    left=n[ep]-frame
    valid=left>=9
    target=np.where(valid,t+8,-1)
    assert np.array_equal(left,ds.ends.numpy()-t)
    assert np.all(ep[t[valid]]==ep[target[valid]])
    assert np.all(frame[target[valid]]==frame[t[valid]]+8)
    assert np.all(target[starts+n-9]==starts+n-1)
    assert np.all(target[(starts+n)[:,None]-np.arange(1,9)]==-1)
    assert np.all((target[t]<0)==(left<=8))
    assert valid.sum()==264017
    labels=ds.labels.numpy()
    episodes=read(DATA/'episodes.json')
    eids=np.array([x['episode_index'] for x in episodes])
    assert all(SUITES[labels[start]//10]==episodes[d]['suite'] for d,start in enumerate(starts))
    # The LeRobot episode/task order generally differs from LIBERO's benchmark order.
    official_file=C/'eval_tasks.json'
    if not official_file.exists():
        import subprocess
        subprocess.run([os.environ['EASY'],'-c',
            "from task_inputs09 import *; save(OUT/'checks/eval_tasks.json',task_inputs())"],check=True)
    bench=read(official_file)
    assert bench['status']=='PASS'
    by_prompt={t['prompt_id']:t for t in bench['tasks']}
    assert sorted(by_prompt)==list(range(40))
    rows=[]
    for prompt,name in enumerate(read(DATA/'prompts.json')):
        select=labels==prompt
        task=by_prompt[prompt]
        assert task['suite']==SUITES[prompt//10] and name==DEFAULT_PROMPT.format(task=task['language'])
        rows.append(dict(suite=SUITES[prompt//10],task_id=task['task'],lerobot_task_index=prompt%10,prompt_id=prompt,task=name,
            episodes=int((labels[starts]==prompt).sum()),total=int(select.sum()),valid=int((select&valid).sum()),
            missing_t8_no_padding=int((select&(left==8)).sum()),action_padding=int((select&(left<8)).sum())))
        r=rows[-1]
        assert r['valid']+r['missing_t8_no_padding']+r['action_padding']==r['total']
        assert r['episodes']==r['missing_t8_no_padding'] and r['action_padding']==7*r['episodes']
    rows.sort(key=lambda r:(SUITES.index(r['suite']),r['task_id']))
    assert [r['task_id'] for r in rows]==list(range(10))*4
    fn=C/'future_by_task.csv' 
    tmp=fn.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(fn)
    return dict(target=target.astype(np.int32),global_episode=ep.astype(np.int32),
        episode_index=eids[ep].astype(np.int32),frame=frame.astype(np.int32),
        suite=(labels//10).astype(np.int8),prompt_id=labels.astype(np.int8)),rows

def pool(x):
    assert x.shape[1:]==(16,1,28,56) and x.dtype==torch.float32
    return torch.stack([adaptive_avg_pool2d(half,(4,4)) for half in x.squeeze(2).chunk(2,dim=-1)],dim=1)

def commit(tmp,path):
    with tmp.open('rb') as f: os.fsync(f.fileno())
    if path.exists() and digest(path)!=digest(tmp):
        path.rename(path.with_suffix(f'.old.{time.time_ns()}'))
    tmp.replace(path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def pooled(ds):
    started=time.monotonic()
    tmp=feature_path.with_suffix(f'.{os.getpid()}.tmp')
    buf=np.lib.format.open_memmap(tmp,mode='w+',shape=(SIZE,2,16,4,4),dtype=np.float32)
    for j in range(0,SIZE,512):
        ids=np.arange(j,min(j+512,SIZE))
        z=pool(ds.cache.read(ids))
        assert torch.isfinite(z).all(),j
        buf[ids]=z.numpy()
        if not j%32768: print('Pooled',j,'/',SIZE,'seconds',time.monotonic()-started,flush=True)
    buf.flush()
    del buf
    commit(tmp,feature_path)
    return time.monotonic()-started

def check_pool(ds,z):
    ids=np.random.default_rng(42).choice(SIZE,128,replace=False)
    raw=ds.cache.read(ids)
    shaped=raw.squeeze(2).reshape(len(ids),16,4,7,2,4,7)
    compare=shaped.mean((3,6)).permute(0,3,1,2,4)
    assert torch.equal(z[ids],pool(raw))
    torch.testing.assert_close(z[ids],compare,rtol=3e-6,atol=1e-6)
    return dict(windows=ids.tolist(),bit_exact=True,max_diff_independent_mean=float((compare-z[ids]).abs().max()))

def statistics(z,m):
    paired=torch.from_numpy(np.flatnonzero(m['target']>=0))
    sums=torch.zeros(16,dtype=torch.float32)
    for ids in paired.split(1024):
        delta=z[ids+8]-z[ids]
        sums+=delta.square().sum(dim=(0,1,3,4),dtype=torch.float32)
    scale=(sums/(len(paired)*2*4*4)).sqrt().clamp_min(1e-4)
    assert scale.dtype==torch.float32 and torch.isfinite(scale).all() and (scale>=1e-4).all()
    return scale

def save_mapping(m,scale):
    tmp=map_path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**m,scale=scale.numpy())
    with np.load(tmp,allow_pickle=False) as file:
        for k,v in m.items(): assert np.array_equal(file[k],v)
        assert np.array_equal(file['scale'],scale.numpy())
    commit(tmp,map_path)

class Future:
    """Map canonical R08 indices or -1 to (FP32 change, bool supervision mask)."""
    def __init__(self,ds,*,initial=None):
        spec=initial if initial is not None else read(cpu_report)
        assert spec['status']=='PASS' and spec['version']==VERSION
        assert spec['signature']==canonical(spec['signed'])
        assert spec['signed']['stats']==OFFICIAL_STATS_SHA
        assert spec['signed']['code']==stamp()
        for p in (feature_path,map_path):
            assert spec['signed']['output'][p.name]==digest(p), f'cache damage: rerun prepare to repair {p}'
        self.signature=spec['signature']
        self.z=torch.from_numpy(np.load(feature_path,mmap_mode='c',allow_pickle=False))
        assert self.z.dtype==torch.float32 and self.z.shape==(SIZE,2,16,4,4)
        mapping=dict(np.load(map_path,allow_pickle=False))
        self.target=torch.from_numpy(mapping['target']).long()
        self.scale=torch.from_numpy(mapping['scale'])
        assert self.scale.tolist()==spec['scale'] and self.scale.shape==(16,)
        assert self.scale.dtype==torch.float32 and self.scale.min()>=1e-4 and torch.isfinite(self.scale).all()
        expected=torch.arange(SIZE)+8
        assert torch.equal(self.target,expected.masked_fill(expected>=ds.ends,-1))
        assert (ds.labels.numpy()==mapping['prompt_id']).all()
        assert self.target.ge(0).sum().item()==spec['valid']

    def __getstate__(self):
        return {k:v for k,v in self.__dict__.items() if k!='z'}

    def __setstate__(self,state):
        self.__dict__.update(state)
        self.z=torch.from_numpy(np.load(feature_path,mmap_mode='c',allow_pickle=False))

    def targets(self,indices):
        ids=torch.as_tensor(indices,dtype=torch.long,device='cpu')
        assert ids.ndim==1 and ((ids>=-1)&(ids<SIZE)).all()
        dest=self.target[ids.clamp_min(0)]
        valid=(ids>=0)&(dest>=0)
        y=torch.zeros(len(ids),2,16,4,4,dtype=torch.float32,device='cpu')
        if valid.any():
            y[valid]=(self.z[dest[valid]]-self.z[ids[valid]])/self.scale[None,None,:,None,None]
        assert torch.isfinite(y).all()
        return y.detach(),valid

def check_boundaries(ds,f):
    ends=torch.unique_consecutive(ds.ends)
    for k in range(1,10):
        ids=ends-k
        y,v=f.targets(ids)
        if k==9:
            assert v.all()
            ref=(f.z[ends-1]-f.z[ids])/f.scale[None,None,:,None,None]
            assert torch.equal(ref,y)
        else:
            assert not v.any() and not y.count_nonzero()
    assert not f.targets(ends[:-1]-8)[1].any()
    for ids in [[],[-1]*16]:
        y,v=f.targets(ids)
        assert not v.any() and not y.count_nonzero() and len(v)==len(ids)
    batch=ds[0,[-1]*16]
    assert not batch['valid'].any()
    seq=[-1,0,int(ends[0]-9),int(ends[0]-8),int(ends[0]-1),int(ends[0]),SIZE-1,-1]
    assert f.targets(seq)[1].tolist()==[False,True,True,False,False,True,False,False]
    ids=read(C/'windows.json')['indices']
    return dict(episodes=len(ends),last_eight_invalid=8*len(ends),last_nine_first_valid=len(ends),
        cross_episode_rejected=len(ends)-1,empty_rank=True,all_placeholder=True,
        mixed_ids=seq,mixed_valid=f.targets(seq)[1].tolist(),probe80_valid=int(f.targets(ids)[1].sum()))

def select_reencode():
    a=dict(np.load(DATA/'windows.npz',allow_pickle=False))
    rng=np.random.default_rng(42)
    out=[]
    for j,suite in enumerate(SUITES):
        eps=np.flatnonzero((a['prompt_id'][a['episode_starts']]//10)==j)
        d=int(rng.choice(eps))
        offset=int(rng.integers(int(a['episode_lengths'][d])//16))*16
        lo=int(a['episode_starts'][d])+offset
        out.append(dict(suite=suite,global_episode=d,offset=offset,ids=list(range(lo,lo+16))))
    return out

def prepare():
    torch.set_num_threads(2)
    started=time.monotonic()
    from asset09 import scan
    prior=read(cpu_report) if cpu_report.exists() else {}
    if not source_report.exists():
        scan()
    refs=read(source_report)
    assert refs['status']=='PASS' and refs['r08_reference']==digest(R08/'checks/cache_hashes.json')
    requested=read(R08/'checks/cache_hashes.json')
    expected={str(Path(p).resolve()):h for p,h in requested.items()}
    expected[str(STATS.resolve())]=OFFICIAL_STATS_SHA
    assert expected==refs['sha256']
    for p,h in expected.items():
        assert digest(p)==h, f'R08 source failed validation: {p}'
    print('Immutable source checks passed',flush=True)
    audit_raw()
    ds=Frames()
    check_windows(ds)
    m,rows=build_map(ds)
    first=C/'pool_first_pass.json'
    if not feature_path.is_file() or not first.exists() or read(first)['sha256']!=digest(feature_path):
        sec=pooled(ds)
        save(first,dict(seconds=sec,sha256=digest(feature_path)))
    z=torch.from_numpy(np.load(feature_path,mmap_mode='c',allow_pickle=False))
    assert tuple(z.shape)==(SIZE,2,16,4,4) and z.dtype==torch.float32
    precision=check_pool(ds,z)
    scale=statistics(z,m)
    if not map_path.exists() or prior.get('signed',{}).get('output',{}).get(map_path.name)!=digest(map_path):
        save_mapping(m,scale)
    out_hash={p.name:digest(p) for p in (map_path,feature_path)}
    alignment=read(audit_path)
    signed=dict(version=VERSION,output=out_hash,stats=OFFICIAL_STATS_SHA,source=refs['sha256'],
        raw_sha256=alignment['raw_sha256'],videos=alignment['videos'],code=stamp(),
        per_task_sha256=digest(C/'future_by_task.csv'),inputs=read(C/'inputs.json'),windows=read(C/'windows.json'))
    record=dict(status='PASS',version=VERSION,signed=signed,signature=canonical(signed),
        channels=16,shape=list(z.shape),stored='float32',source='BF16 bits, per-frame causal VAE',
        index='R08 global window index; mapping.target=-1 when invalid',suites=list(SUITES),scale=scale.tolist(),
        scale_dtype='float32',rms_axes=['anchors','views','row','column'],rms_floor=1e-4,
        n=SIZE,valid=int((m['target']>=0).sum()),action_padding=11984,missing_t8_no_padding=1712,
        ddp_placeholders=47,augmentation=False,bytes=sum(p.stat().st_size for p in (map_path,feature_path)),
        pool_seconds=read(first)['seconds'],source_verification_seconds=refs['seconds'],
        alignment_seconds=alignment['seconds'],random_precision=precision,reencode_plan=select_reencode(),
        environment=dict(torch=str(torch.__version__),numpy=np.__version__,python=sys.version))
    fut=Future(ds,initial=record)
    record['tests']=check_boundaries(ds,fut)
    record['prepare_seconds']=time.monotonic()-started
    if prior and prior.get('signature')==record['signature']:
        assert prior['tests']==record['tests'] and prior['status']=='PASS'
    else:
        if prior: save(C/f'future_cpu_{time.time_ns()}.json',prior)
        save(cpu_report,record)
    print('CPU G0 PASS',record['signature'],record['tests'],flush=True)

def raw_for_reencode(plan):
    from torchvision.transforms.functional import resize
    sys.path.insert(0,str(UP/'scripts'))
    from precompute_latents import decode_at
    a=dict(np.load(DATA/'windows.npz',allow_pickle=False))
    ep=read(DATA/'episodes.json')[plan['global_episode']]
    assert ep['suite']==plan['suite']
    assert plan['ids'][0]==a['episode_starts'][plan['global_episode']]+plan['offset']
    assert plan['offset']+16<=a['episode_lengths'][plan['global_episode']]
    views=[]
    for key in CAM:
        camera=ep['videos'][key]
        times=[camera['from_timestamp']+float(t) for t in a['timestamps'][plan['ids']]]
        decoded=decode_at(ROOT/camera['path'],times)
        views.append(torch.stack([resize(x,[224,224],antialias=True) for x in decoded]))
    rgb=torch.cat(views,-1)
    assert rgb.shape==(16,3,224,448) and rgb.min()>=-1e-6 and rgb.max()<=1+1e-6
    return rgb

@torch.inference_mode()
def reencode():
    from devices import require,MAP
    from loopedwam.models.donors import load_wan21_vae
    assert ',' not in os.environ['CUDA_VISIBLE_DEVICES']
    i=next(i for i,u in MAP.items() if u['visible']==os.environ['CUDA_VISIBLE_DEVICES'])
    require(i)
    started=time.monotonic()
    cpu=read(cpu_report)
    ds=Frames()
    f=Future(ds)
    assert cpu['signed']['source'][str(VAE.resolve())]==digest(VAE)
    vae=load_wan21_vae(VAE,device='cuda:0',dtype=torch.bfloat16)
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())
    assert cpu['reencode_plan']==select_reencode()
    results=[]
    decoded=C/'future_cpu_decodes.json'
    baseline=read(decoded)['plan'] if decoded.is_file() else None
    for p in cpu['reencode_plan']:
        rgb=raw_for_reencode(p)
        obs=rgb.cuda()[:,None]
        video=(obs*2-1).permute(0,2,1,3,4).contiguous().bfloat16()
        def encode():
            out=vae.model.encode(video,vae.scale).float()
            vae.model.clear_cache()
            return out.cpu()
        x=encode()
        repeat=encode()
        ref=ds.cache.read(p['ids'])
        assert x.shape==ref.shape==(16,16,1,28,56)
        signed=hashlib.sha256(x.numpy().tobytes()).hexdigest()
        r=dict(**p,image_sha256=hashlib.sha256(rgb.numpy().tobytes()).hexdigest(),
            latent_fp32_sha256=signed,repeat_exact=torch.equal(x,repeat),
            latent_exact=torch.equal(x,ref),max_abs_error=float((x-ref).abs().max()),
            pooled_exact=torch.equal(pool(x),f.z[p['ids']]))
        if baseline is not None:
            assert baseline[len(results)]['image_sha256']==r['image_sha256']
        results.append(r)
        if not (r['repeat_exact'] and r['latent_exact'] and r['pooled_exact']):
            save(C/f'reencode_failure_{time.time_ns()}.json',dict(status='FAIL',results=results,signature=f.signature))
            raise RuntimeError(f'Native VAE mismatch: {r}')
    save(C/'future_reencode.json',dict(status='PASS',signature=f.signature,device=MAP[i],reencoded=64,
        results=results,elapsed=time.monotonic()-started,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print('Native B16 single-frame re-encoding PASS',f.signature)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('prepare','reencode')
    with (OUT/'runtime/future.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if sys.argv[1]=='prepare': prepare()
        else: reencode()
