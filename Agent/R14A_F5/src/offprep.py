"""Commit window selection and optional controls before looking at any loss."""
from offbase import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
def controls():
    # Deterministic augmenting-path match, both partitions in lexicographic order.
    def match(k):
        left={}
        def aug(u,seen):
            for v in MASKS:
                if v not in seen and len(set(v)&set(u))==k:
                    seen.add(v)
                    if v not in left or aug(left[v],seen):
                        left[v]=u;return True
            return False
        for u in MASKS:assert aug(u,set())
        assert sorted(left.values())==sorted(left)==MASKS
        return sorted(f'O30_{u}_{v}' for v,u in left.items())
    extra=[f'O30_{"".join(u)}_{comp(u)}' for k in (1,2,4,5) for u in itertools.combinations(J,k)]
    return {'overlap1':match(1),'overlap2':match(2),'unequal':extra}
def prepare():
    assert digest(PLAN/'index.json')==IDX and digest(IMGS/'ready.json')==VIEW
    info=read(PLAN/'index.json')
    for name,h in info['files'].items():assert digest(BASE/name)==h
    for name,h in info['source'].items():assert digest(RAW/name)==h
    episodes=pq.read_table(PLAN/'episodes.parquet').to_pylist()
    windows=pq.read_table(PLAN/'windows.parquet').to_pylist()
    train=set(read(PLAN/'split.json')['train'])
    tasks=defaultdict(list)
    byep=defaultdict(list)
    for e in episodes:
        if e['episode_key'] in train:
            assert e['split']=='train'
            if e['complete']>=3:tasks[e['suite'],e['task_id']].append(e['episode_key'])
    assert len(tasks)==40
    for w in windows:
        if w['episode_key'] in train:
            assert w['split']=='train' and w['valid']==8 and w['t']%8==0
            assert sig(json.loads(w['window_key']))==w['key_sha256']
            byep[w['episode_key']].append(w)
    parts=[]
    for suite in SUITES:
        for task in range(10):
            keys=sorted(tasks[suite,task],key=lambda k:(sha(k.encode()),k))
            assert len(keys)>=8
            for i,k in enumerate(keys[:8]):
                ws=sorted(byep[k],key=lambda w:w['t'])
                for band in range(3):
                    options=ws[band*len(ws)//3:(band+1)*len(ws)//3]
                    w=min(options,key=lambda w:(w['key_sha256'],w['window_key']))
                    parts.append(dict(**w,subset='cal' if i<4 else 'hold',rank=i,band=band,trajectory_order=sha(k.encode())))
    # Vary suite within a fixed B4 batch. Never mix subsets.
    parts.sort(key=lambda w:(w['subset'],w['task_id'],w['rank'],w['band'],SUITES.index(w['suite'])))
    assert len(parts)==len(set(w['key_sha256'] for w in parts))==960
    for j,w in enumerate(parts):w.update(batch14=j//4,slot14=j%4)
    protocol=dict(version='R14A-F5-offline-1',f5=F5SHA,stats=info['stats_sha256'],source_index=IDX,source_images=VIEW,
       sampling='R12A train complete stride-8 windows. SHA256(canonical UTF8 JSON key) ascending for trajectory and within band. For m complete windows band i covers [floor(i*m/3),floor((i+1)*m/3)). Require m>=3. First four trajectories calibration, next four holdout.',
       selection='For each N and family separately, minimize FP64 MSE against F36 or F150 in native normalized units on dimensions 0:6 and all eight steps. Equal weights within trajectory, task, then between tasks on calibration. Break exact ties by lexical U. No closed-loop or holdout input.',
       noise='CPU FP32 randn(1,8,7), reset 42 and repeat at B4',features='V4 mean, (V4-V3) mean, valid text mean, normalized 8-vector',
       N2=routes(2),N5=routes(5),optional=controls(),windows=parts)
    h=seal('plans/offline.json',protocol)
    event('selection_sealed',sha256=h)
    print('Locked train selection',h,flush=True)
    def check_view(item):
        ident,h=item
        assert digest(IMGS/f'{ident}.json')==h
        v=read(IMGS/f'{ident}.json')
        assert Path(v['path']).is_relative_to(RAW)
        assert digest(v['path'])==v['source_sha256']
        assert digest(IMGS/f'{ident}.f32')==v['sha256']
        return ident
    with ThreadPoolExecutor(3) as pool:
        for name in pool.map(check_view,read(IMGS/'ready.json').items()):print('Image input verified',name)
    import torch
    from loopedwam.data.text import read_text
    texts=read(PLAN/'text.json')
    gt=arrays(PLAN/'ground_truth.npz');obs=arrays(PLAN/'observation.npz')
    z=torch.randn((1,8,7),dtype=torch.float32,generator=torch.Generator(device='cpu').manual_seed(42)).numpy()
    zsha=sha(z.tobytes())
    ctx={}
    for name,record in texts.items():
        assert digest(record['path'])==record['sha256']
        x,mask=read_text(Path(record['path']))
        ctx[int(name)]=x.float().numpy().tobytes()+mask.numpy().tobytes()
    inputs=[]
    for j in range(240):
        batch=parts[4*j:4*j+4];idx=[w['row'] for w in batch]
        keys=np.array([w['key_sha256'] for w in batch],dtype='S64')
        assert np.array_equal(keys,gt['key'][idx]) and np.array_equal(keys,obs['key'][idx])
        image=np.empty((4,3,224,448),np.float32)
        for slot,w in enumerate(batch):
            for v in range(2):
                f=IMGS/(w[f'video{v}']+'.f32')
                image[slot,:,:,224*v:224*(v+1)]=np.memmap(f,dtype='<f4',mode='r',shape=(3,224,224),offset=w[f'view_row{v}']*3*224*224*4)
            assert obs['prompt'][w['row']]==w['prompt_id']
        hashes=[sha(x.tobytes()+s.tobytes()+ctx[p]+z.tobytes()) for x,s,p in zip(image,obs['state'][idx],obs['prompt'][idx])]
        path=f'cache/off/{j:03d}.npz'
        digest14=pack(path,key=keys,image=image,state=obs['state'][idx],prompt=obs['prompt'][idx],gt=gt['u'][idx],
                      gt_raw=gt['physical'][idx],gt_cmd=gt['cmd'][idx],input_sha256=hashes)
        inputs.append(dict(batch=j,subset=batch[0]['subset'],sha256=digest14,inputs=hashes))
    final=seal('plans/offinputs.json',dict(selection=h,noise=zsha,batches=inputs))
    print('Inputs sealed',final);event('inputs_sealed',sha256=final)
if __name__=='__main__':
    with mutex('cache/offprep.lock'):prepare()
