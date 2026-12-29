"""R20 GR1 demonstration index. Build once with `python src/demo.py freeze`.

No simulator files are accessed here. The raw action at index t is paired with
the frame at t; only the 12 unpadded command targets are returned to labelling.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import hashlib, json, os, runpy, tempfile, sys
import numpy as np

if not __debug__:
    raise RuntimeError('R20 requires Python assertions')
R=Path(__file__).resolve().parents[1]
DATA=R.parent/'R13B/robocasa_gr1'
OFF=R.parents[1]/'third_git/LoopedWAM'
E=R.parent/'R13A/weights/robocasa_gr1/LoopedWAM-E'
P=R/'plans'
META=P/'demo.json'
PLAN=P/'demo.jsonl'
SPLIT=P/'demo_split.jsonl'
R15=R.parent/'R15/src/labels_index.py'
reader=runpy.run_path(str(DATA/'src/domain_data.py'))
labels=runpy.run_path(str(R15))
rev=reader['REV']
tasks=reader['OFFICIAL']['GR1_TASKS']
groups=reader['OFFICIAL']['GR1_GROUPS']
template="A video recorded from a robot's point of view executing the following instruction: {task}"
sha=labels['sha']
digest=labels['digest']
counts={'train':1275,'dev':140}
WIDTH={'train':5,'dev':21}
FRAME_BYTES=256*256*3
def js(x):
    return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def data(path):
    return json.loads(path.read_bytes())
def seal(path,content):
    path=path.resolve()
    assert path.is_relative_to(R)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        if path.read_bytes()!=content:
            raise ValueError(f'{path} immutable signature mismatch')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(content); tmp.flush(); os.fsync(tmp.fileno())
    try:
        try: os.link(tmp.name,path)
        except FileExistsError:
            if path.read_bytes()!=content: raise ValueError(f'conflicting commit {path}')
        fd=os.open(path.parent,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally: Path(tmp.name).unlink(missing_ok=True)
@lru_cache(1)
def dataset():
    ds=reader['Dataset']()
    assert ds.revision==rev and len(ds.lengths)==24000 and int(ds.offsets[-1])==6020058
    assert len(ds.prompts)==186 and len(tasks)==24 and len(set(tasks))==24
    assert reader['SELECT']==[*range(7),*range(22,29),*range(7,13),*range(29,35),*range(41,44)]
    assert all(ds.strata[e]==tasks[e//1000]+'|tabletop' for e in range(24000))
    assert all(p.startswith(template.format(task='unlocked_waist:')) for p in ds.prompts)
    return ds
@lru_cache(1)
def vectors():
    v=np.load(reader['VECTORS'],mmap_mode='r',allow_pickle=False)
    assert v.shape==(6020058,2,29) and v.dtype==np.float32
    return v
def inputs():
    g0=data(DATA/'checks/g0_data.json')
    assert g0['passed'] and g0['revision']==rev and len(g0['extrema_f32'])==4
    assert all(x['equal'] for x in g0['extrema_f32'].values())
    files={DATA/'plans/index.json':g0['index_sha256'],DATA/'plans/episode_text.json':'b01d98387a02b86cd50f60cd193fde3e1c613e64b4209e3f005a6b0a6a25af32',
           reader['VECTORS']:g0['state_action_vectors_sha256'],DATA/'src/domain_data.py':g0['dataset_sha256'],
           E/'dataset_stats.json':g0['stats_sha256'],DATA/'run/alignment.jsonl':g0['journal_sha256'],
           DATA/'cache'/rev/'manifest.json':g0['verified']['manifest_sha256']}
    for p,h in files.items(): labels['check'](p,h)
    assert g0['stats_sha256']=='4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
    assert g0['index_sha256']=='03ada1638fcea9865393e5590a91a67795ce290abac6f90f8c356a19cc04db13'
    files[R15]=digest(R15)
    files[OFF/'src/loopedwam/data/robocasa_gr1.py']=digest(OFF/'src/loopedwam/data/robocasa_gr1.py')
    return {str(p):h for p,h in files.items()}

def build(ds):
    journal={x['episode']:x for x in map(json.loads,(DATA/'run/alignment.jsonl').read_bytes().splitlines())}
    assert len(journal)==len(set(x['sha'] for x in journal.values()))==24000
    sets={'train':[],'dev':[]}
    splits=[]
    summary=[]
    for task,name in enumerate(tasks):
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([42,task])))
        shuffled=rng.permutation(1000)+1000*task
        for split,eps in [('train',shuffled[:900]),('dev',shuffled[900:])]:
            folds={int(e):i%3 if split=='train' else -1 for i,e in enumerate(eps)}
            for e in map(int,eps):
                assert journal[e]['revision']==rev and journal[e]['length']==ds.lengths[e]
                splits.append(dict(task=task,episode=e,split=split,fold=folds[e],length=int(ds.lengths[e]),trajectory_sha256=journal[e]['sha']))
            n=ds.lengths[eps]//12
            assert np.min(n)>=1
            first=rng.integers(0,n)
            take=min(counts[split],int(n.sum()))
            assert take>=len(eps)
            choices=list(zip(eps,first))
            # Uniform over remaining eligible stride-12 windows, not over episodes.
            rem=np.cumsum(n-1)
            ranks=rng.choice(int(rem[-1]),size=take-len(eps),replace=False)
            ids=np.searchsorted(rem,ranks,side='right')
            slots=ranks-(rem-(n-1))[ids]
            slots+=slots>=first[ids]
            choices.extend(zip(eps[ids],slots))
            assert len(set(choices))==take
            for ep,slot in choices:
                e,t=int(ep),12*int(slot)
                key=sha(js([rev,name,e%1000,t]))
                paths=labels['sample'](key.encode('ascii')) if split=='train' else list(range(21))
                assert paths[:2]==[0,1] and len(paths)==len(set(paths))==WIDTH[split]
                assert 0<=t and t+12<=ds.lengths[e]
                sets[split].append(dict(task=task,episode=e,split=split,fold=folds[e],t=t,prompt_id=int(ds.text[e,0]),
                                        key_sha256=key,paths=paths))
            summary.append(dict(task=task,name=name,split=split,episodes=len(eps),eligible=int(n.sum()),windows=take,
                                selected_episodes=len(set(e for e,s in choices)),fold_counts=dict(Counter(folds[e] for e,s in choices))))
    result=sets['train']+sets['dev']
    for i,row in enumerate(result): row['id']=i
    assert len(set(x['key_sha256'] for x in result))==len(result)
    assert set(x['episode'] for x in sets['train']).isdisjoint(x['episode'] for x in sets['dev'])
    return splits,result,summary

def freeze():
    checks=inputs()
    ds=dataset()
    splits,windows,summary=build(ds)
    raw=b''.join(map(js,windows))
    splitraw=b''.join(map(js,splits))
    summary_totals={s:sum(x['windows'] for x in summary if x['split']==s) for s in counts}
    assert summary_totals=={'train':30600,'dev':3360}
    info=dict(schema='R20-gr1-v1',revision=rev,seed=42,train_per_task=1275,dev_per_task=140,episodes=24000,
              folds='shuffled_train_ordinal % 3',demo_episodes={'train':21600,'dev':2400},
              sampling='PCG64(SeedSequence([42, task])); permutation first 900 train, last 100 dev; uniform stride-12 slot per episode, then uniform without replacement from all remaining slots',
              candidates='R15 labels_index.sample(key_sha256 ASCII); P42=0, 123=1, then 3 of 19; dev all 21',
              tasks=list(tasks),groups=groups,select=reader['SELECT'],inputs=checks,paths=labels['PATHS'],plan_sha256=sha(raw),split_sha256=sha(splitraw),
              frames=6020058,eligible=sum(x['eligible'] for x in summary),windows=summary_totals,
              evaluations={s:WIDTH[s]*n for s,n in summary_totals.items()},by_task=summary,horizon=32,prefix=12,stride=12,
              model_sha256='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932')
    seal(SPLIT,splitraw);seal(PLAN,raw);seal(META,js(info))
    print('FROZEN',summary_totals,info['evaluations'],info['plan_sha256'],digest(META),flush=True)
    assert rows()==windows

@lru_cache(1)
def _rows():
    info=data(META)
    assert info['revision']==rev and info['schema']=='R20-gr1-v1'
    assert info['paths']==[list(u) for u in labels['PATHS']]
    raw=PLAN.read_bytes()
    assert sha(raw)==info['plan_sha256'] and digest(SPLIT)==info['split_sha256']
    result=list(map(json.loads,raw.splitlines()))
    assert len(result)==33960 and all(row['id']==i for i,row in enumerate(result))
    return result

def rows(split=None):
    if split is None: return list(_rows())
    if split not in counts: raise ValueError(split)
    return [r for r in _rows() if r['split']==split]

@lru_cache(1)
def cache():
    return R/'tmp'/('demo_rgb_'+data(META)['plan_sha256'])
def rgbfile(row):
    return cache()/f"{row['task']:02d}"/f"{row['episode']:05d}_{row['t']:03d}.rgb"
def read(row):
    if isinstance(row,(int,np.integer)): row=_rows()[row]
    ds=dataset()
    e,t=row['episode'],row['t']
    mid=int(ds.text[e,0])
    assert e//1000==row['task'] and mid==row['prompt_id'] and t%12==0 and 0<=t<=ds.lengths[e]-12
    pos=ds.offsets[e]+t
    values=vectors()[pos:pos+12]
    prompt=ds.prompts[mid]
    text=prompt.removeprefix(template.format(task=''))
    assert template.format(task=text)==prompt
    path=rgbfile(row)
    if path.is_file():
        packed=path.read_bytes()
        assert len(packed)==FRAME_BYTES+32 and hashlib.sha256(packed[:-32]).digest()==packed[-32:]
        image=np.frombuffer(packed,dtype=np.uint8,count=FRAME_BYTES).reshape(256,256,3).copy()
    else:
        image=reader['rgb_at'](ds.paths(e)[1],[t])[t]
    return dict(image=image,state=values[0,0].copy(),action=values[:,1].copy(),prompt=prompt,text=text,prompt_id=mid)

def obs(row):
    x=read(row)
    o={'video.ego_view':x['image'][None],'annotation.human.coarse_action':x['text']}
    start=0
    for group,size in groups:
        o['state.'+group]=x['state'][None,start:start+size]
        start+=size
    return o,x['text']

if __name__=='__main__':
    if sys.argv[1:]==['freeze']: freeze()
    elif sys.argv[1:]==['verify']:
        checks=inputs()
        assert checks==data(META)['inputs']
        splits,windows,_=build(dataset())
        assert rows()==windows and SPLIT.read_bytes()==b''.join(map(js,splits))
        print('PASS',digest(META),len(windows))
    else: raise SystemExit('python src/demo.py freeze|verify')
