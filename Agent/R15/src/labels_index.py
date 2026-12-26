"""Read-only R12A anchors, original PTS and action alignment, and immutable R15 sampling."""
from pathlib import Path
import hashlib,os,json,uuid,itertools
from collections import Counter
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
R=Path(__file__).resolve().parents[1]
BASE=R.parent/'R12A'
PLAN=BASE/'plans'
VIEWS=BASE/'cache/views'
PROJECT=R.parents[1]
RAW=PROJECT/'data/libero/lerobot_v30'
F5=R.parent/'R10F/weights/F5_ep5_merged.pt'
F5_SHA='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
INDEX='8fbeee705c4834382db4b3b47157a507013d63289d971abb470ef71f9d751e3d'
VIEW='d9a81076f8a80408712d35999ddc100fc74238d1a1c82e4d4db87e4d1ed1dab0'
STATS='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
B=tuple(range(1,7))
PATHS=[()]+list(itertools.combinations(B,3))
N={'train':30598,'dev':3372}
WIDTH={'train':5,'dev':21}
SHARD=8
PROMPTS=PROJECT/'data/prepared/libero/prompts.json'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def check(path,h):
    got=digest(path)
    if got!=h:raise ValueError(f'SHA256 mismatch {path}: {got} != {h}')
def read(path):return json.loads(Path(path).read_bytes())
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def atomic(path,data):
    p=(R/path).resolve()
    assert p.is_relative_to(R)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(f'.{p.name}.{uuid.uuid4().hex}.tmp')
    with t.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    assert t.read_bytes()==data
    os.replace(t,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def save(path,obj):
    atomic(path,(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())
def sample(k):
    # A uniformly distributed ordered triple from 19 possibilities, without modulo bias.
    seed=b'R15/42/'+bytes(k)
    pool=list(range(2,21));result=[0,1];counter=0
    while len(result)<5:
        n=len(pool)
        value=int(sha(seed+counter.to_bytes(4,'big')),16)
        counter+=1
        if value<(2**256//n)*n:result.append(pool.pop(value%n))
    return result
def slots(u):
    assert u in PATHS
    return ([0,1,2]+[b+2 for b in B if b in u]+list(range(21,30)),
            [0,1,2]+[b+2 for b in B if b not in u]+list(range(9,30)))
def base_checks():
    check(PLAN/'index.json',INDEX)
    check(VIEWS/'ready.json',VIEW)
    meta=read(PLAN/'index.json')
    assert meta['stats_sha256']==STATS and meta['counts']==N
    for rel,h in meta['files'].items():check(BASE/rel,h)
    for rel,h in meta['source'].items():check(RAW/rel,h)
    prompts=read(PROMPTS)
    texts=read(PLAN/'text.json')
    assert len(prompts)==len(texts)==40
    for k,v in texts.items():
        assert prompts[int(k)]==v['prompt'] and v['valid_tokens']>0
        check(v['path'],v['sha256'])
    return meta
def index():
    import pyarrow.parquet as pq
    meta=base_checks()
    assert len(PATHS)==21
    p,q=slots(())
    for u in PATHS:
        a,b=slots(u)
        assert a==sorted(set(a)) and b==sorted(set(b)) and Counter(a+b)==Counter(p+q)
        assert (len(a),len(b)) in ((12,30),(15,27)) and set(range(9,30))<=set(b)
        assert Counter((k-3)%6+1 for k in a+b if 3<=k<27)==Counter({i:5 for i in B})
    split=read(PLAN/'split.json')
    epi=pq.read_table(PLAN/'episodes.parquet',use_threads=False).to_pylist()
    windows=pq.read_table(PLAN/'windows.parquet',use_threads=False).to_pylist()
    byep={e['episode_key']:e for e in epi}
    assert len(epi)==len(byep)==len({e['trajectory_sha256'] for e in epi})==1712
    assert set(split['train']).isdisjoint(split['dev'])
    for s,expected in [('train',1542),('dev',170)]:
        assert len(split[s])==len(set(split[s]))==expected
        assert set(split[s])=={k for k,e in byep.items() if e['split']==s}
        assert len({(e['suite'],e['task_id']) for e in epi if e['split']==s})==40
    assert len(windows)==len({w['key_sha256'] for w in windows})==33970
    gt=arrays(PLAN/'ground_truth.npz');obs=arrays(PLAN/'observation.npz');batches=arrays(PLAN/'batches.npz')
    assert set(batches)==set(N)
    assert set(np.unique(gt['physical'][:,:,6]))=={0.,1.}
    assert np.array_equal(gt['cmd'],np.sign(1-2*gt['physical'][:,:,6]))
    for s,n in N.items():
        flat=batches[s].ravel()
        assert np.array_equal(flat[:n],[w['row'] for w in windows if w['split']==s]) and np.all(flat[n:]==-1)
    for suite in SUITES:
        tab=pq.read_table(RAW/f'{suite}_no_noops_lerobot/data',use_threads=False)
        action=np.stack(tab['action'].to_numpy());state=np.stack(tab['observation.state'].to_numpy())
        frames=tab['frame_index'].to_numpy();episodes=tab['episode_index'].to_numpy();times=tab['timestamp'].to_numpy()
        for r,w in enumerate(windows):
            if w['suite']!=suite:continue
            e=byep[w['episode_key']];s=w['split'];t=w['t'];i=w['from_index'];a=slice(i,i+8)
            assert e['split']==s and e['from_index']+t==i and t%8==0 and t+8<=e['length'] and w['valid']==8
            assert r==w['row']==batches[s][w['batch'],w['slot']]
            assert json.loads(w['window_key'])==json.loads(w['episode_key'])+[t]
            assert gt['key'][r]==obs['key'][r]==sha(w['window_key'].encode()).encode()==w['key_sha256'].encode()
            assert np.all(episodes[a]==e['episode']) and np.array_equal(frames[a],np.arange(t,t+8))
            assert np.max(np.abs(times[a]-frames[a]/20))<1e-6
            assert np.array_equal(gt['physical'][r],action[a]) and np.array_equal(obs['state'][r],state[i])
            assert obs['prompt'][r]==e['prompt_id']
            for v in range(2):
                assert w[f'frame{v}']==e[f'frame{v}']+t
                for key in [f'video{v}',f'view_row{v}']:assert obs[key][r]==w[key]
        print('aligned',suite,flush=True)
    check(BASE/'checks/G0.json','9845abb402e6f7f2d8e0f6dd9871cfeb5fa97abddf76f1b7483e0fe6c2fcee6c')
    g0=read(BASE/'checks/G0.json')
    assert g0['status']=='PASS' and g0['views_sha256']==VIEW and g0['plan_sha256']==INDEX
    ready=read(VIEWS/'ready.json')
    assert set(ready)==set(meta['views'])
    for vid,h in sorted(ready.items()):
        j=VIEWS/f'{vid}.json'
        check(j,h)
        m=read(j)
        assert Path(m['path']).is_relative_to(RAW) and meta['views'][vid]==m['windows']
        check(m['path'],m['source_sha256'])
        check(VIEWS/f'{vid}.f32',m['sha256'])
        print('image pair input verified',vid,flush=True)
    sel=np.asarray([sample(k) for k in obs['key'][batches['train'].ravel()[:N['train']]]],dtype='<i8')
    info=dict(status='PASS',source_index=INDEX,views=VIEW,stats=STATS,noise=NOISE,weight=F5_SHA,windows=N,
              episodes={'train':1542,'dev':170},tasks=40,overlap=0,batches=meta['batches'],paths=PATHS,
              train_candidate_digest=sha(sel.tobytes()),sampling='SHA256 R15/42/<key_sha256 hex><uint32 counter big endian>, rejection sampling 3 of 19',
              shard_batches=SHARD,source=digest(__file__),protocol='R15 B4 FP32 pooling V4,V4-V3,text,proprio / F5 K4 H8 N2 d.5',
              candidates={s:n*WIDTH[s] for s,n in N.items()},prompts=digest(PROMPTS))
    save('plans/labels.json',info)
    print('index PASS',digest(R/'plans/labels.json'),info,flush=True)
if __name__=='__main__':index()
