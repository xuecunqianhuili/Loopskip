"""Independent verifier. No policy or production loss imports. Uses direct data and separate FP64 arithmetic."""
from base12 import *
import numpy as np,pyarrow.parquet as pq,torch
from collections import defaultdict
def close(x,y,tol=1e-6):
    assert x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    delta=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
    assert delta<=tol,(delta,tol)
    return delta
def exact(x,y):
    assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(x.dtype,y.dtype,x.shape,y.shape)
def coefficients(field):
    s=read(STATS)[field]['default']
    lo,hi=[np.asarray(s['global_'+k],dtype='f4') for k in ('min','max')]
    assert np.all(hi-lo>1e-4)
    scale=np.float32(2)/(hi-lo)
    return scale,-np.float32(1)-lo*scale
def proof(key_text):
    raw=json.dumps(['R12A-v1/main']+json.loads(key_text),ensure_ascii=False,separators=(',',':')).encode()
    seed=int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')%(1<<63)
    z=torch.randn([1,8,7],generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.float32)
    return seed,hashlib.sha256(z.numpy().tobytes()).hexdigest().encode()
def metric(z,gt):
    # Rebuild in float64 from raw u and physical commands. No reliance on stored E.
    v=z['physical'].astype('f8')
    cmd=np.sign(1.-2.*v[:,:,6]).astype('i1')
    exact(z['cmd'],cmd)
    c=np.count_nonzero(cmd!=gt['cmd'],axis=1)/8.
    abs6=np.abs(z['u'][:,:,:6].astype('f8')-gt['u'][:,:,:6].astype('f8'))
    q=abs6.sum(axis=(1,2))/48.
    phys=np.abs(v[:,:,:6]-gt['physical'][:,:,:6].astype('f8')).sum(axis=1)/8.
    return {'E6':q,'Eg':c,'E':q+c/10.,'mae':phys,'translation':phys[:,:3].sum(1)/3.,'rotation':phys[:,3:].sum(1)/3.}
def critical_index(spec):
    assert digest(OUT/'plans/index.json')==spec['index_sha256']
    index=plan_hashes()
    for k,h in index['source'].items():assert digest(RAW/k)==h,k
    assert digest(STATS)==index['stats_sha256']==spec['stats_sha256']==STAT_SHA
    assert index['index_signature']==spec['index']
    w=pq.read_table(OUT/'plans/windows.parquet').to_pylist()
    ep=pq.read_table(OUT/'plans/episodes.parquet').to_pylist()
    gt=unpack(OUT/'plans/ground_truth.npz')
    st=unpack(OUT/'plans/observation.npz')
    split=read(OUT/'plans/split.json')
    batches=unpack(OUT/'plans/batches.npz')
    assert len(w)==len(set(r['window_key'] for r in w))==len(set(r['key_sha256'] for r in w))==index['windows']
    assert len(ep)==len(set(r['trajectory_sha256'] for r in ep))==1712
    assert not set(split['train']).intersection(split['dev'])
    assert len(set(split['train']+split['dev']))==1712
    byep={e['episode_key']:e for e in ep}
    for s in ('train','dev'):
        assert {e['episode_key'] for e in ep if e['split']==s}==set(split[s])
        assert set(batches[s][batches[s]>=0])=={j for j,r in enumerate(w) if r['split']==s}
    assert np.count_nonzero(np.concatenate(list(batches.values()))>=0)==len(w)
    for suite in SUITES:
        raw=pq.read_table(asset(suite)/'data',columns=['action','observation.state','episode_index','frame_index'])
        raw_u=np.stack(raw['action'].to_numpy());raw_s=np.stack(raw['observation.state'].to_numpy())
        ids=raw['episode_index'].to_numpy();t=raw['frame_index'].to_numpy()
        for j,r in enumerate(w):
            if r['suite']!=suite:continue
            e=byep[r['episode_key']]
            assert r['split']==e['split'] and r['row']==batches[r['split']][r['batch'],r['slot']]==j
            a=r['from_index']
            assert a==e['from_index']+r['t'] and a+8<=e['to_index'] and r['t']%8==0 and r['valid']==8
            assert np.all(ids[a:a+8]==r['episode']) and t[a]==r['t'] and t[a+7]==r['t']+7
            exact(gt['physical'][j],raw_u[a:a+8]);exact(st['state'][j],raw_s[a])
            assert gt['key'][j]==str(r['key_sha256']).encode()==sha(r['window_key']).encode()==st['key'][j]
    scale,offset=coefficients('action')
    exact(gt['u'],(gt['physical']*scale+offset).clip(-5,5))
    exact(gt['cmd'],np.sign(1.-gt['physical'][:,:,6]*2.).astype(np.int8))
    return index,w,gt,st,batches
def verify(spec,routes,complete=True,markers=None):
    index,w,gt,obs,batches=critical_index(spec)
    version=spec['version']
    if markers is None:markers=sorted((OUT/'predictions'/version/'commits').glob('*.json'))
    expected=set(gt['key'])
    ss,so=coefficients('state');scale,offset=coefficients('action')
    seen=set();assignments=set();seen_noise=set();seen_seeds=set()
    max_err=defaultdict(float);near=[];counters=defaultdict(int);gpu=set()
    txt={}
    for p,r in read('plans/text.json').items():
        assert digest(r['path'])==r['sha256']
        v=torch.load(r['path'],map_location='cpu',weights_only=True)
        mask=v['mask'].bool()
        assert mask.tolist()==r['mask']
        c=v['context'] if v.get('packed_context',False) else v['context'][mask]
        txt[int(p)]=c.double().mean(0).float().numpy()
    z42=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42),dtype=torch.float32)
    shared=hashlib.sha256(z42.numpy().tobytes()).hexdigest()
    assert spec['dev_noise_42']==shared
    def record(k,a,b):max_err[k]=max(max_err[k],close(a,b))
    for marker in markers:
        m=read(marker)
        assert m['signature']==spec['signature'] and m['version']==version and set(routes)<=set(m['routes'])
        s=m['split'];n=m['count'];gpu.add(m['gpu'])
        assert spec['devices'][m['gpu']]['uuid']==m['uuid']
        assert m['end']-m['first']==len(m['batches']) and m['end']<=len(batches[s])
        assert m['program']['pair12.py']==spec['src']['src/pair12.py']
        ids=[]
        for b,j in zip(m['batches'],range(m['first'],m['end'])):
            assert b['batch']==j and j>=0 and (s,j) not in assignments
            assignments.add((s,j))
            slots=batches[s][j];real=slots[slots>=0].tolist()
            assert real==b['rows'] and all(v>=0 and np.isfinite(v) for v in b['timing'].values())
            ids.extend(real)
        assert n==len(ids) and min(ids)>=0
        k=gt['key'][ids]
        assert len(set(k))==n and not seen.intersection(k)
        seen.update(k)
        def load(name):
            entry=m['files'][name]
            path=(OUT/entry['path']).resolve()
            assert path.is_relative_to(OUT) and digest(path)==entry['sha256'] and entry['bytes']==path.stat().st_size
            a=unpack(path)
            exact(a.pop('key'),k)
            for col,val in a.items():
                assert val.shape[0]==n
                if val.dtype.kind=='f':assert val.dtype==np.float32 and np.isfinite(val).all()
            return a
        obs4=load('features')
        assert set(obs4)=={'V4','V4_minus_V3','text','state'}
        for col,width in [('V4',1536),('V4_minus_V3',1536),('text',4096),('state',8)]:
            assert obs4[col].shape==(n,width) and obs4[col].dtype==np.float32
        exact(obs4['state'],np.clip(obs['state'][ids]*ss+so,-5,5))
        close(obs4['text'],np.stack([txt[p] for p in obs['prompt'][ids]]),1e-5)
        seeds,hashes=zip(*(proof(w[i]['window_key']) for i in ids))
        exact(load('meta')['seeds'],np.asarray(seeds,'i8'))
        assert not seen_noise.intersection(hashes) and not seen_seeds.intersection(seeds)
        seen_noise.update(hashes);seen_seeds.update(seeds)
        ref={t:x[ids] for t,x in gt.items()}
        for tag in (['','audit_'] if s=='dev' else ['']):
            initial=np.full(n,shared.encode(),dtype='S64') if tag else np.array(hashes,dtype='S64')
            recomputed={};saved={}
            for r in routes:
                z=load(tag+r);saved[r]=z
                exact(initial,z['initial'])
                assert z['u'].shape==z['physical'].shape==(n,8,7)
                record('denorm',z['physical'],(z['u']-offset)/scale)
                values=metric(z,ref)
                for name,val in values.items():record(name,z[name],val)
                recomputed[r]=values
            for r in routes[1:]:
                labels=load(tag+'y'+r)
                for name in recomputed[r]:
                    field='y' if name=='E' else 'delta_'+name
                    want=recomputed[r][name]-recomputed['S'][name]
                    exact(labels[field],saved[r][name]-saved['S'][name])
                    record(tag+field+'_'+r,labels[field],want)
                    if field=='y':
                        for q in np.where(np.sign(want)!=np.sign(labels[field]))[0]:
                            assert abs(want[q])<=1.e-6 and abs(labels[field][q])<=1.e-6
                            near.append(dict(key=k[q].decode(),route=r,audit=bool(tag),stored=float(labels[field][q]),fp64=float(want[q])))
            counters['audit42' if tag else s]+=n
    assert seen<=expected and len(seen)==len(seen_noise)==len(seen_seeds)
    if complete:
        assert seen==expected and len(assignments)==sum(len(x) for x in batches.values())
        assert dict(counters)==dict(**index['counts'],audit42=index['counts']['dev'])
    assert all(a<=1.e-6 for a in max_err.values())
    print('independent',version,routes,dict(counters),max(max_err.values()),'sign exceptions',len(near))
    return dict(status='PASS',complete=complete,version=version,routes=routes,counts=dict(counters),shards=len(markers),
        devices=sorted(gpu),keys=len(seen),unique_main_seeds=len(seen_seeds),max_abs=dict(max_err),max_y_abs=max(v for k,v in max_err.items() if k.startswith(('y_','audit_y_'))),
        near_zero_sign_differences=near,source_sha256=digest(__file__),evidence=sig([[p.name,digest(p)] for p in markers]))
if __name__=='__main__':
    import sys
    spec=read('plans/'+sys.argv[1]+'/manifest.json')
    report=verify(spec,sys.argv[2],complete='--partial' not in sys.argv)
    out=OUT/'checks'/spec['version']/('precheck' if not report['complete'] else 'independent')
    save(out/(sys.argv[2]+'-'+str(report['keys'])+'.json'),report)
