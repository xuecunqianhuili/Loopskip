"""Whitelist loader. Yields (X, y) float32 arrays for one shard at a time.

Only load_router_data(split) resolves the official R11-accepted release.
For isolated pre-release checks use load_candidate_data(split, manifest).
"""
from base12 import OUT,read,digest
import numpy as np
from pathlib import Path
X_FIELDS=('V4','V4_minus_V3','text','state')
WIDTHS=(1536,1536,4096,8)
def _path(info,folder):
    p=(OUT/info['path']).resolve()
    if not p.is_relative_to(folder.resolve()) or digest(p)!=info['sha256']:
        raise ValueError(f'Invalid artifact {p}')
    return p
def _load(split,m):
    if split not in ('train','dev'):raise ValueError('split must be train or dev')
    version=m['version'];fast=m['fast']
    assert m['slow']=='S' and fast in ('A','B')
    assert tuple(m['fields'])==X_FIELDS and tuple(m['widths'])==WIDTHS
    # Keys and batch slots are used for validation only. Never enumerate numeric columns.
    with np.load(OUT/'plans/batches.npz',allow_pickle=False) as plan:
        expected_batches=plan[split]
    with np.load(OUT/'plans/observation.npz',allow_pickle=False) as obs:
        expected_keys=obs['key']
    seen=set()
    for shard in m['splits'][split]:
        fp=_path(shard['features'],OUT/'features'/version)
        lp=_path(shard['labels'],OUT/'labels'/version/fast)
        with np.load(fp,allow_pickle=False) as f,np.load(lp,allow_pickle=False) as l:
            assert set(f.files)==set(X_FIELDS)|{'key'}
            assert set(l.files)=={'key','delta_E6','delta_Eg','delta_mae','delta_rotation','delta_translation','y'}
            k=f['key'];lk=l['key'];n=len(k)
            assert k.dtype==lk.dtype==np.dtype('S64') and k.shape==lk.shape==(n,) and n==shard['count']
            ids=expected_batches[shard['first']:shard['end']].reshape(-1)
            assert np.array_equal(k,expected_keys[ids[ids>=0]])
            bykey={h:i for i,h in enumerate(lk)}
            assert n==len(set(k))==len(bykey) and set(k)==set(bykey) and not seen.intersection(k)
            seen.update(k)
            vals=[f[name] for name in X_FIELDS]
            assert all(a.shape==(n,w) and a.dtype==np.float32 for a,w in zip(vals,WIDTHS))
            X=np.concatenate(vals,axis=1)
            y=l['y'][[bykey[h] for h in k]]
            assert X.shape==(n,7176) and y.shape==(n,) and y.dtype==np.float32
            assert np.isfinite(X).all() and np.isfinite(y).all()
        yield X,y
    assert len(seen)==m['counts'][split]
def load_router_data(split):
    release=OUT/'results/router_dataset.json'
    if not release.is_file():raise FileNotFoundError('R11 handoff not accepted. No official R12A release.')
    entry=read(release)
    assert entry['status']=='READY'
    m=read(_path(entry['manifest'],OUT/'results'/'locked'))
    assert m['status']=='READY' and m['version']==entry['version'] and m['fast']==entry['fast']
    yield from _load(split,m)
def load_candidate_data(split,manifest):
    p=Path(manifest).resolve()
    assert p.is_relative_to(OUT/'results/candidates')
    m=read(p)
    assert m['status']=='CANDIDATE'
    yield from _load(split,m)
def smoke(manifest=None,staged=None):
    import hashlib
    result={}
    for split in ('train','dev'):
        n=0;positive=0;h=hashlib.sha256()
        it=(_load(split,staged) if staged else load_candidate_data(split,manifest) if manifest else load_router_data(split))
        for X,y in it:
            assert X.shape[0]==len(y) and X.shape[1]==7176 and X.dtype==y.dtype==np.float32
            h.update(X.tobytes());h.update(y.tobytes())
            n+=len(y);positive+=int((y>0).sum())
        assert n==read(OUT/'plans/index.json')['counts'][split]
        result[split]=dict(rows=n,width=7176,dtype='float32',positive=positive,sha256=h.hexdigest())
    return result
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:print(smoke())
    else:
        for candidate in sys.argv[1:]:print(candidate,smoke(candidate))
