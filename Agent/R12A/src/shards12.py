"""Full B4 ranges only. A commit record is the only visibility boundary."""
from base12 import *
import numpy as np
SIZE=16
def tree(version,test=None):
    return OUT if test is None else OUT/'checks'/version/'restart'/test
def catalogue(version,test=None):return tree(version,test)/'predictions'/version/'commits'
def records(version,test=None):
    return sorted(catalogue(version,test).glob('*.json'))
def read_marker(p,spec,rehash=True):
    m=read(p)
    assert m['signature']==spec['signature'] and m['version']==spec['version'] and m['split'] in ('train','dev')
    assert 0<=m['first']<m['end'] and m['routes'] in ('SA','SB','SAB','') and m['count']==sum(len(x['rows']) for x in m['batches'])
    assert [x['batch'] for x in m['batches']]==list(range(m['first'],m['end']))
    for a in m['files'].values():
        f=(OUT/a['path']).resolve()
        assert f.is_relative_to(OUT) and f.stat().st_size==a['bytes']
        if rehash:assert digest(f)==a['sha256'],str(f)
    return m
def commit(spec,split,first,outputs,routes,i,started,test=None):
    version=spec['version'];root=tree(version,test)
    end=first+len(outputs);base=f'{split}-{first:05d}-{end:05d}'
    mpath=catalogue(version,test)/f'{base}.json'
    assert not mpath.exists() and len(outputs)>0
    assert all(np.all(rows[:len(result['meta']['key'])]>=0) for rows,result in outputs)
    batches=[dict(batch=j,rows=rows[rows>=0].tolist(),timing=out['timing']) for j,(rows,out) in enumerate(outputs,first)]
    files={}
    def stack(get):
        data=[get(x) for rows,x in outputs]
        return {k:np.concatenate([q[k] for q in data]) for k in data[0]}
    meta=stack(lambda o:o['meta']);keys=meta['key']
    assert len(keys)==len(set(keys))==sum(len(b['rows']) for b in batches)
    def write(tag,folder,obj):
        path=root/folder/(base+'.npz')
        if path.exists():path=path.with_name(base+'.'+uuid.uuid4().hex[:12]+'.npz')
        arrays=dict(obj,key=keys)
        for k,v in arrays.items():
            assert len(v)==len(keys) and (v.dtype.kind=='S' or np.isfinite(v).all())
        checksum=pack(path,**arrays)
        restored=unpack(path)
        assert set(restored)==set(arrays)
        for k,x in restored.items():
            assert x.dtype==arrays[k].dtype and x.shape==arrays[k].shape and x.tobytes()==arrays[k].tobytes()
        files[tag]=dict(path=str(path.relative_to(OUT)),bytes=path.stat().st_size,sha256=checksum)
    write('meta',f'predictions/{version}/noise',meta)
    write('features',f'features/{version}',stack(lambda o:o['features']))
    for r in routes:
        for prefix in (['','audit_'] if split=='dev' else ['']):
            variant='audit42/' if prefix else ''
            write(prefix+r,f'predictions/{version}/{variant}{r}',stack(lambda o:o[prefix+'predictions'][r]))
            if r!='S':write(prefix+'y'+r,f'labels/{version}/{variant}{r}',stack(lambda o:o[prefix+'labels'][r]))
    m=dict(signature=spec['signature'],version=version,routes=routes,split=split,first=first,end=end,count=len(keys),batches=batches,
           gpu=i,uuid=spec['devices'][i]['uuid'],pid=os.getpid(),started=started,completed=time.time(),at=now(),files=files,
           program={q:digest(OUT/'src'/q) for q in ('pair12.py','shards12.py','gates12.py','worker12.py')})
    save(mpath,m)
    return m
def table(spec,rehash=True,test=None,recover=False):
    assignments={}
    for p in records(spec['version'],test):
        try:m=read_marker(p,spec,rehash)
        except (ValueError,AssertionError,OSError,KeyError) as exc:
            if not recover:raise
            quarantine=local(OUT/f"checks/{spec['version']}/damaged/{time.time_ns()}-{p.name}")
            os.rename(p,quarantine);fsdir(p.parent);fsdir(quarantine.parent)
            log('logs/recovery.jsonl',dict(reason=str(exc),preserved=str(quarantine)))
            continue
        for j in range(m['first'],m['end']):
            k=(m['split'],j)
            assert k not in assignments,k
            assignments[k]=m
    return assignments
def ranges(spec,done):
    plan=read('plans/index.json')['batches']
    for split in ['dev','train']:
        for first in range(0,plan[split],SIZE):
            end=min(first+SIZE,plan[split])
            a=first
            while a<end:
                if (split,a) in done:
                    a+=1;continue
                b=a+1
                while b<end and (split,b) not in done:b+=1
                yield (split,a,b)
                a=b
