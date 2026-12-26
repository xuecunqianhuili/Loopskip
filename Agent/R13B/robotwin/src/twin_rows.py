"""Read every native transition in episode order. Resume verified chunk boundaries."""
import hashlib,json,time,os
import numpy as np
import pyarrow as pa,pyarrow.parquet as pq
from twin_index import OUT,SRC,INFO,put,sha,episode_path
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
def matrix(t,key,n):
    a=t[key].combine_chunks()
    assert a.null_count==0 and a.values.null_count==0 and np.all(np.diff(a.offsets.to_numpy())==14)
    z=a.values.to_numpy().reshape(n,14)
    assert z.dtype==np.float32 and np.isfinite(z).all()
    return z
def main():
    index=json.loads((OUT/'plans/index.json').read_text())
    n=INFO['total_frames']
    lengths=np.asarray(index['lengths']); starts=np.cumsum(lengths)-lengths
    sig=sha(OUT/'plans/index.sha256.json')
    h=OUT/'checks/rows.json'
    targets={'state':OUT/'data/state.npy','action':OUT/'data/action.npy','prompt_id':OUT/'plans/prompt_id.npy'}
    if h.exists():
        meta=json.loads(h.read_text())
        assert sig==meta['index'] and all(sha(p)==meta['arrays'][k] for k,p in targets.items())
        print('verified rows',n,flush=True)
        return
    stage={k:p.with_suffix('.part') for k,p in targets.items()}
    arrays={}
    for k,p in stage.items():
        shape,dtype=((n,),np.int32) if k=='prompt_id' else ((n,14),np.float32)
        arrays[k]=np.lib.format.open_memmap(p,mode='r+' if p.exists() else 'w+',dtype=dtype,shape=shape)
        assert arrays[k].shape==shape and arrays[k].dtype==dtype
    start=time.monotonic()
    summary=[]
    for lo in range(0,len(lengths),500):
        hi=min(lo+500,len(lengths))
        l=int(starts[lo]); r=int(starts[hi]) if hi<len(lengths) else n
        done=OUT/f'checks/rows/{lo:06d}.json'
        done.parent.mkdir(exist_ok=True)
        def cache():return {k:hashlib.sha256(v[l:r]).hexdigest() for k,v in arrays.items()}
        if done.exists():
            row=json.loads(done.read_text())
            if row['index']==sig and row['cache']==cache():
                summary.append(row); continue
        trace=hashlib.sha256()
        disagreements=0
        for e in range(lo,hi):
            b=int(starts[e]); m=int(lengths[e]); ids=np.arange(m)
            source=episode_path(e)
            raw=source.read_bytes()
            trace.update(hashlib.sha256(raw).digest())
            t=pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False)
            assert t.num_rows==m and np.all(t['episode_index'].to_numpy()==e),e
            assert np.array_equal(t['frame_index'].to_numpy(),ids) and np.array_equal(t['index'].to_numpy(),ids+b),e
            assert np.array_equal(t['timestamp'].to_numpy(),(ids/50).astype(np.float32)),e
            pid=t['task_index'].to_numpy()
            assert pid.min()>=0 and pid.max()<len(index['prompts']),e
            st=matrix(t,'observation.state',m); ac=matrix(t,'action',m)
            disagreements+=int(np.any(st[1:]!=ac[:-1],axis=1).sum())
            arrays['state'][b:b+m]=st; arrays['action'][b:b+m]=ac; arrays['prompt_id'][b:b+m]=pid
        for a in arrays.values():a.flush()
        row=dict(index=sig,cache=cache(),range=[lo,hi],source=trace.hexdigest(),different=disagreements)
        put(done,row)
        summary.append(row)
        print('parquet',hi,r,round(time.monotonic()-start,2),'mismatch',disagreements,flush=True)
    for k in ('prompt_id','action','state'):
        os.replace(stage[k],targets[k])
    used=int(np.count_nonzero(np.bincount(arrays['prompt_id'])))
    report=dict(index=sig,episodes=len(lengths),frames=n,arrays={k:sha(p) for k,p in targets.items()},
                published_prompts=len(index['prompts']),used_prompts=used,nonterminal_action_next_state_rows=n-len(lengths),
                mismatches=sum(m['different'] for m in summary),data_sha256=hashlib.sha256(''.join(r['source'] for r in summary).encode()).hexdigest(),
                ranges={k:[v.min(0).tolist(),v.max(0).tolist()] for k,v in arrays.items()})
    put(h,report)
    print(report,flush=True)
if __name__=='__main__':main()
