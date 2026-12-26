"""Fixed CPU decode queue. Each published packet contains raw action units, two native images and explicit timing keys."""
from common13 import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from plan13 import savearray
from functools import lru_cache
@lru_cache(1)
def spec():
    return read(P/'schedule.json')
@lru_cache(1)
def windows(): return np.load(P/'windows.npy',mmap_mode='r').reshape(-1)
@lru_cache(1)
def promptmap():
    return np.load(P/'prompt_id.npy',mmap_mode='r')[np.load(P/'anchors.npy',mmap_mode='r')]
def scale_ids():return np.load(P/'rms.npy')
def calib_ids():return spec()['calibration_zero_based']
def gate_batches():
    return list(dict.fromkeys(calib_ids()+list(range(12))))
def packet_positions(k):
    return np.arange(k*GB,(k+1)*GB,dtype='i8') if k>=0 else scale_ids()[(-k-1)*GB:(-k)*GB]
def plan_text():
    mapping=promptmap()
    order=np.concatenate([np.concatenate([packet_positions(k) for k in gate_batches()]),np.arange(len(mapping))])
    prompts=read(P/'index.json')['prompts']
    sorted_ids=mapping[order]
    _,first=np.unique(sorted_ids,return_index=True)
    ids=sorted_ids[np.sort(first)]
    keys={};offsets=np.full(len(prompts),-1,dtype=np.int32);use=[]
    for i in ids:
        key=prompts[int(i)]
        if key not in keys:
            keys[key]=len(keys);use.append(i)
        offsets[i]=keys[key]
    assert (offsets[mapping]>=0).all()
    n=offsets[sorted_ids[:GB*len(gate_batches())]].max()+1
    ref={'domain':BENCH,'size':len(use),'gate':int(n),'order':savearray(P/'text_order.npy',np.asarray(use,dtype='i4')),
         'offsets':savearray(P/'text_offsets.npy',offsets),'input':sha(P/'prompt_id.npy'),'index':spec()['index'],
         'wan':sha(A/'review/wan.sha256'),'protocol':sha(OFF/'src/loopedwam/data/text.py'),'shard':128}
    write(P/'text.json',ref,True);print(ref)
@lru_cache(1)
def raw_key():
    return sig(dict(domain=BENCH,rev=spec()['revision'],schedule=sha(P/'schedule.json'),source=sha(D/'src/domain_data.py'),
           layout='PIL-head-left-right' if TWIN else 'egoview',vae=sha(A/'review/wan.sha256'),E=E,H=32))
def packet_file(k):
    return D/'cache/raw'/raw_key()/f'{k:06}.npz'
def readpacket(k):
    path=packet_file(k)
    m=read(path.with_suffix('.json'))
    require(m['sha256']==sha(path) and m['key']==raw_key(),path)
    with np.load(path,allow_pickle=False) as f:
        data={key:f[key] for key in f.files}
    require(np.array_equal(data['position'],packet_positions(k)),f'wrong sample IDs {path}')
    return data
def prepare(k,ds,pool,count):
    p=packet_file(k);p.parent.mkdir(parents=True,exist_ok=True)
    if p.with_suffix('.json').exists():
        require(sha(p)==read(p.with_suffix('.json'))['sha256'],'corrupt packet')
        return
    pos=packet_positions(k)
    win=windows()[pos]
    todo=[(int(row['episode']),int(row['t'])) for row in win]
    def fetch(batch):
        from domain_cache import read_many
        return read_many(ds,batch)
    part=(len(todo)+count-1)//count
    rows=[q for group in pool.map(fetch,[todo[i:i+part] for i in range(0,len(todo),part)]) for q in group]
    valid=np.asarray([x['future'] is not None for x in rows],bool)
    assert np.array_equal(valid,win['future']) and len(rows)==len(pos)
    data={m:np.stack([r[m] for r in rows]) for m in ('image','state','action','prompt_id')}
    assert data['image'].shape==(len(pos),*((384,320) if TWIN else (256,256)),3) and data['image'].dtype==np.uint8
    assert data['action'].shape==(len(pos),32,DIM) and np.isfinite(data['action']).all() and np.isfinite(data['state']).all()
    assert np.array_equal(data['prompt_id'],promptmap()[pos])
    future=np.stack([row['future'] for row in rows if row['future'] is not None])
    assert future.shape[1:]==data['image'].shape[1:] and future.dtype==np.uint8
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f,**data,position=pos,future=future)
        f.flush();os.fsync(f.fileno())
    h=sha(tmp);os.replace(tmp,p)
    write(p.with_suffix('.json'),dict(sha256=h,key=raw_key(),k=k,n=len(rows),nfuture=int(valid.sum()),ids=sig(todo),positions=sig(pos.tolist())))
def run():
    from domain_data import Dataset
    ds=Dataset(); rate=0.; count=int(os.getenv('DECODE_THREADS','2'))
    start=time.monotonic();num=0
    with ThreadPoolExecutor(max_workers=count) as pool:
        order=[-i-1 for i in range((spec()['rms']+GB-1)//GB)]+gate_batches()
        done=maybe(R/'progress.json',{}).get('step',0)
        for k in order+list(range(done,END)):
            if k>=0 and k not in gate_batches() and k>=done+128:
                while k>=done+128:
                    time.sleep(5);done=maybe(R/'progress.json',{}).get('step',0)
            if shutil.disk_usage(D).free < 128*2**30:raise OSError('insufficient reserve for decode queue')
            prepare(k,ds,pool,count)
            num+=1;rate=num*GB/(time.monotonic()-start)
            info=dict(key=raw_key(),pid=os.getpid(),latest=k,count=num,rate=rate,beijing=stamp())
            write(R/'decode.json',info)
            if num%10==1:print(info)
        print('done')
if __name__=='__main__':
    if sys.argv[-1]=='text':
        with locked(R/'textplan.lock'):plan_text()
    else:
        with locked(R/"decode.lock",False):
            (R/"decode.pid").write_text(str(os.getpid()))
            run()
