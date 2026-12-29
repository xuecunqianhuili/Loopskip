"""Check selected GR1 frames against original MP4, Parquet, and official metadata.

Run independently of training. Interruption resumes by task from immutable receipts.
The optional RGB cache never contains the next frame, features, or predictions.
"""
import os,time,json,sys,fcntl,hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import demo as d
import numpy as np
import av
from pathlib import Path
C=d.R/'checks'
LOG=d.R/'logs'
ROOT=d.reader['ROOT']
manifest={}
by_ep=defaultdict(list)

def verified(p):
    s=manifest[p.relative_to(ROOT).as_posix()]
    x=p.read_bytes()
    assert len(x)==s['size'],p
    if 'lfs' in s: assert d.sha(x)==s['lfs']['oid'],p
    else: assert hashlib.sha1(f'blob {len(x)}\0'.encode()+x).hexdigest()==s['oid'],p
    return d.sha(x)
def episode(e):
    ds=d.dataset()
    ep=e%1000
    size=int(ds.lengths[e])
    begin=int(ds.offsets[e])
    parquet,video=ds.paths(e)
    hparq=verified(parquet)
    hvid=verified(video)
    vec,x=d.reader['raw_vectors'](parquet,ep,size,int(ds.text[e,1]))
    assert np.array_equal(vec.astype(np.float32),d.vectors()[begin:begin+size])
    assert np.array_equal(x['next.done'],np.arange(size)==size-1)
    assert np.array_equal(x['index'],begin-int(ds.offsets[e-ep])+np.arange(size))
    rows=by_ep[e]
    images=d.reader['rgb_at'](video,[r['t'] for r in rows])
    result=[]
    for r in rows:
        t=r['t']
        raw=images[t].tobytes()
        assert len(raw)==d.FRAME_BYTES
        d.seal(d.rgbfile(r),raw+hashlib.sha256(raw).digest())
        sample=d.read(r)
        assert np.array_equal(sample['image'],images[t])
        assert np.array_equal(sample['state'],vec[t,0].astype(np.float32))
        assert np.array_equal(sample['action'],vec[t:t+12,1].astype(np.float32)) and len(sample['action'])==12
        assert int(ds.text[e,0])==sample['prompt_id'] and sample['prompt']==ds.prompts[r['prompt_id']]
        assert abs(float(x['timestamp'][t])-t/20)<0.002
        result.append(dict(id=r['id'],t=t,rgb=d.sha(raw),state=d.sha(sample['state']),action=d.sha(sample['action'])))
    return dict(episode=e,windows=result,parquet=hparq,video=hvid,drift_s=float(max(abs(x['timestamp']-np.arange(size)/20))))
def metadata(task):
    ds=d.dataset()
    base=ROOT/d.reader['FOLDERS'][task]/'meta'
    files=list(base.glob('*'))
    assert len(files)==5
    mh={p.name:verified(p) for p in files}
    instructions={int(i['task_index']):i['task'] for i in map(json.loads,(base/'tasks.jsonl').read_bytes().splitlines())}
    episodes=list(map(json.loads,(base/'episodes.jsonl').read_bytes().splitlines()))
    assert len(episodes)==1000
    assert ds.info[task]['fps']==20 and ds.info[task]['total_episodes']==1000
    assert ds.info[task]['features']['observation.images.ego_view']['shape']==[256,256,3]
    for local,m in enumerate(episodes):
        e=task*1000+local
        prompt_id,raw=ds.text[e]
        assert m['episode_index']==local and m['length']==ds.lengths[e]
        assert m['tasks']==[instructions[raw]]
        assert ds.prompts[prompt_id]==d.template.format(task=m['tasks'][0])
    return mh
def run():
    global manifest
    with (d.R/'tmp/demo_audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.time()
        windows=d.rows()
        for r in windows: by_ep[r['episode']].append(r)
        assert len(by_ep)==24000
        ds=d.dataset();d.vectors()
        meta=d.data(d.META)
        assert meta['inputs']==d.inputs()
        index=d.data(d.DATA/'cache'/d.rev/'manifest.json')
        assert index['revision']==d.rev
        manifest={s['path']:s for s in index['files']}
        assert len(manifest)==48120
        nworkers=max(1,int(os.environ.get('R20_DEMO_WORKERS','4')))
        print('start',os.getpid(),nworkers,time.time(),d.digest(d.META))
        checked=frames=fresh=0
        seen=set(); receipts=[]
        with ProcessPoolExecutor(nworkers) as pool:
            for task in range(24):
                meta_hash=metadata(task)
                path=C/f'demo_task_{task:02}.json'
                if path.is_file(): entries=d.data(path)['rows']
                else:
                    entries=list(pool.map(episode,range(1000*task,1000*task+1000),chunksize=5))
                    fresh+=1000
                assert len(entries)==1000
                doc=dict(plan_sha256=meta['plan_sha256'],task=task,rows=entries,metadata=meta_hash)
                d.seal(path,d.js(doc))
                for k,x in enumerate(entries):
                    e=1000*task+k
                    assert x['episode']==e and x['drift_s']<.002 and len(x['windows'])==len(by_ep[e])
                    for item in x['windows']:
                        i=item['id']
                        assert i not in seen and windows[i]['episode']==e and item['t']==windows[i]['t']
                        assert d.rgbfile(windows[i]).is_file()
                        seen.add(i)
                    checked+=1
                    frames+=len(x['windows'])
                receipts.append(d.digest(path))
                wall=time.time()-start
                print(d.js(dict(pid=os.getpid(),epoch_s=time.time(),elapsed_s=wall,episodes=checked,windows=frames,fresh=fresh,
                     fresh_eps_s=fresh/wall,eta_s=(24000-checked)*wall/fresh if fresh else None)).decode().strip())
        assert seen==set(range(33960)) and checked==24000
        d.seal(C/'demo_data.json',d.js(dict(status='PASS',plan_sha256=meta['plan_sha256'],demo_sha256=d.digest(d.META),
                 task_receipt_sha256=receipts,revision=d.rev,verified_files=len(manifest),episodes=checked,windows=frames,
                 image='PyAV rgb24 t at PTS=t/20',av=av.__version__,state='observation.state[t]',action='action[t:t+12] FP32',
                 groups=d.groups,select=d.reader['SELECT'],source=d.digest(__file__),reader=d.digest(d.__file__))))
        print('PASS',d.digest(C/'demo_data.json'),time.time())
if __name__=='__main__':
    run()
