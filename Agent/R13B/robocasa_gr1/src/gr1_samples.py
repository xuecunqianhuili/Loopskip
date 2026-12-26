"""Exercise random-access reader against the pinned sequential official PyAV decoder."""
import ast, av, fcntl, torch
import numpy as np
import pyarrow.parquet as pq
from domain_data import Dataset, SELECT
from gr1_common import BASE, W, REV, cfg, ROOT, FOLDERS, ThreadPoolExecutor, dump, log, time, os, hashlib, json
from gr1_index import template, lines
torch.set_num_threads(1)

def function(path,name):
    node=next(item for item in ast.parse(path.read_bytes()).body if isinstance(item,ast.FunctionDef) and item.name==name)
    namespace={'np':np,'av':av,'torch':torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]

def digest(x):
    return hashlib.sha256(x.tobytes(order='C')).hexdigest()

def main():
    lock=(BASE/'run/samples.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ds=Dataset()
    decode_all=function(W/'scripts/precompute_latents.py','decode_all')
    vectors=function(W/'scripts/prepare_data.py','vectors')
    form=template()
    tasks=[{r['task_index']:r['task'] for r in lines(ROOT/f/'meta/tasks.jsonl')} for f in FOLDERS]
    pids=np.load(BASE/'plans/prompt_id.npy',mmap_mode='r',allow_pickle=False)
    def compare(i):
        length=int(ds.lengths[i])
        p,v=ds.paths(i)
        while not p.exists() or not v.exists():
            time.sleep(2)
        d=pq.read_table(p,use_threads=False)
        action=vectors(d,'action',np.float64)[:,cfg['GR1_SELECT']].astype(np.float32)
        state=vectors(d,'observation.state',np.float64)[:,cfg['GR1_SELECT']].astype(np.float32)
        reference=decode_all(v,length-1).permute(0,2,3,1).numpy()
        samples=[]
        for t in [0,length//2,length-13,length-12,length-1]:
            r=ds.read(i,t)
            t1=t+12 if t+12<length else None
            selected=np.clip(t+np.arange(32),0,length-1)
            assert np.array_equal(r['image'],reference[t]),(i,t,'rgb')
            assert np.array_equal(r['state'],state[t]),(i,t,'state')
            assert np.array_equal(r['action'],action[selected]),(i,t,'action')
            assert r['image'].dtype==np.uint8 and r['state'].dtype==r['action'].dtype==np.float32
            if t1 is None:
                assert r['future'] is None,(i,t,'missing future')
            else:
                assert np.array_equal(r['future'],reference[t1]),(i,t,'future')
            task_index=int(d['task_index'][t].as_py())
            prompt=form.format(task=tasks[i//1000][task_index])
            assert prompt==ds.prompts[r['prompt_id']] and pids[ds.offsets[i]+t]==r['prompt_id']
            rgb=r['image']
            band_means=[float(x.mean()) for x in (rgb[:43],rgb[43:213],rgb[213:])]
            assert band_means[1]>max(band_means[0],band_means[2]),(i,t,band_means)
            samples.append(dict(t=t,state_t=t,video_s=t/20,parquet_s=d['timestamp'][t].as_py(),
                task_index=task_index,prompt_id=r['prompt_id'],image_sha256=digest(rgb),
                future_t=t1,future_sha256=None if t1 is None else digest(r['future']),
                action_range_inclusive=[t,int(selected[-1])],repeated_tail=32-min(32,length-t),
                valid_executed=min(12,length-t),action_sha256=digest(r['action']),
                state_sha256=digest(r['state']),rgb_band_means=band_means))
        return dict(episode=i,task=ds.strata[i],local=i%1000,length=length,checks=samples)
    episodes=[t*1000+e for e in [0,500,999] for t in range(24)]
    log('comparing',os.getpid(),len(episodes))
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        for row in pool.map(compare,episodes):
            rows.append(row)
            if len(rows)%8==0:
                log('PASS episodes',len(rows))
                dump(BASE/'run/samples.json',dict(revision=REV,verified=len(rows),episodes=rows))
    measurements=np.asarray([s['rgb_band_means'] for row in rows for s in row['checks']])
    report=dict(passed=True,revision=REV,count=len(measurements),samples_per_episode=5,
                measured_rgb_band_slices=[[0,43],[43,213],[213,256]],
                band_means=measurements.mean(axis=0).tolist(),
                band_min=measurements.min(axis=0).tolist(),band_max=measurements.max(axis=0).tolist(),
                layout='uint8 HWC RGB [256,256,3]; float32 state [29], action [32,29]',
                oracle='scripts/precompute_latents.py::decode_all, scripts/prepare_data.py::vectors, src/loopedwam/data/windows.py::Windows.fields',
                episodes=rows)
    dump(BASE/'checks/g0_samples.json',report)
    log('PASS',report['count'],report['band_means'])

if __name__=='__main__':main()
