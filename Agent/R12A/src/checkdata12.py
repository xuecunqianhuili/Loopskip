"""Second read of the original Parquet rows and independent PTS-based seeks."""
from base12 import *
import av, torch, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from adapter.eval_libero import format_views
D=OUT/'cache/views'
def seek(job):
    name,spec=job
    file=spec['file']
    results={}
    with av.open(file) as c:
        s=c.streams.video[0];s.thread_count=1
        for idx in sorted(spec['targets']):
            c.seek(round(idx/20/s.time_base),backward=True,any_frame=False,stream=s)
            for fr in c.decode(s):
                pts=fr.pts*fr.time_base*20
                if pts<idx:continue
                assert pts==idx,(file,idx,pts)
                rgb=fr.to_rgb().to_ndarray()
                x=format_views([rgb])
                results[str(idx)]=[sha(rgb.tobytes()),sha(x.numpy().tobytes())]
                break
    assert len(results)==len(spec['targets'])
    save(OUT/f'checks/seek/{name}.json',results)
    return name,len(results)
def independent():
    plan=plan_hashes()
    gt=unpack('plans/ground_truth.npz');obs=unpack('plans/observation.npz')
    ep=pq.read_table('plans/episodes.parquet').to_pylist()
    windows=pq.read_table('plans/windows.parquet').to_pylist()
    groups=defaultdict(list);byvideo=defaultdict(list)
    for r in ep:
        groups[(r['suite'],r['task_id'])].append(r)
        for side in (0,1):byvideo[r[f'video{side}']].append(r)
    assert len(groups)==40
    focus=set()
    for rows in groups.values():
        ordered=sorted(rows,key=lambda r:sig([1201,*json.loads(r['episode_key'])]))
        for j,e in enumerate(ordered):
            assert e['split']==('dev' if j<max(1,round(len(rows)*.1)) else 'train')
        focus.update((ordered[0]['episode_key'],ordered[-1]['episode_key']))
    for rows in byvideo.values():focus.update((rows[0]['episode_key'],rows[-1]['episode_key']))
    split=read('plans/split.json')
    assert not set(split['dev']) & set(split['train'])
    assert len(set(split['dev']+split['train']))==len(ep)
    batches=unpack('plans/batches.npz')
    byep={e['episode_key']:e for e in ep}
    seen=set();probes=defaultdict(dict);jobs={}
    for s in SUITES:
        raw=pq.read_table(asset(s)/'data',use_threads=False)
        act=np.stack(raw['action'].to_numpy());state=np.stack(raw['observation.state'].to_numpy())
        epid=raw['episode_index'].to_numpy();frames=raw['frame_index'].to_numpy();ts=raw['timestamp'].to_numpy()
        meta={e['episode_index']:e for e in raw_eps(s)}
        for w in windows:
            if w['suite']!=s:continue
            e=byep[w['episode_key']];eid=w['episode'];t=w['t'];r=w['row'];j=w['from_index']
            assert e['split']==w['split'] and batches[w['split']][w['batch'],w['slot']]==r
            assert np.all(epid[j:j+8]==eid) and frames[j]==t and np.all(np.diff(frames[j:j+8])==1)
            assert w['valid']==8 and t%8==0 and t+8<=e['length'] and w['window_key'] not in seen
            assert gt['physical'][r].tobytes()==act[j:j+8].tobytes() and obs['state'][r].tobytes()==state[j].tobytes()
            assert w['window_key']==key([*json.loads(e['episode_key']),t])
            assert gt['key'][r]==obs['key'][r]==sha(w['window_key']).encode()
            seen.add(w['window_key'])
            if t not in (0,e['complete']//2*8,(e['complete']-1)*8):continue
            for v,k in enumerate(VIEWS):
                m=meta[eid];prefix='videos/'+k+'/'
                file=video_file(asset(s),v,m[prefix+'chunk_index'],m[prefix+'file_index'])
                pts=20*(float(m[prefix+'from_timestamp'])+float(ts[j]))
                assert abs(pts-round(pts))<2e-5
                vid=w[f'video{v}'];i=round(pts)
                assert i==w[f'frame{v}'] and vid==obs[f'video{v}'][r]
                probes[vid][str(i)]=int(obs[f'view_row{v}'][r])
                if e['episode_key'] in focus:
                    jobs.setdefault(vid,dict(file=str(file),targets=set()))['targets'].add(i)
    assert len(seen)==sum(e['length']//8 for e in ep)==plan['windows']
    assert sum(len(z) for z in probes.values())==len(ep)*6
    with ThreadPoolExecutor(3) as pool:
        report=dict(pool.map(seek,jobs.items()))
    print('PTS seeks',sum(report.values()),'files',len(report))
    save('checks/alignment.json',dict(probes=probes,seeks=report,episodes_reseek=len(focus),windows=len(seen),index=plan['index_signature']))
def finish_g0():
    plan=plan_hashes()
    alignment=read('checks/alignment.json')
    ready=read(D/'ready.json')
    assert set(ready)==set(plan['views'])==set(alignment['seeks'])
    frames=0;count=0;probes=0;rechecked=0
    for vid,h in ready.items():
        p=D/f'{vid}.json'
        assert digest(p)==h
        m=read(p)
        assert m['windows']==plan['views'][vid] and m['frames']==plan['boundaries'][vid]
        assert digest(m['path'])==m['source_sha256']
        path=D/f'{vid}.f32'
        assert digest(path)==m['sha256']
        block=np.memmap(path,dtype='<f4',mode='r',shape=(m['windows'],3,224,224))
        assert block.nbytes==path.stat().st_size
        frames+=m['frames'];count+=m['windows']
        seeks=read(f'checks/seek/{vid}.json')
        assert set(seeks)<=set(m['probes'])==set(alignment['probes'][vid])
        for pos,(idx,raw,x) in m['probes'].items():
            assert alignment['probes'][vid][pos]==idx
            assert sha(block[idx].tobytes())==x
            if pos in seeks:
                assert seeks[pos]==[raw,x],(vid,pos)
                rechecked+=1
            probes+=1
    assert frames==2*plan['frames'] and count==2*plan['windows']
    assert probes==6*plan['episodes'] and rechecked==sum(alignment['seeks'].values())
    bounds=[list(samples(i)) for i in [7,8,9]]
    assert bounds==[[],[0],[0]]
    data=dict(status='PASS',tasks=40,episodes=plan['episodes'],windows=plan['windows'],frames_per_view=frames//2,files=len(ready),
              independent_seek_views=rechecked,first_middle_last_views=probes,windows_state_gt=plan['windows'],boundaries_7_8_9=bounds,
              split_overlap=0,duplicate_keys=0,plan_sha256=digest('plans/index.json'),views_sha256=digest(D/'ready.json'),
              alignment_sha256=digest('checks/alignment.json'),preprocessing='LeRobot RGB is already oriented. PyAV RGB24, float32 /255, bilinear antialias 224x224, main|wrist, *2-1. No clipping, augmentation or video latents.')
    save('checks/G0.json',data);print(data)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='seek':independent()
    elif sys.argv[1]=='verify':finish_g0()
