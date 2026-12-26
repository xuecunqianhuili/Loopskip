"""Whole-corpus alignment audit. Check directly against the pinned files as they arrive."""
import av
import fcntl
import numpy as np
from domain_data import Dataset, raw_vectors, VECTORS
from gr1_common import BASE, REV, FOLDERS, ROOT, META, W, dump, log, time, os, json, hashlib, ThreadPoolExecutor
from gr1_priority import priority

JOURNAL=BASE/'run/alignment.jsonl'
CHECK=BASE/'checks/alignment.json'
SUBSET=BASE/'checks/g0_samples.json'
CORPUS=BASE/'checks/corpus_sha.json'
RESULT=BASE/'checks/g0_data.json'
STATS=BASE.parents[1]/'R13A/weights/robocasa_gr1/LoopedWAM-E/dataset_stats.json'
TMP=VECTORS.with_suffix('.partial.npy')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()


def main():
    lock=(BASE/'run/audit.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ds=Dataset()
    pids=np.load(BASE/'plans/prompt_id.npy',mmap_mode='r',allow_pickle=False)
    assert pids.dtype==np.int32 and pids.shape==(ds.offsets[-1],)
    assert sha(STATS)=='4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
    prompt_sha=sha(BASE/'plans/prompt_id.npy')
    vector_shape=(int(ds.offsets[-1]),2,29)
    done=set()
    frames=0
    max_drift=0.
    cache=VECTORS if VECTORS.exists() else TMP
    vectors=np.lib.format.open_memmap(cache,mode=('r+' if cache.exists() else 'w+'),shape=vector_shape,dtype=np.float32)
    assert vectors.shape==vector_shape and vectors.dtype==np.float32
    def bounds(i):
        return slice(*ds.offsets[i:i+2])
    def digest(i):
        return hashlib.sha256(vectors[bounds(i)]).hexdigest()
    if JOURNAL.exists():
        with JOURNAL.open('rb+') as f:
            while True:
                pos=f.tell()
                line=f.readline()
                if not line:break
                try:row=json.loads(line)
                except json.JSONDecodeError:
                    if f.read():raise
                    f.truncate(pos);break
                i=row['episode']
                if (i not in done and row['revision']==REV and row['prompt_sha']==prompt_sha
                    and row['length']==int(ds.lengths[i]) and digest(i)==row['sha']):
                    done.add(i)
                    frames+=row['length']
                    max_drift=max(max_drift,row['drift_s'])
    def audit(i):
        p,v=ds.paths(i)
        e=i%1000
        length=int(ds.lengths[i])
        x,c=raw_vectors(p,e,length,ds.text[i,1])
        assert np.all(pids[bounds(i)]==ds.text[i,0]),(i,'prompt_id')
        start=ds.offsets[i]-ds.offsets[i-e]
        assert np.array_equal(c['index'],start+np.arange(length)),(i,'index')
        assert np.array_equal(c['next.done'],np.arange(length)==length-1),(i,'next.done')
        drift=float(np.max(np.abs(c['timestamp']-np.arange(length)/20)))
        with av.open(str(v)) as container:
            stream=container.streams.video[0]
            assert (stream.width,stream.height,stream.frames,stream.average_rate)==(256,256,length,20),(i,'video shape/rate')
            pts=sorted(x.pts for x in container.demux(stream) if x.size>0)
            scale=stream.time_base*20
            assert len(pts)==length and np.array_equal(np.asarray(pts)*scale.numerator,
                 np.arange(length)*scale.denominator),(i,'PTS')
        vectors[bounds(i)]=x
        return dict(episode=i,length=length,sha=digest(i),revision=REV,prompt_sha=prompt_sha,drift_s=drift)
    order,phases=priority()
    begin=last=time.monotonic()
    log('begin',os.getpid(),len(done),phases)
    def status():
        progress=dict(pid=os.getpid(),ts=time.time(),episodes=len(done),frames=frames,
                elapsed_s=time.monotonic()-begin,max_timestamp_error_s=max_drift,
                phases={key:sum(i in done for i in order[:n]) for key,n in phases.items()})
        dump(BASE/'run/validation.json',progress)
        log(progress)
    def available(i):
        p,v=ds.paths(i)
        return p.is_file() and v.is_file()
    replay=[i*1000+e for e in range(200) for i in range(24)]
    queue=list(dict.fromkeys(replay+order))
    pre=[i for i in queue if i not in done and available(i)]
    with ThreadPoolExecutor(3) as pool,JOURNAL.open('a') as journal:
        while len(done)<len(order):
            if pre:
                batch,pre=pre[:128],pre[128:]
            else:
                pending=[i for i in order if i not in done]
                batch=[i for i in pending[:160] if available(i)][:128]
                if not batch:
                    if CORPUS.exists():
                        raise FileNotFoundError(f'corpus missing episode {pending[0]}')
                    if time.monotonic()-last>30:status();last=time.monotonic()
                    time.sleep(3)
                    continue
            rows=list(pool.map(audit,batch))
            vectors.flush()
            for row in rows:
                done.add(row['episode'])
                frames+=row['length']
                max_drift=max(max_drift,row['drift_s'])
                journal.write(json.dumps(row,separators=(',',':'))+'\n')
            journal.flush();os.fsync(journal.fileno())
            if time.monotonic()-last>20:status();last=time.monotonic()
    status()
    assert frames==6020058 and len(done)==24000
    while not CORPUS.exists():time.sleep(5)
    corpus=json.loads(CORPUS.read_bytes())
    assert corpus==dict(revision=REV,files=48120,bytes=42023804165,manifest_sha256=sha(META/'manifest.json'))
    reference=json.loads(STATS.read_bytes())
    checkstats={}
    for k,kind in enumerate(['state','action']):
        s=reference[kind]['default']
        for name,op in [('global_min',np.min),('global_max',np.max)]:
            values=op(vectors[:,k],axis=0)
            expected=np.asarray(s[name],dtype=np.float32)
            checkstats[kind+'_'+name]=dict(equal=np.array_equal(values,expected),max_abs=float(abs(expected-values).max()))
    log('stats',checkstats)
    assert all(row['equal'] for row in checkstats.values()),checkstats
    del vectors
    if cache!=VECTORS:os.replace(cache,VECTORS)
    report=dict(passed=True,revision=REV,episodes=len(done),frames=frames,task_count=len(FOLDERS),
            state_action_vectors_sha256=sha(VECTORS),prompt_id_sha256=prompt_sha,
            max_timestamp_error_s=max_drift,source='scripts/prepare_data.py:134-178',
            stats_sha256=sha(STATS),extrema_f32=checkstats,verified=corpus,
            journal_sha256=sha(JOURNAL),video_pts_hz=20,prompt_checks=frames,
            frame_checks=['task_index == annotation.human.coarse_action == metadata task id',
                          'prompt_id.npy equals corresponding metadata prompt',
                          'index contiguous within task, next.done only at final frame',
                          'episode_index, timestamp t/20 (2ms), exact video presentation timestamp t/20'])
    dump(CHECK,report)
    while not SUBSET.exists():time.sleep(5)
    samples=json.loads(SUBSET.read_bytes())
    assert samples['passed'] and samples['revision']==REV
    report.update(samples=samples['count'],sample_sha256=sha(SUBSET),
          sample_path=str(SUBSET),future_valid=int(np.maximum(ds.lengths-12,0).sum()),
          index_sha256=sha(BASE/'plans/index.json'),dataset_sha256=sha(BASE/'src/domain_data.py'))
    dump(RESULT,report);log('PASS',RESULT)

if __name__=='__main__':main()
