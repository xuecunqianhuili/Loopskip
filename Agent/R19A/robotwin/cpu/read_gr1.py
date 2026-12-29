"""CPU engineering input from the first unmodified official demonstration, frame 0."""
from hashlib import sha1,sha256
from pathlib import Path
import json
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loopedwam.data.robocasa_gr1 import DATASET_REVISION, DATASET_REPO, GR1_FOLDERS, GR1_SELECT, GR1_GROUPS
from base19 import R13B, check, sha, read


def load():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    base=R13B/'robocasa_gr1'
    folder=base/'data'/DATASET_REVISION/GR1_FOLDERS[0]
    registry=base/'cache'/DATASET_REVISION/'manifest.json'
    manifest=read(registry)
    check(manifest['revision']==DATASET_REVISION and manifest['repo']==DATASET_REPO,'GR1 release id')
    hashes={item['path']:item for item in manifest['files']}
    samples=base/'checks/g0_samples.json'
    check(sha(samples)=='cbc26f26cd9fcbc203515f6d7609e5b81859ce1fd6b99a1953f22da437d0510a','R13 reference')
    first=read(samples)['episodes'][0]
    ref=first['checks'][0]
    check(first['episode']==ref['t']==ref['state_t']==0,'expected first official observation')
    video=folder/'videos/chunk-000/observation.images.ego_view/episode_000000.mp4'
    state=folder/'data/chunk-000/episode_000000.parquet'
    tasks=folder/'meta/tasks.jsonl'
    episodes=folder/'meta/episodes.jsonl'
    sources={}
    for f in (video,state,tasks,episodes):
        meta=hashes[str(f.relative_to(folder.parent))]
        data=f.read_bytes()
        if 'lfs' in meta:
            check(sha256(data).hexdigest()==meta['lfs']['oid'],'bad GR1 LFS digest')
        else:
            check(sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==meta['oid'],'bad GR1 metadata digest')
        sources[str(f)]=sha256(data).hexdigest()
    with av.open(str(video)) as v:
        v.streams.video[0].thread_count=1
        frame=next(v.decode(video=0))
        check(frame.pts==0,'frame timestamp')
        rgb=frame.to_ndarray(format='rgb24')
    row=pq.read_table(state,use_threads=False,columns=['observation.state','task_index','timestamp','annotation.human.coarse_action']).slice(0,1)
    vector=np.asarray(row['observation.state'][0].as_py(),np.float64)[list(GR1_SELECT)]
    check(float(row['timestamp'][0].as_py())==0 and vector.shape==(29,), 'wrong state')
    check(sha256(vector.astype(np.float32).tobytes()).hexdigest()==ref['state_sha256']
          and sha256(rgb.tobytes()).hexdigest()==ref['image_sha256'],'GR1 first-frame or state drift')
    idx=row['task_index'][0].as_py()
    check(idx==row['annotation.human.coarse_action'][0].as_py()==ref['task_index'],'GR1 prompt id')
    table=[json.loads(s) for s in tasks.read_text().splitlines()]
    text=next(t['task'] for t in table if t['task_index']==idx)
    first_episode=json.loads(episodes.read_text().splitlines()[0])
    check(text and first_episode['tasks']==[text] and first_episode['episode_index']==0,'GR1 prompt text')
    obs={'video.ego_view':rgb[None,None],'annotation.human.coarse_action':np.array([text])}
    i=0
    for group,n in GR1_GROUPS:
        obs['state.'+group]=vector[None,None,i:i+n]
        i+=n
    check(i==29,'group count')
    scene=dict(source=DATASET_REPO, revision=DATASET_REVISION, release_folder=GR1_FOLDERS[0],
               episode=0, frame=0, video_sha256=ref['image_sha256'], state_sha256=ref['state_sha256'],
               files=sources, engineering_only=True, source_kind='official demonstration, offline, no simulator')
    return 'gr1', obs, text, scene, str(video)
