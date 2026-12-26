"""Lock the LeRobot index and the published frame-to-instruction table."""
import ast, hashlib, json, os
from pathlib import Path
import yaml
OUT=Path(__file__).resolve().parents[1]
REPO=OUT.parents[2]
SRC=Path('/home/shared/RoboSIM/RoboTwin/robotwin2.0')
OFF=REPO/'third_git/LoopedWAM'
SIM=REPO/'Agent/R13A/vendor/twin/RoboTwin'
REV='aac262c35d02cc71b2f6ef670bd65fd9f2bb2547'
TASKS=sorted(yaml.safe_load((SIM/'task_config/_eval_step_limit.yml').read_text()))
CAMERAS=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist']
INFO=json.loads((SRC/'meta/info.json').read_text())
PROMPT=next(ast.literal_eval(n.value) for n in ast.parse((OFF/'src/loopedwam/data/text.py').read_text()).body if isinstance(n,ast.Assign) and any(getattr(k,'id',None)=='DEFAULT_PROMPT' for k in n.targets))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def put(p,obj):
    tmp=p.with_name('.'+p.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as w:
        w.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        w.flush(); os.fsync(w.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def episode_path(e,video=None):
    k='video_path' if video else 'data_path'
    return SRC/INFO[k].format(episode_chunk=e//INFO['chunks_size'],episode_index=e,video_key=video)
def stratum(e):
    return TASKS[e//550]+'/'+('clean' if e%550<50 else 'randomized')
def main():
    assert len(TASKS)==50 and INFO['fps']==50 and INFO['codebase_version']=='v2.1'
    assert INFO['features']['action']['names']==INFO['features']['observation.state']['names']
    assert {p.read_text().splitlines()[0] for p in (SRC.parent/'.cache/huggingface/download').glob('*.metadata')}=={REV}
    assert sha(SRC.parent/'dataset_stats.json')=='7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095'
    index=OUT/'plans/index.json'
    signature=OUT/'plans/index.sha256.json'
    meta={name:sha(SRC/'meta'/name) for name in ('info.json','episodes.jsonl','tasks.jsonl')}
    metadata=dict(revision=REV,source=meta,template=PROMPT,tasks=TASKS,code=sha(__file__))
    if index.exists() and signature.exists():
        saved=json.loads(signature.read_text())
        if saved['metadata']!=metadata or saved['sha256']!=sha(index):
            raise RuntimeError('index or input signature changed')
        print('verified',index,saved['sha256'],flush=True)
        return
    lengths=[]
    for e,line in enumerate((SRC/'meta/episodes.jsonl').open()):
        row=json.loads(line)
        assert e==row['episode_index'] and row['length']>0
        lengths.append(row['length'])
    prompts=[]
    for i,line in enumerate((SRC/'meta/tasks.jsonl').open()):
        row=json.loads(line)
        assert i==row['task_index'] and row['task'].strip()
        prompts.append(PROMPT.format(task=row['task']))
    assert len(lengths)==INFO['total_episodes']==27500 and sum(lengths)==INFO['total_frames']==6075103
    assert len(prompts)==INFO['total_tasks']
    put(index,dict(lengths=lengths,strata=[stratum(e) for e in range(len(lengths))],prompts=prompts,revision=REV))
    put(signature,dict(metadata=metadata,sha256=sha(index)))
    print(index,len(lengths),sum(lengths),len(prompts),flush=True)
if __name__=='__main__':main()
