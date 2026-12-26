"""Measure partition evidence without classifying or filtering individual demonstrations."""
from pathlib import Path
import collections,hashlib,json,re
import numpy as np
from domain_data import Dataset,CAMS,video_path,rgb
from twin_index import OUT,PROMPT,SRC,SIM,TASKS,REV,put,sha

def main():
    path=OUT/'checks/strata.json'
    dirs=SIM/'description/task_instruction'
    signature={str(p):sha(p) for p in [Path(__file__).resolve(),OUT/'checks/g0_data.json',OUT/'checks/g0_coordinates.json',
        OUT/'checks/videos.json',SRC.parent/'README.md',*(dirs/f'{name}.json' for name in TASKS)]}
    if path.exists():
        saved=json.loads(path.read_text())
        assert saved['signature']==signature and saved['passed']
        print('verified',path,sha(path));return
    ds=Dataset()
    sizes=json.loads((OUT/'checks/videos.json').read_text())['mode_evidence']
    patch=[[],[]];layers=[];matches=0;nprompts=0
    prefix=PROMPT.split('{task}')[0]
    for i,task in enumerate(TASKS):
        assert sizes[i]['task']==task
        seen=json.loads((dirs/f'{task}.json').read_text())['seen']
        patterns=[re.compile(''.join('.+?' if tok.startswith('{') else re.escape(tok) for tok in re.split(r'(\{[^}]+\})',s))) for s in seen]
        for m,(mode,offset,n) in enumerate([('clean',0,50),('randomized',50,500)]):
            first=i*550+offset;end=first+n;assert set(ds.strata[first:end])=={f'{task}/{mode}'}
            ids=np.unique(ds.prompt_id[ds.starts[first]:ds.starts[end-1]+ds.lengths[end-1]])
            ok=0
            for pid in ids:
                sentence=ds.prompts[int(pid)]
                assert sentence.startswith(prefix)
                instruction=sentence[len(prefix):]
                if any(p.fullmatch(instruction) for p in patterns):ok+=1
            matches+=ok;nprompts+=len(ids)
            examples=[]
            for e in [first,first+n//2,end-1]:
                head=rgb(video_path(e,CAMS[0]),[0],int(ds.lengths[e]))[0]
                roi=head[20:40,20:100];value=roi.mean((0,1)).tolist()
                patch[m].append(value)
                examples.append(dict(ep=e,patch_rgb=value,head_sha256=hashlib.sha256(head).hexdigest()))
            layers.append(dict(task=task,mode=mode,episodes=[first,end],unique_prompts=len(ids),seen_pattern_match=ok,first_heads=examples,
                bytes_per_frame_mean=sizes[i]['mean_bytes_head_frame'][m]))
        if i%10==0:print('strata',i,task,matches,nprompts,flush=True)
    stats=[dict(n=len(x),mean_rgb=np.mean(x,0).tolist(),std_rgb=np.std(x,0).tolist()) for x in patch]
    print('layer templates',matches,nprompts,stats)
    assert matches==nprompts and len(layers)==100
    assert all(x['mean_bytes_head_frame'][0]<x['mean_bytes_head_frame'][1] for x in sizes)
    release={}
    for p in sorted((SRC.parent/'.cache/huggingface/download').glob('*.metadata')):
        rev,etag=p.read_text().splitlines()[:2]
        assert rev==REV
        release[p.stem]=dict(revision=rev,etag=etag)
    assert set(release)=={'.gitattributes','README.md','dataset_stats.json',*(f'robotwin2.0.tar.gz.part-{i:02d}' for i in range(8))}
    for name in ('.gitattributes','README.md','dataset_stats.json'):
        raw=(SRC.parent/name).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+bytes([0])+raw).hexdigest()==release[name]['etag']
    put(path,dict(signature=signature,passed=True,release=release,source=str(SRC),assignment='inferred fixed 550-episode blocks in sorted RoboTwin task order; offsets 0..49 clean and 50..549 randomized; no explicit mode field',group_prompt_pairs=nprompts,seen_pattern_matches=matches,
                  first_head_patch='RGB[20:40,20:100] mean',mode_patch_stats=stats,layers=layers))
    print('verified',path,sha(path))
if __name__=='__main__':main()
