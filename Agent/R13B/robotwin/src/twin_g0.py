"""G0. Inspect training episodes only. No simulated evaluation episodes."""
import ast,collections,hashlib,json,os,re,time
from pathlib import Path
import numpy as np, av, pyarrow.parquet as pq
from PIL import Image
from twin_index import OUT,OFF,SIM,SRC,PROMPT,REV,INFO,TASKS,put,sha,episode_path
from domain_data import Dataset,CAMS,rgb

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def snap(a):
    return dict(dtype=str(a.dtype),shape=list(a.shape),lo=float(a.min()),hi=float(a.max()),sha256=digest(a))
def ref_regions(input_rgb):
    def resize(a,size):return np.asarray(Image.fromarray(a.astype(np.uint8),mode='RGB').resize(size,resample=Image.BILINEAR),dtype=np.uint8)
    return [resize(input_rgb[0],(320,256)),resize(input_rgb[1],(160,128)),resize(input_rgb[2],(160,128))]
def verify_regions(image,views):
    assert image.dtype==np.uint8 and image.shape==(384,320,3)
    regions=(image[:256],image[256:,:160],image[256:,160:])
    for a,b in zip(regions,ref_regions(views)):assert a.tobytes()==b.tobytes()
    return [digest(v) for v in regions]
def get_refs(ep,want,n):
    refs={}
    for k in CAMS:
        path=episode_path(ep,k)
        with av.open(str(path)) as c:
            s=c.streams.video[0];s.codec_context.thread_count=1
            assert s.codec_context.name in ('av1','libdav1d') and s.time_base*12800==1 and s.average_rate==50
            packets=[p.pts for p in c.demux(s) if p.size]
            assert packets==list(range(0,n*256,256))
        refs[k]=rgb(path,want,n)
    return {t:[refs[k][t] for k in CAMS] for t in want}
def template_check(task,text):
    path=SIM/'description/task_instruction'/f'{task}.json'
    rows=json.loads(path.read_text())['seen']
    for sent in rows:
        pat=''.join('.+?' if tok.startswith('{') else re.escape(tok) for tok in re.split(r'(\{[^}]+\})',sent))
        if re.fullmatch(pat,text):return True
    return False
def sample(data,e,t,item,views,where):
    row=dict(ep=e,t=t,length=int(data.lengths[e]),stratum=data.strata[e],prompt_id=item['prompt_id'],prompt=data.prompts[item['prompt_id']],
             future_t=t+24 if item['future'] is not None else None,valid_actions=min(int(data.lengths[e])-t,32),
             arrays={k:snap(v) for k,v in item.items() if isinstance(v,np.ndarray)})
    payload={k:v for k,v in item.items() if isinstance(v,np.ndarray)}
    payload.update({k:v for k,v in zip(CAMS,views)})
    path=OUT/'checks'/('g0_'+where+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as a:
            assert set(a.files)==set(payload) and all(a[k].tobytes()==v.tobytes() for k,v in payload.items())
    else:
        with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**payload)
        path.with_suffix('.tmp').replace(path)
    row['path']=str(path.relative_to(OUT));row['npz_sha256']=sha(path)
    return row
def cell(data,i):
    task=TASKS[i//2];start=(i//2)*550+(50 if i%2 else 0); count=500 if i%2 else 50
    group=data.strata[start]
    assert set(data.strata[start:start+count])=={group}
    results=[];examples=[]
    for e in (start,start+count//2,start+count-1):
        n=int(data.lengths[e]); base=int(data.starts[e])
        anchors=[0,n//2,n-25,n-24,n-1]
        rows=data.read_many([(e,t) for t in anchors])
        table=pq.ParquetFile(episode_path(e)).read(use_threads=False)
        act=np.stack(table['action'].to_numpy());st=np.stack(table['observation.state'].to_numpy())
        ts=table['timestamp'].to_numpy(); ids=table['task_index'].to_numpy()
        views=get_refs(e,set(anchors)|{t+24 for t in anchors if t+24<n},n)
        for t,item in zip(anchors,rows):
            idx=base+t; pid=item['prompt_id'];assert pid==ids[t]
            assert data.prompts[pid].startswith(PROMPT.split('{task}')[0])
            instruction=data.prompts[pid][len(PROMPT.split('{task}')[0]):]
            assert int(round(ts[t]*50))==t and item['state'].dtype==np.float32 and item['state'].tobytes()==st[t].tobytes()
            cmd=act[t:t+32]
            assert item['action'].dtype==np.float32 and item['action'].shape==(32,14)
            assert item['action'][:len(cmd)].tobytes()==cmd.tobytes()
            assert np.all(item['action'][len(cmd):]==act[-1])
            assert ((item['future'] is None)==(t+24>=n))
            slots=verify_regions(item['image'],views[t])
            future=None
            if t+24<n:
                assert int(round(ts[t+24]*50))==t+24
                assert np.array_equal(st[t+24],item['action'][23])
                future=verify_regions(item['future'],views[t+24])
            results.append(dict(ep=e,t=t,index=idx,clock_s=float(ts[t]),future_t=t+24 if t+24<n else None,
                                command_valid=len(cmd),prompt=pid,template_match=template_check(task,instruction),
                                rgb=slots,future_rgb=future,state=digest(item['state']),action=digest(item['action'])))
            if (i,e,t) in [(0,0,0),(1,50,n//2),(1,50,n-1)]:
                examples.append(sample(data,e,t,item,views[t],('tail' if t==n-1 else group.split('/')[-1])))
    return dict(task=task,stratum=group,episodes=count,windows=int(sum(data.lengths[start:start+count])),
                valid_futures=int(sum(data.lengths[start:start+count]-24)),tested=results,examples=examples)
def contrast(examples):
    import torch
    torch.set_num_threads(1)
    from torchvision.transforms.functional import resize
    src=OFF/'scripts/precompute_latents.py'
    fn=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='robotwin_frames')
    ns={'torch':torch,'resize':resize}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),ns)
    for row in examples:
        with np.load(OUT/row['path'],allow_pickle=False) as a:
            v=[torch.from_numpy(a[k]).permute(2,0,1).unsqueeze(0) for k in CAMS]
            train=ns['robotwin_frames'](v)[0]
            dep=torch.from_numpy(a['image']).permute(2,0,1).to(torch.bfloat16)*(2.0/255.0)-1.0
            delta=(train.float()-dep.float()).abs()
            row['preprocessing']=dict(training_bf16_sha256=digest(train.contiguous().view(torch.uint8).numpy()),
                deployment_formula_cpu_bf16_sha256=digest(dep.contiguous().view(torch.uint8).numpy()),different=int((delta!=0).sum()),
                elements=int(delta.numel()),mean_abs=float(delta.mean()),max_abs=float(delta.max()))
def main():
    data=Dataset(); start=time.monotonic(); rows=[]; examples=[]
    signature={str(p.relative_to(OUT)):sha(p) for p in [Path(__file__).resolve(),OUT/'src/domain_data.py',OUT/'plans/index.sha256.json',OUT/'checks/rows.json']}
    for i in range(100):
        p=OUT/f'checks/g0_cells/{i:03d}.json';p.parent.mkdir(exist_ok=True)
        if p.exists():
            row=json.loads(p.read_text())
            assert row['signature']==signature
        else:
            row=cell(data,i);row['signature']=signature
            put(p,row)
        rows.append(row);examples.extend(row['examples'])
        if i%5==0:print(i,row['stratum'],round(time.monotonic()-start,2),flush=True)
    assert len(examples)==3
    contrast(examples)
    nr=sum(len(r['tested']) for r in rows)
    templates={r['stratum']:sum(int(c['template_match']) for c in r['tested']) for r in rows}
    print('template matches',templates,flush=True)
    assert all(templates.values()),templates
    assert len(rows)==100 and nr==1500
    checks=json.loads((OUT/'checks/rows.json').read_text())
    assert checks['mismatches']==0 and checks['frames']==len(data)
    videos=json.loads((OUT/'checks/videos.json').read_text())
    assert videos['videos']==82500 and videos['logical_frames']==3*len(data)
    ans=dict(passed=True,revision=REV,locked=signature,video_check=sha(OUT/'checks/videos.json'),metadata=json.loads((OUT/'plans/index.sha256.json').read_text()),
       episodes=len(data.lengths),windows=len(data),H=32,E=24,dim=14,valid_future=sum(r['valid_futures'] for r in rows),
       invalid_future=24*len(data.lengths),strata=100,checked_windows=nr,checked_episodes=300,checked_streams=900,
       valid_checks=sum(c['future_t'] is not None for r in rows for c in r['tested']),template_matches=templates,examples=examples,
       details_sha256=hashlib.sha256(''.join(sha(OUT/f'checks/g0_cells/{i:03d}.json') for i in range(100)).encode()).hexdigest())
    put(OUT/'checks/g0_data.json',ans)
    print('G0 passed',len(rows),nr,ans['valid_future'],flush=True)
if __name__=='__main__':main()
