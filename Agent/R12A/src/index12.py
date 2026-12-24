"""Inventory first, split whole trajectories, then enumerate complete stride-8 anchors."""
from base12 import *
from collections import Counter,defaultdict
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch
from loopedwam.data.normalizer import load_normalizers
from loopedwam.data.text import DEFAULT_PROMPT, prompt_path, read_text
def parquet(name,rows):
    p=OUT/name
    tmp=scratch(p)
    table=pa.Table.from_pylist(rows)
    pq.write_table(table,tmp,compression='zstd')
    assert pq.read_table(tmp).equals(table)
    return finish(tmp,p)
def build():
    assert digest(STATS)==STAT_SHA
    assert [list(samples(n)) for n in [7,8,9]]==[[],[0],[0]]
    hist=read(R08/'checks/inputs.json')
    prompts=read(DATA/'prompts.json')
    checked=read(R08/'checks/cache_hashes.json')
    mapping={(x['suite'],x['language']):x for x in read(R11/'checks/eval_tasks.json')['tasks']}
    assert len(mapping)==len(prompts)==40
    assert digest(DATA/'windows.npz')==hist['windows_sha256']
    old=unpack(DATA/'windows.npz')
    sources={};summ={};tracks=[];bytask=defaultdict(list);lookup={};data={};bounds=defaultdict(int)
    offset=0
    for s in SUITES:
        p=asset(s);info=read(p/'meta/info.json')
        assert info['codebase_version']=='v3.0' and info['fps']==20
        assert info['splits']=={'train':f"0:{info['total_episodes']}"} and info['total_tasks']==10
        for k,v in hist['fields'].items():assert info['features'][k]['names']['motors']==v
        files=sorted((p/'data').glob('*/*.parquet'))
        for f in [p/'meta/info.json',p/'meta/tasks.parquet',*files,*sorted((p/'meta/episodes').glob('*/*.parquet'))]:
            sources[str(f.relative_to(RAW))]=digest(f)
        catalog={x['task_index']:x['__index_level_0__'] for x in pq.read_table(p/'meta/tasks.parquet').to_pylist()}
        assert len(catalog)==10
        ep=raw_eps(s)
        tab=pq.read_table(files,use_threads=False).combine_chunks()
        assert len(tab)==info['total_frames'] and len(ep)==info['total_episodes']
        def arr(k):return tab[k].to_numpy()
        def vec(k,d):
            a=tab[k].chunk(0).flatten().to_numpy().reshape(len(tab),d)
            assert a.dtype==np.float32 and np.isfinite(a).all()
            return a
        a=vec('action',7);st=vec('observation.state',8)
        assert np.array_equal(st,np.c_[vec('observation.states.ee_state',6),vec('observation.states.gripper_state',2)])
        assert np.array_equal(arr('index'),np.arange(len(tab))) and set(np.unique(a[:,6]))=={0,1}
        assert np.all(np.abs(a[:,:6])<=1)
        for name,val in [('actions',a),('states',st),('timestamps',arr('timestamp'))]:
            assert old[name][offset:offset+len(tab)].tobytes()==val.tobytes(),(s,name)
        data[s]=(a,st)
        end=0;ns=0
        for j,e in enumerate(ep):
            start=e['dataset_from_index'];n=e['length']
            assert e['episode_index']==j and end==start and e['dataset_to_index']==start+n
            end=start+n
            assert np.all(arr('episode_index')[start:end]==j)
            assert np.array_equal(arr('frame_index')[start:end],np.arange(n))
            assert np.max(abs(arr('timestamp')[start:end]-np.arange(n)/20))<1e-6
            task=int(arr('task_index')[start])
            assert np.all(arr('task_index')[start:end]==task) and e['tasks']==[catalog[task]],(s,j,e['tasks'],task)
            lang=catalog[task]
            r=mapping[s,lang];pid=int(r['prompt_id'])
            assert prompts[pid]==DEFAULT_PROMPT.format(task=lang)
            assert np.all(old['prompt_id'][offset+start:offset+end]==pid)
            k=['v3.0',p.name,s,lang,f'{p.name}/{j:06d}']
            identity=sha(a[start:end].tobytes()+st[start:end].tobytes())
            assert identity not in lookup,('duplicated trajectory',lookup.get(identity),k)
            lookup[identity]=k
            row=dict(episode_key=key(k),shard=p.name,suite=s,task_id=r['task'],task_index=task,instruction=lang,
                     episode=j,from_index=start,to_index=end,length=n,starts=(n+7)//8,complete=n//8,
                     excluded=int(n%8!=0),tail_actions=n%8,reason='incomplete_tail' if n%8 else '',
                     trajectory_sha256=identity,sort_sha256=sig([1201,*k]),prompt_id=pid,
                     data_chunk=e['data/chunk_index'],data_file=e['data/file_index'])
            for v in (0,1):
                vid,file,l,u=framepos(s,e,v)
                assert file.is_file() and bounds[vid]==l
                bounds[vid]=u
                row[f'video{v}']=vid;row[f'frame{v}']=l
            tracks.append(row);bytask[s,lang].append(row);ns+=n//8
        assert end==len(tab)
        summ[s]=dict(episodes=len(ep),frames=len(tab),windows=ns,data_files=len(files),tasks=catalog)
        offset+=len(tab)
    assert len(tracks)==len(lookup)==1712 and len(bytask)==40
    for rows in bytask.values():
        rows.sort(key=lambda r:(r['sort_sha256'],r['episode_key']))
        count=max(1,round(.1*len(rows)))
        for i,r in enumerate(rows):r['split']='dev' if i<count else 'train'
        for part in ('train','dev'):assert sum(r['complete'] for r in rows if r['split']==part)>0
    win=[];gt=[];states=[];vidcnt=Counter();assigned=Counter();batchplan={}
    for r in tracks:
        a,st=data[r['suite']]
        for t in samples(r['length']):
            keylist=json.loads(r['episode_key'])+[t]
            s=r['split'];pos=assigned[s];assigned[s]+=1
            i=r['from_index']+t
            assert i+8<=r['to_index']
            rec=dict(window_key=key(keylist),key_sha256=sig(keylist),row=len(win),episode_key=r['episode_key'],t=t,
                     split=s,batch=pos//4,slot=pos%4,suite=r['suite'],task_id=r['task_id'],prompt_id=r['prompt_id'],
                     episode=r['episode'],from_index=i,valid=8)
            for v in range(2):
                vid=r[f'video{v}'];rec[f'video{v}']=vid
                rec[f'view_row{v}']=vidcnt[vid];vidcnt[vid]+=1
                rec[f'frame{v}']=r[f'frame{v}']+t
            win.append(rec);gt.append(a[i:i+8]);states.append(st[i])
    assert len(set(x['key_sha256'] for x in win))==len(win)
    assert set(r['split'] for r in tracks)=={'train','dev'}
    fp={}
    for part in ('train','dev'):
        rows=[w['row'] for w in win if w['split']==part]
        batches=np.array(rows+[-1]*(-len(rows)%4),dtype=np.int64).reshape(-1,4)
        for w in win:
            if w['split']==part:assert batches[w['batch'],w['slot']]==w['row']
        batchplan[part]=batches
    keys=np.asarray([w['key_sha256'] for w in win],dtype='S64')
    gt=np.stack(gt);states=np.stack(states)
    norms=load_normalizers(STATS,'min/max')
    u=norms['action'].forward(torch.from_numpy(gt)).numpy()
    cmd=np.sign(1-2*gt[:,:,6]).astype('i1')
    assert np.array_equal(cmd,np.sign(1-2*norms['action'].backward(torch.from_numpy(u)).numpy()[:,:,6]))
    fp['plans/episodes.parquet']=parquet('plans/episodes.parquet',tracks)
    fp['plans/windows.parquet']=parquet('plans/windows.parquet',win)
    spec=dict(version='v3.0',seed=1201,order='sha256([1201,*episode_key]) ascending; Python round(0.1*n) ties to even, min 1',
              episode_fields=['version','shard','suite','instruction','shard/episode_index:06d'],window_suffix='t',
              split_unit='full trajectory, before anchors',dev_scope='Router only; foundation policy may have seen demonstrations',
              exceptions=[],counts=dict(assigned),duplicates=0,alias_check='ordered state+action FP32 bytes, non-overlapping index and video ranges',
              **{part:[r['episode_key'] for r in tracks if r['split']==part] for part in ('train','dev')})
    fp['plans/split.json']=save('plans/split.json',spec)
    fp['plans/batches.npz']=pack('plans/batches.npz',**batchplan)
    fp['plans/ground_truth.npz']=pack('plans/ground_truth.npz',key=keys,physical=gt,u=u,cmd=cmd)
    fp['plans/observation.npz']=pack('plans/observation.npz',key=keys,state=states,prompt=np.array([r['prompt_id'] for r in win]),
          **{col:np.array([w[col] for w in win]) for col in ('video0','video1','view_row0','view_row1')})
    text={}
    for i,prompt in enumerate(prompts):
        path=prompt_path(DATA/'text',prompt)
        ctx,mask=read_text(path)
        assert ctx.dtype==torch.bfloat16 and not ctx[~mask].any() and digest(path)==checked[str(path)]
        text[str(i)]=dict(prompt=prompt,path=str(path),sha256=checked[str(path)],valid_tokens=int(mask.sum()),mask=mask.tolist())
    fp['plans/text.json']=save('plans/text.json',text)
    vectors=[]
    for w in [win[0],win[-1],next(r for r in win if r['split']=='dev')]:
        k=json.loads(w['window_key']);seed=seed_for(w['window_key'])
        v=torch.randn(1,8,7,generator=torch.Generator().manual_seed(seed),dtype=torch.float32)
        vectors.append(dict(input=key(['R12A-v1/main',*k]),sha256=sig(['R12A-v1/main',*k]),seed=seed,
                            gaussian_fp32_sha256=sha(v.numpy().tobytes()),split_input=key([1201,*k[:-1]]),split_sha256=sig([1201,*k[:-1]])))
    fp['plans/key_vectors.json']=save('plans/key_vectors.json',dict(encoding='compact UTF-8 JSON arrays; ensure_ascii=False',vectors=vectors))
    idx=dict(files=fp,windows=len(win),frames=offset,episodes=len(tracks),counts=dict(assigned),
             trajectories={s:len(spec[s]) for s in assigned},batches={s:len(v) for s,v in batchplan.items()},
             excluded=sum(r['excluded'] for r in tracks),views=vidcnt,boundaries=bounds,source=sources,
             summaries=summ,stats_sha256=STAT_SHA,index_signature=sig([[a,h] for a,h in sorted(fp.items())]))
    save('plans/index.json',idx)
    put('plans/SHA256SUMS',''.join(f'{digest(name)}  {name}\n' for name in sorted([*fp,'plans/index.json'])).encode())
    print({k:idx[k] for k in ('counts','windows','frames','episodes','trajectories','batches','excluded','index_signature')})
    return idx
if __name__=='__main__':
    with lock('runtime/index.lock'):
        idx=build()
        status(stage='G0_DECODE',windows=idx['windows'],splits=idx['counts'],batches=idx['batches'],workers={'views':read('runtime/views.lock')})
