from gr1_common import *
import ast,io,numpy as np

def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def template():
    unit=ast.parse((W/'src/loopedwam/data/text.py').read_text())
    return next(ast.literal_eval(x.value) for x in unit.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DEFAULT_PROMPT' for t in x.targets))

def build():
    form=template()
    lengths=[]; strata=[]; prompts=[]; ids={}; details=[]
    for task,folder in zip(cfg['GR1_TASKS'],FOLDERS):
        d=ROOT/folder/'meta'
        info=json.loads((d/'info.json').read_text())
        assert info['codebase_version'].startswith('v2.') and info['fps']==20 and info['total_episodes']==1000 and info['total_videos']==1000
        assert info['features']['observation.images.ego_view']['shape']==[256,256,3]
        tasks={int(x['task_index']):x['task'] for x in lines(d/'tasks.jsonl')}
        meta=sorted(lines(d/'episodes.jsonl'),key=lambda e:int(e['episode_index']))
        assert len(meta)==1000 and sum(x['length'] for x in meta)==info['total_frames']
        for i,r in enumerate(meta):
            assert i==int(r['episode_index']) and len(r['tasks'])==1 and int(r['length'])>=1
            text=r['tasks'][0]
            assert text and text in tasks.values()
            prompt=form.format(task=text)
            if prompt not in ids:ids[prompt]=len(prompts);prompts.append(prompt)
            lengths.append(int(r['length']))
            strata.append(task+'|tabletop')
            details.append([ids[prompt],next(k for k,v in tasks.items() if v==text)])
    assert len(lengths)==24000 and sum(lengths)==6020058
    data=dict(lengths=lengths,strata=strata,prompts=prompts,revision=REV)
    for dest,doc in [(BASE/'plans/episode_text.json',details),(BASE/'plans/index.json',data)]:
        if dest.exists() and json.loads(dest.read_text())!=doc:raise ValueError('index changed '+str(dest))
        dump(dest,doc)
    ids_file=BASE/'plans/prompt_id.npy'
    arr=np.repeat(np.asarray(details,dtype=np.int32)[:,0],lengths)
    if ids_file.exists():
        assert np.array_equal(arr,np.load(ids_file,allow_pickle=False))
    else:
        b=io.BytesIO()
        np.save(b,arr,allow_pickle=False)
        atomic(ids_file,b.getvalue())
    log(dict(tasks=len(FOLDERS),episodes=len(lengths),frames=sum(lengths),prompts=len(prompts),length_range=(min(lengths),max(lengths)),future_valid=sum(max(0,x-12) for x in lengths)))
if __name__=='__main__':build()
