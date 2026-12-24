"""Validate closed-loop G4 smoke tests from native SQLite and physical-step logs."""
import csv,hashlib,json,sys,os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from vla_eval.results.export import export_eval
from loopskip.wam import eval_libero as ev
from bench_query import native,root
E=Path(os.environ['PARENT'])/'results/libero/baselines/loopedwam_e_ka4_n2'
OUT=root.parent.parent
def read(path): return json.loads(path.read_text())
def lines(path): return [json.loads(line) for line in path.read_text().splitlines()]
def persist(path,data):
    if path.exists():
        assert read(path)==data,path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
def digest(x):
    return hashlib.sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
def stats(rows,field):
    vals=np.array([r[field] for r in rows])
    return {k:round(float(val),4) for k,val in zip(('mean','p50','p95','sum'),
           (np.mean(vals),np.percentile(vals,50),np.percentile(vals,95),np.sum(vals)))}
def export_one(name):
    folder=root/name
    plan,path,items,rows,errors=native(folder)
    assert all(x['done'] for x in items) and len(rows)==len(items)==len(plan['jobs'])
    end=sorted(folder.glob('exit*.json'),key=lambda p:read(p)['end'])[-1]
    assert not any(read(end)['codes'])
    wall=read(end)['end']-plan['start']
    cached=folder/'QueueBenchmark_aggregate.json'
    if cached.exists() and not read(cached).get('partial') and not read(cached).get('num_errors'):
        body=read(cached)
    else:
        body,=export_eval(folder,plan['eval_id'])
    assert not body.get('partial') and not body['num_errors'] and body['num_episodes_total']==len(items)
    allplans=lines(folder/'plans.jsonl')
    batches=Counter([x['start'] for x in allplans])
    assert all(batches[x['start']]==x['batch'] for x in allplans)
    assert max(batches.values())<=plan['n']
    episode_summary={}
    allsteps=[]; allvalidplans=[]
    for idx,job in enumerate(plan['jobs']):
        suite,task=job['suite'],job['task_id']
        key=[suite,task,0]
        row=rows[idx]
        episodes=[t for t in body['tasks'] if t['task']==job['name']]
        [(episode,)]=[e['episodes'] for e in episodes]
        assert row['metrics']==episode['metrics']
        cap=ev.MAX_STEPS[suite]
        assert 0<row['steps']<=cap and (row['status']=='success' or row['steps']==cap)
        # Restarts append. Only the last complete episode that matches the native result is counted.
        steps=lines(folder/(job['name']+'.jsonl'))[-row['steps']:]
        plans=[
            x for x in allplans if x['key']==key][-((len(steps)+7)//8):]
        refs=lines(folder/row['jsonl_path'])
        assert len(steps)==len(refs)==row['steps']
        assert [x['i'] for x in steps]==list(range(len(steps)))
        assert [x['physical_step'] for x in plans]==list(range(0,len(steps),8))
        assert all(x['video_depth']==30 and x['action_gears']==[4,4] and x['total_action_blocks']==36 for x in plans)
        assert plans[0]['contact_delta']==0
        baseline=read(E/suite/f'task{task}.json')['episodes'][0]
        initial=row['metrics']['initial_state_sha256']
        assert initial==baseline['initial_state_sha256'] and all(x['initial']==initial for x in steps)
        assert digest([x['action'] for x in steps])==row['metrics']['action_sha256']
        for i,(a,b) in enumerate(zip(steps,refs)):
            assert a['i']==b['step'] and a['action']==b['action']==plans[i//8]['commands'][i%8]
            assert a['state']==b['state'] and a['done']==b['done']==(i==len(steps)-1 and row['status']=='success')
        for i,p in enumerate(plans):
            step=steps[8*i]
            assert step['start']<=p['start']<=p['end']<=step['recv']
            p['roundtrip_ms']=step['wait_ms']
            p['transport_residual_ms']=p['roundtrip_ms']-p['server_ms']-p['queue_ms']
            assert p['transport_residual_ms']>=0
            p['server_other_ms']=p['server_ms']-p['total_ms']
        allsteps.extend(steps); allvalidplans.extend(plans)
        fields=('roundtrip_ms','queue_ms','transport_residual_ms','server_ms','server_other_ms','total_ms',
                'vae_ms','video_prefill_ms','action_denoise_ms')
        episode_summary[suite]=dict(initial=initial,steps=len(steps),plans=len(plans),success=row['metrics']['success'],
                                    timing={f:stats(plans,f) for f in fields})
        provenance=dict(task_name=row['metrics']['task_name'],framework='vla-evaluation-harness',version=plan['harness'],
                        eval_id=plan['eval_id'],recording=str(path),mode='sync',envs_per_gpu=plan['n'],
                        max_batch_size=plan['n'],device='cpu',precision='fp32',fast_render=True)
        episodes=[dict(episode=0,seed=42,steps=len(steps),trace=plans,**row['metrics'])]
        args=SimpleNamespace(official=False,trials=1,seed=42,run_config=plan['run_config'])
        task_json=ev.task_statistics(SimpleNamespace(action_horizon=8,exec_prefix=8),suite,task,args,
                                    (row['metrics']['instruction'],episodes,provenance))
        assert ev.compatible_task(args,suite,task,task_json)
        persist(folder/'tasks'/suite/f'task{task:02d}.json',task_json)
    active=(max(r['end'] for r in allsteps)-min(r['start'] for r in allsteps))/1e9
    result=dict(name=name,version=plan['harness'],device='Xeon Gold 6330 FP32',gpu='none',gpu_count=0,threads=plan['threads'],
        shards=plan['n'],batch_cap=plan['n'],wait_ms=float(plan['cmd'][plan['cmd'].index('--batch-wait-ms')+1]),
        avg_batch=len(allplans)/len(batches),distribution=json.dumps(dict(Counter(batches.values())),sort_keys=True),
        valid=len(rows),success=sum(x['status']=='success' for x in rows.values()),wall_s=wall,episodes_h=len(rows)*3600/wall,
        active_s=active,active_episodes_h=len(rows)*3600/active,env_steps=len(allsteps),steps_s=len(allsteps)/wall,
        peak_gpu_MiB='NA',errors=len(errors),restarts=len(list(folder.glob('resume*.json'))),eval_id=plan['eval_id'])
    summary=dict(**result,episodes=episode_summary,timing={f:stats(allvalidplans,f) for f in fields})
    persist(folder/'verified.json',summary)
    return result
def overlap(name):
    folder=root/name
    data=read(folder/'verified.json')
    logs=[lines(folder/(suite+'_task00.jsonl'))[-v['steps']:] for suite,v in data['episodes'].items()]
    lo=max(log[0]['start'] for log in logs)
    hi=min(log[-1]['end'] for log in logs)
    calls={p['start']:p['batch'] for p in lines(folder/'plans.jsonl')}
    active=[n for start,n in calls.items() if lo<=start<=hi]
    return dict(overlap_s=max(0,hi-lo)/1e9,overlap_batches=json.dumps(dict(Counter(active)),sort_keys=True),
                overlap_mean=sum(active)/len(active) if active else 'NA',
                tail_batches=json.dumps(dict(Counter(n for start,n in calls.items() if start>hi)),sort_keys=True)
                if active else 'NA')

def pair(first,other):
    out={}
    for suite in ('libero_spatial','libero_10'):
        taskfile=Path('tasks')/suite/'task00.json'
        a,b=[read(root/k/taskfile)['episodes'][0] for k in (first,other)]
        assert a['initial_state_sha256']==b['initial_state_sha256']
        p,q=a['trace'],b['trace']
        stepsA,stepsB=[lines(root/k/(suite+'_task00.jsonl'))[-e['steps']:] for k,e in ((first,a),(other,b))]
        def first_delta(rows1,rows2,attr,step):
            for l,r in zip(rows1,rows2):
                if l[attr]!=r[attr]:
                    return {step:l[step],'maxdiff':float(np.max(np.abs(np.array(l[attr])-np.array(r[attr])))) if attr!='image' else None}
        result=dict(initial=a['initial_state_sha256'],steps=[a['steps'],b['steps']],success=[a['success'],b['success']],
                    first_image_diff=first_delta(p,q,'image','physical_step'),
                    first_contact_diff=first_delta(p,q,'contact_delta','physical_step'),
                    first_boundary_diff=first_delta(p,q,'physical_step','physical_step'),
                    first_gear_diff=first_delta(p,q,'action_gears','physical_step'),
                    first_batch_diff=first_delta(p,q,'batch','physical_step'),
                    first_gripper_diff=next((z['i'] for z,y in zip(stepsA,stepsB) if z['action'][-1]!=y['action'][-1]),None),
                    first_input_state_diff=first_delta(p,q,'states','physical_step'),
                    first_planned_chunk_diff=first_delta(p,q,'commands','physical_step'),
                    first_cmd_diff=first_delta(stepsA,stepsB,'action','i'),first_state_diff=first_delta(stepsA,stepsB,'state','i'))
        same=[]
        for l,r in zip(p,q):
            if l['image']==r['image'] and l['states']==r['states'] and l['contact_delta']==r['contact_delta']:
                same.append(dict(step=l['physical_step'],batches=[l['batch'],r['batch']],
                                max_cmd_diff=float(np.max(np.abs(np.subtract(l['commands'],r['commands']))))))
        result.update(same_inputs=same)
        for l,r in zip(p,q):
            if l['commands']!=r['commands']:
                result['first_changed_chunk']=dict(step=l['physical_step'],same_image=l['image']==r['image'],
                    same_input_state=l['states']==r['states'],same_contact=l['contact_delta']==r['contact_delta'],
                    batch=[l['batch'],r['batch']],same_gear=l['action_gears']==r['action_gears'],
                    hash_pair=[l['image'],r['image']],first_action=[l['commands'][0],r['commands'][0]])
                break
        out[suite]=result
    persist(root/f'{first}_vs_{other}.json',out)
    return out
def service_windows(names):
    """Match the same planning offsets across runs; inputs may differ after divergence."""
    reference=lines(root/'B2'/'plans.jsonl')
    paired={tuple(x['key']+[x['physical_step']]) for x in reference if x['batch']>1}
    first=min(x['start'] for x in reference if x['batch']>1)
    before={tuple(x['key']+[x['physical_step']]) for x in reference if x['start']<first}
    table={}
    for name in names:
        data=lines(root/name/'plans.jsonl')
        by_interval=dict(early=[],overlap=[],tail=[])
        for row in data:
            k=tuple(row['key']+[row['physical_step']])
            by_interval['early' if k in before else 'overlap' if k in paired else 'tail'].append(row)
        records={}
        for phase,rows in by_interval.items():
            calls={r['start']:r for r in rows}
            records[phase]=dict(queries=len(rows),calls=len(calls),
                server_seconds=sum(r['server_ms'] for r in calls.values())/1000,
                mean_server_ms_per_query=sum(r['server_ms'] for r in calls.values())/len(rows),
                queue_seconds=sum(r['queue_ms'] for r in rows)/1000)
        table[name]=records
    persist(root/'service_windows.json',table)

def main(names):
    rows=[export_one(name) for name in names]
    for row in rows:
        row['speedup']=row['episodes_h']/rows[0]['episodes_h']
        if len(names)>1:
            row.update(overlap(row['name']))
            folder=root/row['name']
            meta=read(folder/'launch.json')
            end=sorted(folder.glob('exit*.json'),key=lambda p:read(p)['end'])[-1]
            ended=read(end)['end']
            steps=[s for j in meta['jobs'] for s in lines(folder/(j['name']+'.jsonl'))]
            def utc(t):return datetime.fromtimestamp(t,tz=timezone.utc).isoformat(timespec='milliseconds')
            # Monotonic times are recorded in every environment process. Clock gap is derived
            # from the independently observed end-to-end wall and client-active window.
            row.update(start_utc=utc(meta['start']),model_ready_utc=utc(meta['ready']),end_utc=utc(ended),
                       until_server_ready_s=meta['ready']-meta['start'],
                       outside_active_s=row['wall_s']-row['active_s'],
                       median_batch1_model_ms=float(np.median([p['total_ms'] for p in lines(folder/'plans.jsonl') if p['batch']==1])))
            if 'B1warm' in names:
                row['speedup_vs_B1warm']=row['episodes_h']/rows[names.index('B1warm')]['episodes_h']
            assert row['env_steps']==len(steps) or row['restarts']
        print(json.dumps(row))
    for name in names[1:]:print(json.dumps(pair(names[0],name)))
    if 'B1warm' in names and 'B2' in names:pair('B1warm','B2')
    if names==['B1','B2','B1warm']:service_windows(names)
    dest=OUT/'harness_benchmark.csv' if names==['B1','B2','B1warm'] else root/('_'.join(names)+'.csv')
    if len(names)>1:
        # All repeat measurements must use disjoint wall intervals and independent databases.
        assert len({r['eval_id'] for r in rows})==len(rows)
        assert all(previous['end_utc']<=following['start_utc'] for previous,following in zip(rows,rows[1:]))
    if not dest.exists():
        with dest.open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    else:
        assert list(csv.DictReader(dest.open()))==[{k:str(v) for k,v in x.items()} for x in rows]
if __name__=='__main__':main(sys.argv[1:])
