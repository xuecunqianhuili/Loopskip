"""Reconciled CSV views from native R02 records. Run inside env.sh."""
import os,sys,json,csv,time,hashlib,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from bench_records import native,export,read,lines,stats
R=Path(__file__).resolve().parent;D=R/'raw';B=D/'bench'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def write_csv(f,rows):
    if not rows:return
    temp=f.with_suffix('.tmp'+str(os.getpid()))
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with temp.open('x',newline='') as out:
        writer=csv.DictWriter(out,keys,lineterminator='\n')
        writer.writeheader()
        for row in rows:writer.writerow({k:compact(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
    temp.replace(f)
def diskmeta(g):
    for p in sorted((D/g).glob('*.npz')):
        with np.load(p) as z:yield json.loads(str(z['metadata'])),z['ix'].tolist()
def overall():
    runs=[]; routes=[]; tables=[]; eplog=[];offline={}
    split=read(R/'split.json')
    for g in ('pilot','train','dev','test'):
        if g=='test' and not (D/'stats/test.json').exists():continue
        if g in ('dev','train') and not (D/'stats/dev.json').exists():continue
        rows=list(diskmeta(g))
        if not rows:continue
        n=sum(len(v) for _,v in rows);wall=max(m['end'] for m,_ in rows)-min(m['begin'] for m,_ in rows)
        total=sum(m['total'] for m,_ in rows)
        offline[g]=dict(windows=n,compute_s=total,compute_hz=n/total,wall_incl_checks=wall,overall_hz=n/wall,
           pools_ms=stats([1000*m['times'][key] for m,_ in rows for key in ('pool0','pool1')]),pre_s=sum(m['pre'] for m,_ in rows),
           parity=rows[0][0]['parity'],traces=rows[0][0]['trace'])
        if g=='pilot':continue
        sc=read(D/'stats'/(g+'.json'))
        anchor={r['idx']:r for r in split[g]}
        for policy,m in sc['all']['scores'].items():
            runs.append(dict(kind='offline',group=g,policy=policy,n=n,wall_s=wall,compute_s=total,wall_windows_s=n/wall,seconds_definition='windows_s uses compute_s for all six paths. wall_s includes parity checks, excludes process startup',
                         mse=m['mse'],direction=m['direction'],windows_s=n/total,source=str(D/'stats'/(g+'.json'))))
        for meta,ix in rows:
            assert meta['trace']==offline[g]['traces'] and meta['identity']['implementation']==sha(R/'work/r02.py')
            for a in ix:
                for p,tr in meta['trace'].items():
                    slots=[[u[0] for u in step] for step in tr];blocks=[[u[1] for u in step] for step in tr]
                    routes.append(dict(kind='offline',group=g,policy=p,idx=a,task=anchor[a]['task'],suite=anchor[a]['suite'],ep=anchor[a]['ep'],frame=anchor[a]['frame'],
                           gears=[meta['plans'][p][1]]*2,video_depth=30,slots=slots,physical=blocks,
                           blocks=sum(map(len,tr)),selected=False,source='diagnostic full path incl shared prefix'))
    (D/'offline_rates.json').write_text(json.dumps(offline,indent=2))
    movement=defaultdict(list); epwait=defaultdict(list)
    hist=defaultdict(Counter)
    for root in sorted([p.parent for p in B.glob('*/plan.json')],key=lambda p:read(p/'plan.json')['start']):
        name=root.name
        plan,db,work,rows,errors=native(root)
        if not work:continue
        if not (root/'summary.json').exists() or read(root/'summary.json')['valid']!=len(rows) or '--recheck' in sys.argv:
            summary=export(root)
        else:summary=read(root/'summary.json')
        s=summary
        assert s['valid']+s['missing']==len(work)
        assert abs(s['valid']*3600/s['wall_s']-s['episodes_h'])<1.e-6
        kind='calibration' if name.startswith('cal') else 'development'
        tables.append(dict(group=kind,**{k:s[k] for k in ('name','version','gpu_count','threads','shards','batch','wait_ms','avg_batch',
             'distribution','observed_avg_batch','observed_distribution','valid','success','planned','missing','wall_s','episodes_h','active_s','active_episodes_h','env_steps','steps_s','requests',
             'calls','peak_gpu_MiB','errors','retries','restarts','quarantined','start','end','eval_id','source','export_dir')},device='Xeon Gold 6330 FP32',gpu_model=None))
        eps=lines(root/'episodes.jsonl')
        assert len(eps)==s['valid'] and sum(int(e['success']) for e in eps)==s['success']
        for e in eps:
            eplog.append(dict(group=kind,run=name,**e));p=e['policy']
            runs.append(dict(kind=kind,group=name,policy=p,n=1,wall_s=e['elapsed_sec'],seconds_definition='episode in concurrent service',suite=e['suite'],task=e['task'],init=e['init'],
                         initial_state_sha256=e['initial_state_sha256'],success=e['success'],steps=e['steps'],plans=e['plans'],blocks=e['action_blocks'],
                         planning_wait_s=e['wait_s'],eid=e['eid'],eval_id=e['eval_id'],source=e['task_json']))
            h=lines(Path(e['step_file'])); telemetry=lines(Path(e['plan_file']))
            w=0
            for a in telemetry:
                i=a['physical_step'];rt=h[i]['wait_ms'];w+=rt
                transport=rt-a['server_ms']-a['queue_ms']
                assert transport>=0 and i%8==0
                assert np.array_equal([s0['action'] for s0 in h[i:i+8]],a['commands'][:min(8,len(h)-i)])
                if i:
                    cd=np.linalg.norm(np.array(h[i-1]['state'][-2:])-np.array(h[i-2]['state'][-2:]))
                    assert abs(cd-a['contact_delta'])<2e-6,(cd,a['contact_delta'])
                else:assert a['contact_delta']==0
                slots=[x['slots'] for x in a['routes']]
                blocks=[[j if j<3 else j-18 if j>=27 else 3+(j-3)%6 for j in step] for step in slots]
                assert sum(map(len,slots))==a['total_action_blocks']
                routes.append(dict(kind=kind,group=name,policy=p,suite=e['suite'],task=e['task'],init=e['init'],eid=e['eid'],frame=i,
                             gears=a['action_gears'],video_depth=a['video_depth'],slots=slots,physical=blocks,blocks=a['total_action_blocks'],
                             selected=p.startswith('Joint'),video_gate_score=a.get('video_gate_score'),batch=a['batch'],call=a['call'],active=a['active'],
                             total_ms=a['total_ms'],router_ms=a['router_ms'],queue_ms=a['queue_ms'],server_ms=a['server_ms'],transport_residual_ms=transport,wait_ms=rt,
                             source=e['plan_file']))
                if kind=='development':
                    hist[p][(a['video_depth'],*a['action_gears'])]+=1
                    if a['batch']==1:
                        movement[p].append(dict(model_ms=a['total_ms'],router_ms=a['router_ms'],queue_ms=a['queue_ms'],server_ms=a['server_ms'],
                             transport_residual_ms=transport,roundtrip_ms=rt,model_less_router_ms=a['total_ms']-a['router_ms']))
            assert abs(w/1000-e['wait_s'])<1.e-6
            if kind=='development':epwait[p].append(e['wait_s'])
    latency={p:dict(n_B1=len(movement[p]),n_eps=len(epwait[p]),episode_wait_s=stats(epwait[p]),
                       B1={k:stats([v[k] for v in movement[p]]) for k in movement[p][0]} if movement[p] else {},
                       hist={str(k):v for k,v in hist[p].items()}) for p in epwait}
    (D/'planning.json').write_text(json.dumps(latency,indent=2))
    write_csv(R/'runs.csv',runs);write_csv(R/'routing.csv',routes)
    write_csv(R/'harness_benchmark.csv',tables);write_csv(D/'episodes.csv',eplog)
    if any(r['group']=='development' for r in tables):
        import pair_diagnostics
        pair_diagnostics.main()
    print('rows',len(runs),len(routes),len(tables),'valid',sum(r['valid'] for r in tables if r['group']=='development'))
if __name__=='__main__':overall()
