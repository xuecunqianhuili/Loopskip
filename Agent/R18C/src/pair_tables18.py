"""Full-cohort R18C outcome and paired trajectory analyses. Never runs a policy."""
import io,struct
from collections import defaultdict
from stats18 import *
HERE=D/'results'
def table(rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return stream.getvalue().encode()
def labels(u):return ' '.join(map(str,u))
def avg(v):return math.fsum(v)/len(v) if v else None
def ratio(a,b):return a/b if b else None
def statekey(r):
    return dict(suite=r['suite'],task_id=r['task_id'],init_state=r['episode'],stabilized_state_hash=r['initial_state_sha256'],wave=r['wave'],slot=r['slot'])
NAMES=['P90-B']+NAMES[1:]
def named(u):return ''.join(map(str,u)) or 'P90-B'
def paths(slots):
    assert len(slots)==5
    return {f'step{i+1}':labels(v) for i,v in enumerate(slots)}
def episode(r,rows,refs,deployment,requests,batches):
    seq=[];pro=[];n=r['requests']
    context=statekey(r)
    for j,t in enumerate(r['call_trace']):
        i=t['proposal'];accept=t['gate']>0
        assert 1<=i<=20 and math.isfinite(t['score']) and math.isfinite(t['gate']) and 0<=t['gap']<float('inf')
        assert t['accepted'] is accept and t['logical_calls']==90 and t['last_depth']==30
        name=named(t['U']);assert name==(NAMES[i] if accept else 'P90-B')
        seq.append(name);pro.append(NAMES[i])
        active=r['active_slots'][j];assert r['slot'] in active
        if r['slot']==min(active):
            masks=[named(rows[slot]['call_trace'][j]['U']) for slot in active]
            both=len(set(masks))>1
            sets=[set(rows[z]['call_trace'][j]['U']) for z in active]
            assert t['physical_calls']==90+len(set.union(*sets))-len(set.intersection(*sets))
            batches.append(dict(wave=r['wave'],replan=j,active_slots=labels(active),active=len(active),padding=4-len(active),
                masks=labels(masks),mixed=int(both),physical_calls=t['physical_calls'],logical_calls=90*len(active),batch_ms=r['batch_ms'][j],
                **paths(t['batch_slots']),gpu=r['physical']['gpu'],uuid=r['physical']['uuid']))
        actions=r['plans'][j];prefix=r['commands'][8*j:8*j+8]
        assert 1<=len(prefix)<=8 and actions[:len(prefix)]==prefix
        requests.append(dict(**context,replan=j,start_step=j*8,executed_steps=len(prefix),input_sha256=r['input_sha256'][j],
            proprio_sha256=r['proprio_sha256'][j],rgb_sha256=r['rgb_sha256'][j],noise_sha256=r['noise_sha256'],
            proposal_id=i,proposal=NAMES[i],score=t['score'],gap=t['gap'],gate=t['gate'],accepted=int(accept),
            U=name,**paths(t['steps_slots']),depths=labels(list(map(len,t['steps_slots']))),
            last_depth=t['last_depth'],logical_calls=t['logical_calls'],physical_calls_B4=t['physical_calls'],
            active=len(active),request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j],gpu_uuid=r['physical']['uuid'],
            plan_sha256=r['plan_sha256'][j],raw_plan_sha256=r['raw_plan_sha256'][j],normalized_sha256=r['normalized_sha256'][j],
            plan_8x7=pack(actions).decode(),executed_prefix=pack(prefix).decode(),
            signature_sha256=r['signature_sha256'],deployment_sha256=deployment,source='recordings/wave_%03d.json'%r['wave']))
    assert len(seq)==n
    opens=sum(a=='P90-B' and b!='P90-B' for a,b in zip(seq,seq[1:]))
    closes=sum(a!='P90-B' and b=='P90-B' for a,b in zip(seq,seq[1:]))
    changes=sum(a!=b and 'P90-B' not in (a,b) for a,b in zip(seq,seq[1:]))
    item=dict(**context,**{k:r[k] for k in ('episode','initial_state_sha256','success','terminal','steps','action_sha256','env_seed',
        'noise_seed','noise_sha256','first_frame_sha256','requests','episode_s','planning_s','wall_s')},
        input_sha256=r['input_sha256'][0],proprio_sha256=r['proprio_sha256'][0],gpu=r['physical']['gpu'],gpu_uuid=r['physical']['uuid'],
        route_sequence=labels(seq),proposals=labels(pro),splits=n-seq.count('P90-B'),full_last=n,
        opens=opens,closes=closes,switches=opens+closes+changes,adjacent=n-1,distinct_masks=len(set(seq)),
        nonempty_changes=changes,proposal_changes=sum(a!=b for a,b in zip(pro,pro[1:])),
        non123_proposals=sum(u!='123' for u in pro),non123_exec=sum(u not in ('123','P90-B') for u in seq),
        source='recordings/wave_%03d.json'%r['wave'],json_pointer='/rows/'+str(r['slot']),deployment_sha256=deployment,signature_sha256=r['signature_sha256'])
    for m,ref in refs.items():item[m+'_success']=int(ref['success'])
    return item
def aggregate(arr):
    successful=[r for r in arr if r['success']]
    each=[r['episode_s'] for r in arr];num=len(each)
    totals={k:sum(r[k] for r in arr) for k in ('requests','steps','splits','full_last','opens','closes','switches','adjacent','nonempty_changes','proposal_changes','non123_proposals','non123_exec')}
    n=totals['requests'];assert n==totals['full_last']
    used=Counter(v for r in arr for v in r['route_sequence'].split())
    most=' '.join(k+'='+str(used[k]) for k in sorted(used,key=lambda k:(-used[k],k))[:5])
    return dict(n=num,success=len(successful),success_rate=len(successful)/num,failures=num-len(successful),timeouts=sum(r['terminal']=='timeout' for r in arr),
        mean_s=avg(each),p95_s=float(np.percentile(each,95)),success_mean_s=avg([r['episode_s'] for r in successful]),
        **totals,planning_s=math.fsum(r['planning_s'] for r in arr),mean_planning_s=avg([r['planning_s'] for r in arr]),
        mean_control_steps=totals['steps']/num,mean_requests=n/num,split_fraction=totals['splits']/n,
        non123_fraction=totals['non123_exec']/n,non123_given_split=ratio(totals['non123_exec'],totals['splits']),
        non123_episodes=sum(r['non123_exec']>0 for r in arr),full_fraction=totals['full_last']/n,
        switch_rate=ratio(totals['switches'],totals['adjacent']),gate_changes=totals['opens']+totals['closes'],
        gate_rate=ratio(totals['opens']+totals['closes'],totals['adjacent']),common_masks=most,distinct_masks=len(used))
def score(r,model):return int(r['success']) if model=='R18C' else r[model+'_success']
def outcomes(a,b,rows):
    c=Counter((score(r,a),score(r,b)) for r in rows)
    x,y=c[1,0],c[0,1]
    return dict(n=len(rows),W=x,L=y,net=x-y,common_success=c[1,1],common_failure=c[0,0])
def paired(a,b,scope,rows):
    v=outcomes(a,b,rows);n=v['n'];w,l=v['W'],v['L']
    assert n==(2000 if scope=='all' else 500)
    d=defaultdict(dict)
    for r in rows:d[r['suite'],r['task_id']][r['episode']]=score(r,a)-score(r,b)
    assert n==50*len(d)
    rng=np.random.default_rng(42);boots=np.zeros(20000,dtype=np.int64)
    for _,task in sorted(d.items()):
        delta=np.asarray([task[i] for i in range(50)],dtype=np.int8)
        boots+=delta[rng.integers(0,50,size=(20000,50))].sum(axis=1)
    low,high=np.quantile(boots*100/n,[.025,.975])
    p=min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    left=sum(score(r,a) for r in rows);right=sum(score(r,b) for r in rows)
    assert w-l==left-right
    return dict(left=a,right=b,scope=scope,**v,left_success=left,right_success=right,pp=(w-l)*100/n,low95_pp=float(low),high95_pp=float(high),p_exact=p)
def build(readonly=False):
    proof=read(D/'checks/waves_audit.json');eval_spec=read(D/'plans/eval.json')
    assert proof['status']=='PASS' and proof['episodes']==2000 and not proof['smoke'] and proof['violations']==0 and proof['signature']==eval_spec
    assert eval_spec['case']=='R18C-N5-90' and eval_spec['router_sha256']==WEIGHTS
    assert not eval_spec['smoke'] and eval_spec['signature_sha256']==canon({k:v for k,v in eval_spec.items() if k!='signature_sha256'})
    meta,waves=metadata();assert read(D/'plans/waves.json')==waves
    history_check=read(D/'checks/history18.json')
    assert history_check['status']=='PASS' and history_check['index_sha256']==digest(D/'review/history18.json')
    assert history_check['archive_R17']==digest(R/'DONE') and history_check['archive_R18A']==digest(A/'DONE')
    hist={m:{key(r):r for r in arr} for m,arr in read(D/'review/history18.json').items()}
    assert set(hist)==set(REF) and all(len(t)==2000 for t in hist.values())
    deployment=digest(D/'plans/deployment.json')
    episodes=[];req=[];batches=[];seen=set();detail=[]
    for w,b in enumerate(waves['protocol']['waves']):
        path=D/'recordings'/f'wave_{w:03d}.json'
        raw=path.read_bytes();assert sha(raw)==proof['per_wave_sha256'][path.name]
        record=json.loads(raw)
        assert record['execution']['stage']=='formal' and record['execution']['signature']==eval_spec

        for row,slot in zip(record['rows'],b['slots'],strict=True):
            live=compact(row,slot,w,eval_spec);k=key(live);assert k not in seen;seen.add(k)
            refs={m:t[k] for m,t in hist.items()}
            for m,r in refs.items():
                assert all(live[c]==r[c] for c in SHARED+([] if m=='F150' else OBS)),(k,m)
                left,right='R18C',m
                x,y=live,r
                detail.append(dict(**statekey(row),left=left,right=right,left_success=int(x['success']),right_success=int(y['success']),
                    difference=int(x['success'])-int(y['success']),left_episode_s=x['episode_s'],right_episode_s=y['episode_s'],
                    first_frame_sha256=live['first_frame_sha256'],noise_sha256=live['noise_sha256'],input_verified=int(m!='F150'),proprio_verified=int(m!='F150')))
            episodes.append(episode(row,record['rows'],refs,deployment,req,batches))
    assert len(episodes)==2000 and all(set(t)==seen for t in hist.values())
    assert len(req)==proof['requests'] and len(batches)==proof['batches']
    assert sum(x['physical_calls'] for x in batches)==proof['physical_calls']
    assert len(req)*90==proof['logical_calls']==sum(x['logical_calls'] for x in batches)
    assert sum(x['padding'] for x in batches)==proof['padding']
    tasks=[];by_suite={};scores=[]
    with (R/'results/per_task_time.csv').open(newline='') as f:
        instr={(z['suite'],int(z['task_id'])):z['instruction'] for z in csv.DictReader(f)}
    assert set(instr)==set(itertools.product(S,range(10)))
    for suite in S:
        subset=[r for r in episodes if r['suite']==suite]
        assert len(subset)==500
        by_suite[suite]=aggregate(subset)
        for task in range(10):
            arr=[r for r in subset if r['task_id']==task]
            assert sorted(z['episode'] for z in arr)==list(range(50))
            tasks.append(dict(suite=suite,task_id=task,instruction=instr[suite,task],**aggregate(arr)))
    for model in ['F150','P90-B','BS5-90','R18C','F60','P42','BS2-42','R17']:
        counts={s:sum(score(r,model) for r in episodes if r['suite']==s) for s in S}
        scores.append(dict(method=model,total=sum(counts.values()),**counts))
    pairs=[]
    for case in ['F150','BS5-90','P90-B']:
        for scope in ('all','Long'):
            arr=episodes if scope=='all' else [r for r in episodes if r['suite']=='libero_10']
            pairs.append(paired('R18C',case,scope,arr))
    total=aggregate(episodes)
    assert all(total[k]==proof[k] for k in ('success','requests','steps','full_last','switches','nonempty_changes','non123_exec','opens','closes'))
    mixed=sum(b['mixed'] for b in batches);assert proof['mixed_batches']==mixed
    proposals=[]
    for i,name in enumerate(NAMES):
        sub=[r for r in req if r['proposal_id']==i]
        sel=[r for r in req if r['U']==name]
        assert len(sel)==proof['mask_counts'][name] and (not i or len(sub)==proof['proposal_counts'][name])
        proposals.append(dict(mask=name,mask_id=i,proposed=len(sub),proposal_rate=len(sub)/len(req),
            accepted=sum(r['accepted'] for r in sub),executed=len(sel),execution_rate=len(sel)/len(req),
            episodes=len({(r['wave'],r['slot']) for r in sel}),tasks=len({(r['suite'],r['task_id']) for r in sel})))
    summary=dict(**total,episodes=len(episodes),suite_success={k:v['success'] for k,v in by_suite.items()},by_suite=by_suite,
        scores=scores,paired=pairs,routing=proposals,
        batches=len(batches),mixed_batches=mixed,mixed_fraction=mixed/len(batches),logical_calls=proof['logical_calls'],
        physical_calls=proof['physical_calls'],mean_physical=proof['physical_calls']/len(batches),padding=proof['padding'],
        padding_fraction=proof['padding']/(4*len(batches)),violations=proof['violations'],deployment_sha256=deployment,
        signature_sha256=eval_spec['signature_sha256'],bootstrap=dict(seed=42,replicates=20000,method='paired within task, 50 initial states per task'),
        missing={'F150':['input_sha256','proprio_sha256']},index_convention='zero-based slot, episode and request. step1 through step5 contain original K/V slots. Empty mask is P90-B.')
    for name,arr in [('episodes',episodes),('requests',req),('batches',batches),('per_task_time',tasks),
                     ('paired',pairs),('pairs_by_episode',detail),('routing',proposals),
                     ('suite_scores',scores),('by_suite',[dict(suite=k,**x) for k,x in by_suite.items()])]:
        save(HERE/(name+'.csv'),table(arr),readonly)
    save(HERE/'summary.json',summary,readonly)
    print('R18C tables PASS',summary['success'],pairs[0],flush=True)
