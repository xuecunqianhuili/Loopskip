"""Full-cohort R18B outcome and paired trajectory analyses. Never runs a policy."""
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
def first_difference(a,b):
    return next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
def first(s):return next((i for i,b in enumerate(s) if b),None)
def statekey(r):
    return dict(suite=r['suite'],task_id=r['task_id'],init_state=r['episode'],stabilized_state_hash=r['initial_state_sha256'],wave=r['wave'],slot=r['slot'])
def head(t):
    return struct.pack('<Ifff?',t['proposal'],t['score'],t['gap'],t['gate'],t['accepted'])
def compare(old,r,routes):
    # A length mismatch is recorded separately. A missing action after a stop
    # is not a new, observed action and must not create a fictitious divergence.
    a=old['call_trace'];b=r['call_trace'];u=[named(t['U']) for t in a]
    cut=first(v not in ('P42','123') for v in u)
    q=first_difference(u,routes)
    masks=[named(t['r17_same_input']) for t in b]
    issue=first(t['overridden'] for t in b)
    changed={s:first_difference(old[s+'_sha256'],r[s+'_sha256']) for s in ('plan','normalized','raw_plan','input','proprio','rgb')}
    before=old['requests'] if cut is None else cut+1
    def commands(z):return np.asarray(z['commands'],'<f4').view('<u4').tolist()
    first_cmd=first_difference(commands(old),commands(r))
    context=statekey(r)
    wrong=[]
    if not (q==issue==cut):wrong.append('first mask')
    if r['requests']<before:wrong.append('short prefix')
    for s in ('input','proprio','rgb'):
        if changed[s] is not None and changed[s]<before:wrong.append(s)
    for s in ('plan','normalized','raw_plan'):
        if changed[s] is not None and (cut is None or changed[s]<cut):wrong.append(s)
    if first_cmd is not None and (cut is None or first_cmd<8*cut):wrong.append('executed command')
    if any(head(x)!=head(y) for x,y in zip(a[:before],b[:before])):wrong.append('proposal or gate')
    if u[:before]!=masks[:before]:wrong.append('R17 same-input decision')
    if cut is not None:
        if len(b)<=cut or not b[cut]['accepted'] or routes[cut]!='123' or b[cut]['proposal']==1:wrong.append('intervention')
    else:
        if u!=routes or any(r[k]!=old[k] for k in ('steps','terminal','success','action_sha256','requests')):wrong.append('unexposed trajectory')
    return dict(**context,R17=int(old['success']),R18B=int(r['success']),net_R17_minus_R18B=int(old['success'])-int(r['success']),
        intervention=int(cut is not None),R17_pure_P42=int(set(u)=={'P42'}),first_R17_non123=cut,first_override=issue,first_mask_difference=q,
        first_action_difference=changed['plan'],first_command_step_difference=first_cmd,first_input_difference=changed['input'],
        first_raw_plan_difference=changed['raw_plan'],first_normalized_difference=changed['normalized'],
        first_rgb_difference=changed['rgb'],first_proprio_difference=changed['proprio'],
        R17_U_at_t=u[cut] if cut is not None else None,R18B_U_at_t=routes[cut] if cut is not None and len(b)>cut else None,
        prefix_heads_checked=before,pre_intervention_commands=old['steps'] if cut is None else cut*8,
        common_requests=min(len(a),len(b)),R17_requests=len(a),R18B_requests=len(b),R17_steps=old['steps'],R18B_steps=r['steps'],
        R17_action_sha256=old['action_sha256'],R18B_action_sha256=r['action_sha256'],
        R17_source='../R17/recordings/wave_%03d.json'%r['wave'],R18B_source='recordings/wave_%03d.json'%r['wave'],
        anomaly='|'.join(wrong))
def episode(r,rows,old,refs,deployment,requests,batches):
    seq=[];pro=[];n=r['requests'];overrides=0
    context=statekey(r)
    for j,t in enumerate(r['call_trace']):
        i=t['proposal'];accept=t['gate']>0
        assert 1<=i<=20 and math.isfinite(t['score']) and math.isfinite(t['gate']) and 0<=t['gap']<float('inf')
        assert t['accepted'] is accept and t['overridden'] is (accept and i!=1)
        assert named(t['r17_same_input'])==(NAMES[i] if accept else 'P42')
        name=named(t['U']);assert name==('123' if accept else 'P42')
        seq.append(name);pro.append(NAMES[i]);overrides+=int(t['overridden'])
        active=r['active_slots'][j];assert r['slot'] in active
        if r['slot']==min(active):
            masks=[named(rows[slot]['call_trace'][j]['U']) for slot in active]
            both=len(set(masks))>1
            assert t['physical_calls']==42+3*both
            batches.append(dict(wave=r['wave'],replan=j,active_slots=labels(active),active=len(active),padding=4-len(active),
                masks=labels(masks),mixed=int(both),physical_calls=t['physical_calls'],logical_calls=42*len(active),batch_ms=r['batch_ms'][j],
                step1=labels(t['batch_slots'][0]),step2=labels(t['batch_slots'][1]),gpu=r['physical']['gpu'],uuid=r['physical']['uuid']))
        actions=r['plans'][j];prefix=r['commands'][8*j:8*j+8]
        assert 1<=len(prefix)<=8 and actions[:len(prefix)]==prefix
        requests.append(dict(**context,replan=j,start_step=j*8,executed_steps=len(prefix),input_sha256=r['input_sha256'][j],
            proprio_sha256=r['proprio_sha256'][j],rgb_sha256=r['rgb_sha256'][j],noise_sha256=r['noise_sha256'],
            proposal_id=i,proposal=NAMES[i],score=t['score'],gap=t['gap'],gate=t['gate'],accepted=int(accept),
            r17_same_input=named(t['r17_same_input']),overridden=int(t['overridden']),U=name,
            step1=labels(t['steps_slots'][0]),step2=labels(t['steps_slots'][1]),first_depth=len(t['steps_slots'][0]),
            last_depth=t['last_depth'],logical_calls=t['logical_calls'],physical_calls_B4=t['physical_calls'],
            active=len(active),request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j],gpu_uuid=r['physical']['uuid'],
            plan_sha256=r['plan_sha256'][j],raw_plan_sha256=r['raw_plan_sha256'][j],normalized_sha256=r['normalized_sha256'][j],
            plan_8x7=pack(actions).decode(),executed_prefix=pack(prefix).decode(),
            signature_sha256=r['signature_sha256'],deployment_sha256=deployment,source='recordings/wave_%03d.json'%r['wave']))
    assert len(seq)==n
    opens=sum(a=='P42' and b!='P42' for a,b in zip(seq,seq[1:]))
    closes=sum(a!='P42' and b=='P42' for a,b in zip(seq,seq[1:]))
    prefix_check=compare(old,r,seq)
    item=dict(**context,**{k:r[k] for k in ('episode','initial_state_sha256','success','terminal','steps','action_sha256','env_seed',
        'noise_seed','noise_sha256','first_frame_sha256','requests','episode_s','planning_s','wall_s')},
        input_sha256=r['input_sha256'][0],proprio_sha256=r['proprio_sha256'][0],gpu=r['physical']['gpu'],gpu_uuid=r['physical']['uuid'],
        route_sequence=labels(seq),proposals=labels(pro),split_last=seq.count('123'),full_last=seq.count('P42'),
        opens=opens,closes=closes,switches=opens+closes,adjacent=n-1,distinct_masks=len(set(seq)),
        nonempty_changes=sum(a!=b and 'P42' not in (a,b) for a,b in zip(seq,seq[1:])),
        proposal_changes=sum(a!=b for a,b in zip(pro,pro[1:])),
        non123_proposals=sum(u!='123' for u in pro),overrides=overrides,source='recordings/wave_%03d.json'%r['wave'],
        json_pointer='/rows/'+str(r['slot']),deployment_sha256=deployment,signature_sha256=r['signature_sha256'])
    for m,ref in refs.items():item[m+'_success']=int(ref['success'])
    item.update(R17_episode_s=old['episode_s'],static_group=str(item['P42_success'])+str(item['BS2-42_success']))
    return item,prefix_check
def aggregate(arr):
    successful=[r for r in arr if r['success']]
    each=[r['episode_s'] for r in arr];num=len(each)
    common=[r for r in successful if r['R17_success']]
    new_s=avg([r['episode_s'] for r in common]);old_s=avg([r['R17_episode_s'] for r in common])
    totals={k:sum(r[k] for r in arr) for k in ('requests','steps','split_last','full_last','opens','closes','switches','adjacent','nonempty_changes','proposal_changes','non123_proposals','overrides')}
    n=totals['requests'];assert n==totals['split_last']+totals['full_last'] and totals['nonempty_changes']==0
    return dict(n=num,success=len(successful),success_rate=len(successful)/num,failures=num-len(successful),timeouts=sum(r['terminal']=='timeout' for r in arr),
        mean_s=avg(each),p95_s=float(np.percentile(each,95)),success_mean_s=avg([r['episode_s'] for r in successful]),
        **totals,planning_s=math.fsum(r['planning_s'] for r in arr),mean_planning_s=avg([r['planning_s'] for r in arr]),
        control_steps=totals['steps'],mean_control_steps=totals['steps']/num,mean_requests=n/num,split_fraction=totals['split_last']/n,
        accept_rate=totals['split_last']/n,full_fraction=totals['full_last']/n,switch_rate=ratio(totals['switches'],totals['adjacent']),
        non123_episodes=sum(r['non123_proposals']>0 for r in arr),override_episodes=sum(r['overrides']>0 for r in arr),
        distinct_masks=int(totals['full_last']>0)+int(totals['split_last']>0),
        R17_success=sum(r['R17_success'] for r in arr),R17_common_success=len(common),R17_common_s=old_s,R18B_common_s=new_s,
        common_delta_R17_minus_R18B_s=old_s-new_s if common else None)
def score(r,model):return int(r['success']) if model=='R18B' else r[model+'_success']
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
    assert eval_spec['case']=='R18B' and eval_spec['router_sha256']==WEIGHTS
    assert not eval_spec['smoke'] and eval_spec['signature_sha256']==canon({k:v for k,v in eval_spec.items() if k!='signature_sha256'})
    meta,waves=metadata();assert read(D/'plans/waves.json')==waves
    history_check=read(D/'checks/history18.json')
    assert history_check['status']=='PASS' and history_check['index_sha256']==digest(D/'review/history18.json')
    assert history_check['archive_R17']==digest(R/'DONE') and history_check['archive_R18A']==digest(A/'DONE')
    hist={m:{key(r):r for r in arr} for m,arr in read(D/'review/history18.json').items()}
    assert set(hist)==set(REF) and all(len(t)==2000 for t in hist.values())
    deployment=digest(D/'plans/deployment.json')
    episodes=[];prefix=[];req=[];batches=[];seen=set();detail=[]
    for w,b in enumerate(waves['protocol']['waves']):
        path=D/'recordings'/f'wave_{w:03d}.json'
        raw=path.read_bytes();assert sha(raw)==proof['per_wave_sha256'][path.name]
        record=json.loads(raw)
        assert record['execution']['stage']=='formal' and record['execution']['signature']==eval_spec
        old={key(row):row for row in index(meta,w,'R17')}
        for row,slot in zip(record['rows'],b['slots'],strict=True):
            live=compact(row,slot,w,eval_spec);k=key(live);assert k not in seen;seen.add(k)
            refs={m:t[k] for m,t in hist.items()}
            for m,r in refs.items():
                assert all(live[c]==r[c] for c in SHARED+([] if m=='F150' else OBS)),(k,m)
                left,right=('R17','R18B') if m=='R17' else ('R18B',m)
                x,y=(r,live) if m=='R17' else (live,r)
                detail.append(dict(**statekey(row),left=left,right=right,left_success=int(x['success']),right_success=int(y['success']),
                    difference=int(x['success'])-int(y['success']),left_episode_s=x['episode_s'],right_episode_s=y['episode_s'],
                    first_frame_sha256=live['first_frame_sha256'],noise_sha256=live['noise_sha256'],input_verified=int(m!='F150'),proprio_verified=int(m!='F150')))
            z,p=episode(row,record['rows'],old[k],refs,deployment,req,batches)
            episodes.append(z);prefix.append(p)
    assert len(episodes)==2000 and all(set(t)==seen for t in hist.values())
    errors=[p for p in prefix if p['anomaly']]
    if errors:
        if not readonly:save(D/'review/prefix_errors.json',errors)
        raise ValueError(('same-prefix mismatch',len(errors),errors[0]))
    assert len(req)==proof['requests'] and len(batches)==proof['batches']
    assert sum(x['physical_calls'] for x in batches)==proof['physical_calls']
    assert len(req)*42==proof['logical_calls']==sum(x['logical_calls'] for x in batches)
    assert sum(x['padding'] for x in batches)==proof['padding']
    tasks=[];by_suite={};groups={};scores=[]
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
    for model in ['R17','R18B','BS2-42','P42','F60','F150']:
        counts={s:sum(score(r,model) for r in episodes if r['suite']==s) for s in S}
        scores.append(dict(method=model,total=sum(counts.values()),**counts))
    for g,n,ok in [('11',1901,1885),('10',37,36),('01',40,17),('00',22,6)]:
        sub=[r for r in episodes if r['static_group']==g];v=outcomes('R17','R18B',sub)
        assert len(sub)==n and v['common_success']+v['W']==ok
        groups[g]=dict(group=g,**v,R17=ok,R18B=ok-v['net'])
    pairs=[]
    for name in REF:
        left,right=('R17','R18B') if name=='R17' else ('R18B',name)
        for scope in ('all','Long'):
            sub=episodes if scope=='all' else [r for r in episodes if r['suite']=='libero_10']
            pairs.append(paired(left,right,scope,sub))
    intervention=outcomes('R17','R18B',[r for r in episodes if r['overrides']>0])
    assert intervention['W']==pairs[0]['W'] and intervention['L']==pairs[0]['L']
    assert sum(g['net'] for g in groups.values())==pairs[0]['net']
    total=aggregate(episodes)
    assert all(total[k]==proof[k] for k in ('success','requests','steps','split_last','full_last','switches'))
    assert total['override_episodes']==history_check['r17']['intervention_episodes']==intervention['n']
    mixed=sum(b['mixed'] for b in batches)
    assert proof['physical_calls']==42*len(batches)+3*mixed
    proposals=[]
    for i,name in enumerate(NAMES[1:],1):
        sub=[r for r in req if r['proposal_id']==i]
        proposals.append(dict(proposal=name,proposal_id=i,n=len(sub),accepted=sum(r['accepted'] for r in sub),
            overrides=sum(r['overridden'] for r in sub),episodes=len({(r['wave'],r['slot']) for r in sub})))
    summary=dict(**total,episodes=len(episodes),suite_success={k:v['success'] for k,v in by_suite.items()},by_suite=by_suite,
        scores=scores,paired=pairs,groups=groups,intervention_W=intervention['W'],intervention_L=intervention['L'],intervention=intervention,
        discord_net=groups['01']['net']+groups['10']['net'],agreement_net=groups['11']['net']+groups['00']['net'],
        retained_rescues=groups['00']['common_success'],retained_damage=groups['11']['common_failure'],
        R17_pure_P42=sum(p['R17_pure_P42'] for p in prefix),no_intervention_episodes=2000-intervention['n'],
        no_intervention_switching=sum(not p['intervention'] and not p['R17_pure_P42'] for p in prefix),
        prefix_anomalies=len(errors),prefix_heads_checked=sum(p['prefix_heads_checked'] for p in prefix),
        action_difference_episodes=sum(p['first_action_difference'] is not None for p in prefix),
        command_difference_episodes=sum(p['first_command_step_difference'] is not None for p in prefix),
        input_difference_episodes=sum(p['first_input_difference'] is not None for p in prefix),
        batches=len(batches),mixed_batches=mixed,mixed_fraction=mixed/len(batches),logical_calls=proof['logical_calls'],
        physical_calls=proof['physical_calls'],mean_physical=proof['physical_calls']/len(batches),padding=proof['padding'],
        padding_fraction=proof['padding']/(4*len(batches)),violations=proof['violations'],deployment_sha256=deployment,
        signature_sha256=eval_spec['signature_sha256'],reference_R17=history_check['r17'],bootstrap=dict(seed=42,replicates=20000,method='within task, resample 50 paired initial states with replacement; sorted (suite,task_id)'),
        missing={'F150':['input_sha256','proprio_sha256']},index_convention='0-based. Empty difference = no unequal pair among observed entries. Lengths separate. plan_8x7 is postprocessed, executed_prefix excludes any unexecuted tail.')
    assert summary['R17_pure_P42']==559
    for name,arr in [('episodes',episodes),('requests',req),('batches',batches),('first_differences',prefix),('per_task_time',tasks),
                     ('paired',pairs),('pairs_by_episode',detail),('groups',list(groups.values())),('eval_proposals',proposals),
                     ('suite_scores',scores),('by_suite',[dict(suite=k,**x) for k,x in by_suite.items()])]:
        save(HERE/(name+'.csv'),table(arr),readonly)
    save(HERE/'summary.json',summary,readonly)
    print('R18B tables PASS',summary['success'],pairs[0],flush=True)
