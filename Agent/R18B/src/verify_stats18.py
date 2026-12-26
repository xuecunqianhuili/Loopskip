"""Recompute all R18B pair, intervention, execution and task statistics from raw waves.
No import of report generation code or policy logic. --readonly performs no writes.
"""
import argparse, hashlib, csv, json, os, math, tempfile, struct
from pathlib import Path
from itertools import combinations, product
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parents[1];R=D.parent/'R17';OUT=D/'results'
assert __debug__ and D==Path.cwd() and D.name=='R18B'
CASES={'R17':('R17/recordings',1944,476),'P42':('R14B/recordings/P42',1938,476),'BS2-42':('R14C/recordings/BS2-42',1941,474),'F60':('R14B/recordings/F60',1937,475),'F150':('R10F/recordings/F5_42',1941,472)}
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
MASK=['P42']+[''.join(b) for b in combinations('123456',3)]
FILES=['episodes','requests','first_differences','batches','pairs_by_episode','paired','groups','per_task_time','eval_proposals','suite_scores','by_suite']
ROUTER='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
def load(path):return json.loads(Path(path).read_bytes())
def sha(s):return hashlib.sha256(s).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def identify(z):return z['suite'],int(z['task_id']),int(z['init_state']),z['stabilized_state_hash']
def rawid(z):return z['suite'],z['task_id'],z['episode'],z['initial_state_sha256']
def mean(arr):return float(np.mean(arr,dtype=np.float64)) if arr else None
def tab(file,fn):
    result={}
    with (OUT/(file+'.csv')).open(newline='') as f:
        for r in csv.DictReader(f):
            k=fn(r)
            assert k not in result,(file,k)
            result[k]=r
    return result
def compare(z,**expected):
    for k,v in expected.items():
        rhs=z[k]
        if v is None:ok=rhs in (None,'')
        elif isinstance(v,(float,np.floating)):ok=math.isfinite(v) and math.isclose(float(rhs),v,abs_tol=1e-12,rel_tol=1e-11)
        else:ok=str(v)==str(rhs)
        assert ok,(k,rhs,v)
def readwave(folder,w,hashes,method,slots):
    src=folder/f'wave_{w:03d}.json'
    b=src.read_bytes()
    assert sha(b)==hashes[src.name],src
    x=json.loads(b);rows=x['rows']
    assert len(rows)==4
    if method!='F150':assert x['execution']['stage']=='formal'
    for item,p in zip(rows,slots,strict=True):
        assert all(item[n]==v for n,v in p.items()) and item['wave']==w
        assert item['case']==('F5_42' if method=='F150' else method) and not item.get('smoke',False)
        assert item['env_seed']==item['noise_seed']==42 and item['noise_sha256']==NOISE
        assert item['initial_state_sha256']==sha(np.array(item['initial_state'],'<f8').tobytes())
        assert item['rgb_sha256'][0]==item['first_frame_sha256']
        assert item['terminal']==('success' if item['success'] else 'timeout') and type(item['success']) is bool
        assert item['requests']==math.ceil(item['steps']/8)>0
        cap=700 if item['suite']=='libero_10' else 400
        assert item['steps']<=cap and (item['success'] or item['steps']==cap)
        if method in ('R17','R18B'):
            assert item['router_sha256']==ROUTER and item['batch']==4
            plans=np.asarray(item['plans'],dtype='<f4');cmd=np.asarray(item['commands'],dtype='<f4')
            assert plans.shape==(item['requests'],8,7) and cmd.shape==(item['steps'],7)
            assert cmd.tobytes()==plans.reshape(-1,7)[:item['steps']].tobytes() and sha(cmd.tobytes())==item['action_sha256']
            assert item['plan_sha256']==[sha(v.tobytes()) for v in plans]
    return {rawid(z):z for z in rows}
def first_diff(a,b):
    return next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]),None)
def trajectory(x,y,row):
    old,new=x['call_trace'],y['call_trace']
    mx=[t['U'] for t in old];my=[t['U'] for t in new]
    assert all(t['accepted']==(t['gate']>0) and (MASK[t['proposal']] if t['accepted'] else 'P42')==(''.join(map(str,t['U'])) or 'P42') for t in old)
    t=next((j for j,v in enumerate(mx) if v and v!=[1,2,3]),None)
    h=next((j for j,v in enumerate(new) if v['overridden']),None)
    assert first_diff(mx,my)==t==h
    prior=len(mx) if t is None else t
    same=prior+int(t is not None)
    assert len(my)>=same
    for field in ('rgb_sha256','proprio_sha256','input_sha256'):
        assert x[field][:same]==y[field][:same],(rawid(x),t,field)
    for field in ('plan_sha256','raw_plan_sha256','normalized_sha256'):
        assert x[field][:prior]==y[field][:prior],(rawid(x),t,field)
    for j in range(same):
        a,b=old[j],new[j]
        assert a['U']==b['r17_same_input']
        assert a['proposal']==b['proposal'] and a['accepted']==b['accepted']
        for f in ('score','gap','gate'):assert struct.pack('<f',a[f])==struct.pack('<f',b[f]),(rawid(x),j,f)
    c1=np.asarray(x['commands'],'<f4').view('V28').ravel().tolist()
    c2=np.asarray(y['commands'],'<f4').view('V28').ravel().tolist()
    assert c1[:prior*8]==c2[:prior*8]
    if t is None:
        assert all(x[k]==y[k] for k in ['terminal','success','steps','requests','action_sha256']) and c1==c2 and mx==my
    else:
        assert mx[t] and mx[t]!=[1,2,3] and my[t]==[1,2,3] and new[t]['accepted']
    compare(row,intervention=int(t is not None),R17_pure_P42=int(not any(mx)),first_R17_non123=t,first_mask_difference=t,first_override=h,
        first_action_difference=first_diff(x['plan_sha256'],y['plan_sha256']),first_command_step_difference=first_diff(c1,c2),
        first_input_difference=first_diff(x['input_sha256'],y['input_sha256']),first_rgb_difference=first_diff(x['rgb_sha256'],y['rgb_sha256']),
        first_proprio_difference=first_diff(x['proprio_sha256'],y['proprio_sha256']),first_raw_plan_difference=first_diff(x['raw_plan_sha256'],y['raw_plan_sha256']),
        first_normalized_difference=first_diff(x['normalized_sha256'],y['normalized_sha256']),
        prefix_heads_checked=same,pre_intervention_commands=len(c1) if t is None else t*8,anomaly='',
        R17_steps=len(c1),R18B_steps=len(c2),R17_requests=len(mx),R18B_requests=len(my),R17=int(x['success']),R18B=int(y['success']),
        net_R17_minus_R18B=int(x['success'])-int(y['success']),R17_action_sha256=x['action_sha256'],R18B_action_sha256=y['action_sha256'])
    return t is not None,not any(mx),same
def episode(y,ep,requests,batches,counts,proposals,new,deploy):
    k=rawid(y);n=y['requests'];route=[];prop=[];osc=Counter()
    for j,z in enumerate(y['call_trace']):
        q=next(requests);assert identify(q)==k and int(q['replan'])==j
        u=z['proposal'];assert type(u)==int and 1<=u<=20
        accepted=z['gate']>0
        assert all(math.isfinite(z[f]) for f in ('score','gap','gate')) and z['gap']>=0 and z['accepted'] is accepted
        expected='123' if accepted else 'P42'
        r17=MASK[u] if accepted else 'P42'
        assert expected==(''.join(map(str,z['U'])) or 'P42') and r17==(''.join(map(str,z['r17_same_input'])) or 'P42')
        assert z['overridden'] is (r17!=expected)
        chosen=set(range(3,6)) if accepted else set()
        first=sorted(set(range(3))|chosen|set(range(21,30)));last=sorted(set(range(30))-chosen)
        assert [first,last]==z['steps_slots'] and z['last_depth']==len(last) and len(first)+len(last)==42==z['logical_calls']
        assert Counter((b-3)%6 for b in first+last if 3<=b<27)==Counter({i:5 for i in range(6)})
        active=sorted(r['slot'] for r in new.values() if r['requests']>j)
        assert active==y['active_slots'][j] and y['slot'] in active
        tr=sorted((r for r in new.values() if r['slot'] in active),key=lambda r:r['slot'])
        joined=[v['call_trace'][j] for v in tr]
        union=[sorted(set.union(*(set(a['steps_slots'][part]) for a in joined))) for part in [0,1]]
        split=[p['gate']>0 for p in joined]
        mixed=0<sum(split)<len(active)
        calls=45 if mixed else 42
        assert z['batch_slots']==union and z['physical_calls']==sum(map(len,union))==calls
        if y['slot']==active[0]:
            batch=batches.pop((y['wave'],j))
            compare(batch,active=len(active),padding=4-len(active),physical_calls=calls,logical_calls=42*len(active),mixed=int(mixed),
                    masks=' '.join('123' if v else 'P42' for v in split),batch_ms=y['batch_ms'][j],uuid=y['physical']['uuid'])
            assert list(map(int,batch['active_slots'].split()))==active
            assert [list(map(int,batch[f].split())) for f in ('step1','step2')]==union
            counts.update(physical_calls=calls,logical_calls=42*len(active),mixed_batches=int(mixed),padding=4-len(active),batches=1)
        command=y['commands'][8*j:8*j+8]
        assert np.array(json.loads(q['plan_8x7']),'<f4').tobytes()==np.asarray(y['plans'][j],'<f4').tobytes()
        assert np.array(json.loads(q['executed_prefix']),'<f4').tobytes()==np.asarray(command,'<f4').tobytes()
        assert [list(map(int,q[f].split())) for f in ('step1','step2')]==[first,last]
        compare(q,wave=y['wave'],slot=y['slot'],start_step=8*j,executed_steps=len(command),input_sha256=y['input_sha256'][j],
            rgb_sha256=y['rgb_sha256'][j],proprio_sha256=y['proprio_sha256'][j],noise_sha256=NOISE,
            plan_sha256=y['plan_sha256'][j],normalized_sha256=y['normalized_sha256'][j],raw_plan_sha256=y['raw_plan_sha256'][j],
            proposal_id=u,proposal=MASK[u],score=z['score'],gap=z['gap'],gate=z['gate'],accepted=int(accepted),
            r17_same_input=r17,overridden=int(r17!=expected),U=expected,first_depth=len(first),last_depth=len(last),
            active=len(active),physical_calls_B4=calls,logical_calls=42,request_ms=y['request_ms'][j],batch_ms=y['batch_ms'][j],
            deployment_sha256=deploy,signature_sha256=y['signature_sha256'],gpu_uuid=y['physical']['uuid'])
        proposals[u].append((k,accepted))
        prop.append(MASK[u]);route.append(expected)
        osc.update(overrides=int(expected!=r17),non123_proposals=int(u!=1))
    assert len(route)==n
    delta=np.diff(np.array([v=='123' for v in route],dtype=np.int64))
    osc.update(opens=int(np.sum(delta==1)),closes=int(np.sum(delta==-1)),switches=int(np.count_nonzero(delta)),
        adjacent=n-1,nonempty_changes=0,split_last=route.count('123'),full_last=route.count('P42'),
        proposal_changes=sum(v!=w for v,w in zip(prop,prop[1:])))
    ms=math.fsum(y['request_ms'])/1000
    tm=(y['end_ns']-y['start_ns'])/1e9
    compare(y,planning_s=ms,episode_s=tm)
    compare(ep,**osc,success=y['success'],steps=y['steps'],terminal=y['terminal'],action_sha256=y['action_sha256'],
        episode_s=tm,planning_s=ms,requests=n,wave=y['wave'],slot=y['slot'],initial_state_sha256=k[-1],
        distinct_masks=len(set(route)),proposals=' '.join(prop),route_sequence=' '.join(route),
        deployment_sha256=deploy,signature_sha256=y['signature_sha256'])
    return dict(episode_s=tm,planning_s=ms,steps=y['steps'],requests=n,**osc)
def totals(rows):
    n=len(rows);v=Counter()
    for r in rows:v.update(r['metrics'])
    times=[r['metrics']['episode_s'] for r in rows]
    won=[r['metrics']['episode_s'] for r in rows if r['R18B']]
    both=[r for r in rows if r['R17'] and r['R18B']]
    prior=mean([r['R17_s'] for r in both]);cur=mean([r['metrics']['episode_s'] for r in both])
    v['planning_s']=math.fsum(r['metrics']['planning_s'] for r in rows)
    v.pop('episode_s')
    return dict(**v,n=n,success=len(won),success_rate=len(won)/n,failures=n-len(won),timeouts=n-len(won),
        mean_s=mean(times),p95_s=float(np.quantile(times,.95)),success_mean_s=mean(won),control_steps=v['steps'],
        mean_planning_s=v['planning_s']/n,mean_requests=v['requests']/n,mean_control_steps=v['steps']/n,
        split_fraction=v['split_last']/v['requests'],accept_rate=v['split_last']/v['requests'],full_fraction=v['full_last']/v['requests'],
        switch_rate=v['switches']/v['adjacent'] if v['adjacent'] else None,distinct_masks=sum(v[t]>0 for t in ('split_last','full_last')),
        non123_episodes=sum(r['metrics']['non123_proposals']>0 for r in rows),override_episodes=sum(r['metrics']['overrides']>0 for r in rows),
        R17_success=sum(r['R17'] for r in rows),R17_common_success=len(both),R17_common_s=prior,R18B_common_s=cur,
        common_delta_R17_minus_R18B_s=prior-cur if both else None)
def paired(rows,a,b):
    wins=sum(r[a]>r[b] for r in rows);losses=sum(r[b]>r[a] for r in rows)
    return dict(n=len(rows),W=wins,L=losses,net=wins-losses,common_success=sum(r[a]==r[b]==1 for r in rows),
                common_failure=sum(r[a]==r[b]==0 for r in rows))
def infer(cohort,a,b):
    p=paired(list(cohort.values()),a,b);w,l,n=p['W'],p['L'],p['n']
    diff=np.asarray([cohort[k][a]-cohort[k][b] for k in sorted(cohort)],dtype=int).reshape(-1,50)
    rng=np.random.Generator(np.random.PCG64(42))
    net=np.zeros(20000,dtype=np.int64)
    for d in diff:
        draws=rng.choice(50,size=1000000,replace=True)
        sampled=d[draws].reshape(20000,50)
        net+=np.count_nonzero(sampled>0,axis=1)-np.count_nonzero(sampled<0,axis=1)
    lo,hi=np.percentile(net*(100/n),[2.5,97.5])
    prob=float(binomtest(w,w+l,p=.5,alternative='two-sided').pvalue) if w+l else 1.
    aa=sum(x[a] for x in cohort.values());bb=sum(x[b] for x in cohort.values())
    assert w-l==aa-bb
    return dict(**p,left_success=aa,right_success=bb,pp=(aa-bb)*100/n,p_exact=prob,low95_pp=float(lo),high95_pp=float(hi))
def main(readonly):
    proof=load(D/'checks/waves_audit.json')
    official=load(D/'plans/eval.json')
    assert proof['signature']==official and proof['status']=='PASS' and not proof['smoke']
    assert official['case']=='R18B' and official['router_sha256']==ROUTER==digest(D/'weights/router.pt')
    deploy=digest(D/'plans/deployment.json')
    summary=load(OUT/'summary.json')
    waves=load(D/'plans/waves.json');assert waves==load(R/'plans/waves.json')
    assert len(waves['protocol']['waves'])==500
    rsign={s:h for h,s in (l.split(maxsplit=1) for l in (R/'DONE').read_text().splitlines())}
    for p in ['plans/waves.json','checks/waves_audit.json','checks/history.json','weights/router.pt','plans/deployment.json']:assert rsign[p]==digest(R/p)
    assert rsign['weights/router.pt']==ROUTER and rsign['plans/deployment.json']=='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
    receipt=load(R/'checks/history.json')
    oldhash={m:receipt[m]['raw'] for m in CASES if m!='R17'}
    oldhash['R17']=load(R/'checks/waves_audit.json')['per_wave_sha256']
    obs=tab('episodes',identify);first=tab('first_differences',identify)
    batches=tab('batches',lambda z:(int(z['wave']),int(z['replan'])))
    details=tab('pairs_by_episode',lambda z:(z['left'],z['right'],identify(z)))
    counts=Counter();proposals=defaultdict(list);allrows={};mask_groups=Counter()
    with (OUT/'requests.csv').open(newline='') as f:
        requests=csv.DictReader(f)
        for w,plan in enumerate(waves['protocol']['waves']):
            assert w==plan['wave']
            live=readwave(D/'recordings',w,proof['per_wave_sha256'],'R18B',plan['slots'])
            refs={m:readwave(D.parent/CASES[m][0],w,oldhash[m],m,plan['slots']) for m in CASES}
            assert len(live)==4 and all(set(rec)==set(live) for rec in refs.values())
            for k,y in live.items():
                assert k not in allrows and y['signature_sha256']==official['signature_sha256']
                ep=obs.pop(k);row=first.pop(k)
                data={'R18B':int(y['success'])}
                for m,group in refs.items():
                    x=group[k]; data[m]=int(x['success'])
                    for name in ['slot','wave','first_frame_sha256','noise_sha256','env_seed','noise_seed','model_sha256','protocol_sha256']:
                        assert x[name]==y[name],(k,m,name)
                    for name in ['input_sha256','proprio_sha256']:
                        if m=='F150':assert name not in x
                        else:assert x[name][0]==y[name][0],(k,m,name)
                    left,right=('R17','R18B') if m=='R17' else ('R18B',m)
                    times={'R18B':y['episode_s'],m:x['episode_s']}
                    compare(details.pop((left,right,k)),wave=w,slot=y['slot'],first_frame_sha256=y['first_frame_sha256'],noise_sha256=NOISE,
                        left_success=data[left],right_success=data[right],difference=data[left]-data[right],
                        input_verified=int(m!='F150'),proprio_verified=int(m!='F150'),left_episode_s=times[left],right_episode_s=times[right])
                    assert ep[m+'_success']==str(data[m])
                old=refs['R17'][k];intervention,pure,heads=trajectory(old,y,row)
                compare(row,wave=w,slot=y['slot'])
                group=str(data['P42'])+str(data['BS2-42']);assert ep['static_group']==group
                mask_groups[group]+=1
                data['metrics']=episode(y,ep,requests,batches,counts,proposals,live,deploy)
                assert intervention==(data['metrics']['overrides']>0)
                assert not pure or not intervention
                counts.update(prefix_heads_checked=heads,R17_pure_P42=int(pure),
                    no_intervention_episodes=int(not intervention),no_intervention_switching=int(not intervention and not pure),
                    action_difference_episodes=int(row['first_action_difference']!=''),input_difference_episodes=int(row['first_input_difference']!=''),
                    command_difference_episodes=int(row['first_command_step_difference']!=''))
                data.update(R17_s=old['episode_s'],group=group,intervention=intervention)
                allrows[k]=data
            if w%100==99:print('independent audit, raw wave sets',w+1,flush=True)
        assert next(requests,None) is None
    assert not obs and not first and not batches and not details
    assert len(allrows)==2000 and {k[:3] for k in allrows}==set(product(SUITES,range(10),range(50)))
    rows=list(allrows.values())
    assert counts['R17_pure_P42']==559 and counts['no_intervention_episodes']==732
    assert mask_groups=={'00':22,'10':37,'01':40,'11':1901}
    assert counts['physical_calls']==counts['batches']*42+counts['mixed_batches']*3
    assert counts['logical_calls']==proof['requests']*42 and counts['padding']==4*counts['batches']-proof['requests']
    compare(summary,**totals(rows),**counts,episodes=2000,mixed_fraction=counts['mixed_batches']/counts['batches'],
        mean_physical=counts['physical_calls']/counts['batches'],padding_fraction=counts['padding']/(4*counts['batches']),
        prefix_anomalies=0,violations=0,deployment_sha256=deploy,signature_sha256=official['signature_sha256'])
    for c in ['physical_calls','logical_calls','batches','requests','success','steps','switches','full_last','split_last','violations']:
        assert summary[c]==proof[c],c
    props=tab('eval_proposals',lambda r:int(r['proposal_id']))
    assert set(props)==set(range(1,21))
    for u,item in props.items():
        ls=proposals[u];acc=sum(v for k,v in ls)
        compare(item,proposal=MASK[u],n=len(ls),accepted=acc,overrides=acc if u!=1 else 0,episodes=len(set(k for k,v in ls)))
    table=tab('suite_scores',lambda r:r['method'])
    for m in ['R18B',*CASES]:
        scores={s:sum(v[m] for k,v in allrows.items() if k[0]==s) for s in SUITES}
        compare(table.pop(m),total=sum(scores.values()),**scores)
        if m=='R18B':assert scores==summary['suite_success']
        else:assert (sum(scores.values()),scores['libero_10'])==CASES[m][1:]
    assert not table
    labels=load(D.parent/'R10F/checks/eval_tasks.json')
    assert labels['status']=='PASS'
    lang={(r['suite'],r['task']):r['language'] for r in labels['tasks']}
    per_task=tab('per_task_time',lambda z:(z['suite'],int(z['task_id'])))
    suites=tab('by_suite',lambda z:z['suite'])
    assert len(per_task)==40 and set(per_task)==set(lang)
    for s in SUITES:
        part={k:r for k,r in allrows.items() if k[0]==s};assert len(part)==500
        compare(suites.pop(s),**totals(list(part.values())))
        compare(summary['by_suite'][s],**totals(list(part.values())))
        for t in range(10):
            task=[r for k,r in part.items() if k[1]==t];assert len(task)==50
            compare(per_task.pop((s,t)),instruction=lang[s,t],**totals(task))
    assert not per_task and not suites
    pairs=tab('paired',lambda z:(z['left'],z['right'],z['scope']))
    summary_pairs={(z['left'],z['right'],z['scope']):z for z in summary['paired']}
    assert len(pairs)==len(summary_pairs)==10
    for method in CASES:
        l,r=('R17','R18B') if method=='R17' else ('R18B',method)
        for scope in ['all','Long']:
            sub={k:z for k,z in allrows.items() if scope=='all' or k[0]=='libero_10'}
            calc=infer(sub,l,r)
            compare(pairs.pop((l,r,scope)),**calc)
            compare(summary_pairs.pop((l,r,scope)),**calc)
    assert not pairs and not summary_pairs
    groups=tab('groups',lambda z:z['group'])
    for g,z in groups.items():
        sub=[item for item in rows if item['group']==g]
        expected=paired(sub,'R17','R18B')
        expected.update(R17=sum(x['R17'] for x in sub),R18B=sum(x['R18B'] for x in sub))
        assert expected['R17']=={'11':1885,'10':36,'01':17,'00':6}[g]
        compare(z,**expected);compare(summary['groups'][g],**expected)
    assert len(groups)==4
    net=1944-summary['success']
    agreement=sum(int(groups[g]['net']) for g in ('11','00'))
    discord=sum(int(groups[g]['net']) for g in ('10','01'))
    intervention=paired([z for z in rows if z['intervention']],'R17','R18B')
    assert net==agreement+discord==intervention['net'] and intervention['n']==1268
    compare(summary,agreement_net=agreement,discord_net=discord,intervention_W=intervention['W'],intervention_L=intervention['L'],
        retained_rescues=int(groups['00']['common_success']),retained_damage=int(groups['11']['common_failure']))
    compare(summary['intervention'],**intervention)
    verified={str(p.relative_to(D)):digest(p) for p in [*[OUT/(k+'.csv') for k in FILES],OUT/'summary.json',D/'checks/history18.json',
        D/'checks/waves_audit.json',D/'plans/eval.json',D/'review/history18.json',D/'plans/deployment.json']}
    details=dict(status='PASS',episodes=2000,success=summary['success'],suite_success=summary['suite_success'],requests=proof['requests'],**counts,
        intervention=intervention,prefix_anomalies=0,violations=0,tasks=40,net_R17_minus_R18B=net,groups=dict(mask_groups),
        agreement_net=agreement,discord_net=discord,missing={'F150':['input_sha256','proprio_sha256']},
        paired_rows=10,replicates=20000,seed=42,files=verified)
    target=D/'checks/stats_audit.json'
    if readonly or target.exists():assert load(target)==details
    else:
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            f.write((json.dumps(details,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n').encode())
            f.flush();os.fsync(f.fileno())
        assert load(f.name)==details
        os.replace(f.name,target)
    print('independent pair and prefix verification PASS',net,intervention,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--readonly',action='store_true')
    main(p.parse_args().readonly)
