"""Recompute all R18C pair, five-step, execution and task statistics from raw waves.
No import of report generation code or policy logic. --readonly performs no writes.
"""
import argparse, hashlib, csv, json, os, math, tempfile, struct
from pathlib import Path
from itertools import combinations, product
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parents[1];R=D.parent/'R17';OUT=D/'results'
assert __debug__ and D==Path.cwd() and D.name=='R18C'
CASES={'R17':('R17/recordings',1944,476),'P42':('R14B/recordings/P42',1938,476),'BS2-42':('R14C/recordings/BS2-42',1941,474),'F60':('R14B/recordings/F60',1937,475),'F150':('R10F/recordings/F5_42',1941,472),'P90-B':('R14B/recordings/P90-B',1927,461),'BS5-90':('R14C/recordings/BS5-90',1938,468)}
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
MASK=['P90-B']+[''.join(b) for b in combinations('123456',3)]
FILES=['episodes','requests','batches','pairs_by_episode','paired','per_task_time','routing','suite_scores','by_suite']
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
        assert item['case']==('F5_42' if method=='F150' else 'R18C-N5-90' if method=='R18C' else method) and not item.get('smoke',False)
        assert item['env_seed']==item['noise_seed']==42 and item['noise_sha256']==NOISE
        assert item['initial_state_sha256']==sha(np.array(item['initial_state'],'<f8').tobytes())
        assert item['rgb_sha256'][0]==item['first_frame_sha256']
        assert item['terminal']==('success' if item['success'] else 'timeout') and type(item['success']) is bool
        assert item['requests']==math.ceil(item['steps']/8)>0
        cap=700 if item['suite']=='libero_10' else 400
        assert item['steps']<=cap and (item['success'] or item['steps']==cap)
        if method in ('R17','R18C'):
            assert item['router_sha256']==ROUTER and item['batch']==4
            plans=np.asarray(item['plans'],dtype='<f4');cmd=np.asarray(item['commands'],dtype='<f4')
            assert plans.shape==(item['requests'],8,7) and cmd.shape==(item['steps'],7)
            assert cmd.tobytes()==plans.reshape(-1,7)[:item['steps']].tobytes() and sha(cmd.tobytes())==item['action_sha256']
            assert item['plan_sha256']==[sha(v.tobytes()) for v in plans]
    return {rawid(z):z for z in rows}
def episode(y,ep,requests,batches,counts,proposals,live,deploy):
    route=[];pro=[];ctx=rawid(y);n=y['requests']
    group={row['slot']:row for row in live.values()}
    for j,z in enumerate(y['call_trace']):
        q=next(requests)
        assert identify(q)==ctx
        u=z['proposal'];take=z['gate']>0
        assert 1<=u<=20 and take==z['accepted']
        expected=MASK[u if take else 0]
        actual=''.join(map(str,z['U'])) or 'P90-B'
        assert expected==actual
        blocks={int(b) for b in expected} if take else set()
        route.append(expected);pro.append(MASK[u])
        proposals[0 if not take else u].append(ctx)
        full=list(range(30));outer=full[:3]+full[21:]
        plans=[outer,outer,outer[:3]+[8+b for b in sorted(blocks)]+full[21:],
               [s for s in full if s<3 or (s>=9 and s-8 not in blocks)],full]
        assert plans==z['steps_slots'] and 90==sum(map(len,plans))==z['logical_calls'] and z['last_depth']==30
        assert Counter((s-3)%6 for row in plans for s in row if 3<=s<27)==Counter({i:10 for i in range(6)})
        active=sorted(i for i,r in group.items() if r['requests']>j)
        assert active==y['active_slots'][j]
        routes=[group[i]['call_trace'][j] for i in active]
        visit=[sorted(set(v for t in routes for v in t['steps_slots'][m])) for m in range(5)]
        calls=sum(map(len,visit))
        assert z['batch_slots']==visit and 90<=calls==z['physical_calls']<=96
        if y['slot']==active[0]:
            names=[''.join(map(str,t['U'])) or 'P90-B' for t in routes]
            mixed=int(len(set(names))>1)
            compare(batches.pop((y['wave'],j)),masks=' '.join(names),active=len(active),padding=4-len(active),mixed=mixed,
                physical_calls=calls,logical_calls=len(active)*90,batch_ms=y['batch_ms'][j],uuid=y['physical']['uuid'],
                **{f'step{k+1}':' '.join(map(str,row)) for k,row in enumerate(visit)})
            counts.update(batches=1,physical_calls=calls,logical_calls=90*len(active),mixed_batches=mixed,padding=4-len(active))
        compare(q,wave=y['wave'],slot=y['slot'],replan=j,proposal_id=u,proposal=MASK[u],gate=z['gate'],score=z['score'],gap=z['gap'],
                accepted=int(take),U=expected,logical_calls=90,physical_calls_B4=calls,active=len(active),last_depth=30,noise_sha256=NOISE,
                input_sha256=y['input_sha256'][j],plan_sha256=y['plan_sha256'][j],normalized_sha256=y['normalized_sha256'][j],
                raw_plan_sha256=y['raw_plan_sha256'][j],deployment_sha256=deploy,request_ms=y['request_ms'][j],batch_ms=y['batch_ms'][j],
                **{f'step{k+1}':' '.join(map(str,row)) for k,row in enumerate(plans)})
        for field,arr in [('plan_8x7',y['plans'][j]),('executed_prefix',y['commands'][8*j:8*j+8])]:
            assert np.asarray(json.loads(q[field]),'<f4').tobytes()==np.asarray(arr,'<f4').tobytes()
    bits=np.asarray([MASK.index(x) for x in route])
    gate=np.diff(np.sign(bits))
    use=int((bits>1).sum());sw=int((np.diff(bits)!=0).sum());opens=int((gate==1).sum());closes=int((gate==-1).sum())
    m=dict(requests=n,steps=y['steps'],splits=int((bits>0).sum()),full_last=n,opens=opens,closes=closes,switches=sw,adjacent=n-1,
           nonempty_changes=sw-opens-closes,proposal_changes=sum(x!=v for x,v in zip(pro,pro[1:])),non123_proposals=n-pro.count('123'),non123_exec=use)
    compare(ep,wave=y['wave'],slot=y['slot'],success=y['success'],terminal=y['terminal'],episode_s=y['episode_s'],planning_s=y['planning_s'],
            action_sha256=y['action_sha256'],deployment_sha256=deploy,route_sequence=' '.join(route),proposals=' '.join(pro),**m)
    return dict(**m,elapsed=y['episode_s'],planning=y['planning_s'],route=route,pro=pro)
def totals(rows):
    n=len(rows);m=[r['metrics'] for r in rows]
    sums={k:sum(z[k] for z in m) for k in ('requests','steps','splits','full_last','opens','closes','switches','adjacent','nonempty_changes','proposal_changes','non123_proposals','non123_exec')}
    times=[z['elapsed'] for z in m];successes=[r['metrics']['elapsed'] for r in rows if r['R18C']]
    used=Counter(z for t in m for z in t['route'])
    Rq=sums['requests'];adj=sums['adjacent'];split=sums['splits'];changes=sums['opens']+sums['closes']
    top=sorted(used.items(),key=lambda z:(-z[1],z[0]))[:5]
    return dict(**sums,n=n,success=len(successes),failures=n-len(successes),timeouts=n-len(successes),success_rate=len(successes)/n,
        planning_s=math.fsum(z['planning'] for z in m),mean_planning_s=mean([z['planning'] for z in m]),
        mean_s=mean(times),p95_s=float(np.percentile(times,95)),success_mean_s=mean(successes),mean_requests=Rq/n,mean_control_steps=sums['steps']/n,
        split_fraction=split/Rq,non123_fraction=sums['non123_exec']/Rq,non123_given_split=sums['non123_exec']/split if split else None,
        non123_episodes=sum(z['non123_exec']>0 for z in m),full_fraction=1.,gate_changes=changes,gate_rate=changes/adj if adj else None,
        switch_rate=sums['switches']/adj if adj else None,common_masks=' '.join(f'{key}={num}' for key,num in top),distinct_masks=len(used))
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
    assert official['case']=='R18C-N5-90' and official['router_sha256']==ROUTER==digest(D/'weights/router.pt')
    deploy=digest(D/'plans/deployment.json')
    summary=load(OUT/'summary.json')
    waves=load(D/'plans/waves.json');assert waves==load(R/'plans/waves.json')
    assert len(waves['protocol']['waves'])==500
    rsign={s:h for h,s in (l.split(maxsplit=1) for l in (R/'DONE').read_text().splitlines())}
    for p in ['plans/waves.json','checks/waves_audit.json','checks/history.json','weights/router.pt','plans/deployment.json']:assert rsign[p]==digest(R/p)
    assert rsign['weights/router.pt']==ROUTER and rsign['plans/deployment.json']=='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
    receipt=load(R/'checks/history.json')
    oldhash={m:receipt[m]['raw'] for m in CASES if m not in ('R17','P90-B','BS5-90')}
    oldhash['R17']=load(R/'checks/waves_audit.json')['per_wave_sha256']
    for m,ref in [('P90-B',load(D.parent/'R14B/checks/rev_raw_P90-B.json')['sources']['wave_files']),('BS5-90',load(D.parent/'R14C/checks/audit_c.json')['groups']['BS5-90']['wave_files_sha256'])]:
        oldhash[m]={p.name:digest(p) for p in sorted((D.parent/CASES[m][0]).glob('wave_*.json'))}
        assert sha(json.dumps(oldhash[m],sort_keys=True,separators=(',',':')).encode())==ref
    obs=tab('episodes',identify)
    batches=tab('batches',lambda z:(int(z['wave']),int(z['replan'])))
    details=tab('pairs_by_episode',lambda z:(z['left'],z['right'],identify(z)))
    counts=Counter();proposals=defaultdict(list);allrows={};mask_groups=Counter()
    with (OUT/'requests.csv').open(newline='') as f:
        requests=csv.DictReader(f)
        for w,plan in enumerate(waves['protocol']['waves']):
            assert w==plan['wave']
            live=readwave(D/'recordings',w,proof['per_wave_sha256'],'R18C',plan['slots'])
            refs={m:readwave(D.parent/CASES[m][0],w,oldhash[m],m,plan['slots']) for m in CASES}
            assert len(live)==4 and all(set(rec)==set(live) for rec in refs.values())
            for k,y in live.items():
                assert k not in allrows and y['signature_sha256']==official['signature_sha256']
                ep=obs.pop(k)
                data={'R18C':int(y['success'])}
                for m,group in refs.items():
                    x=group[k]; data[m]=int(x['success'])
                    for name in ['slot','wave','first_frame_sha256','noise_sha256','env_seed','noise_seed','model_sha256','protocol_sha256']:
                        assert x[name]==y[name],(k,m,name)
                    for name in ['input_sha256','proprio_sha256']:
                        if m=='F150':assert name not in x
                        else:assert x[name][0]==y[name][0],(k,m,name)
                    left,right='R18C',m
                    times={'R18C':y['episode_s'],m:x['episode_s']}
                    compare(details.pop((left,right,k)),wave=w,slot=y['slot'],first_frame_sha256=y['first_frame_sha256'],noise_sha256=NOISE,
                        left_success=data[left],right_success=data[right],difference=data[left]-data[right],
                        input_verified=int(m!='F150'),proprio_verified=int(m!='F150'),left_episode_s=times[left],right_episode_s=times[right])
                    assert ep[m+'_success']==str(data[m])
                data['metrics']=episode(y,ep,requests,batches,counts,proposals,live,deploy)
                allrows[k]=data
        assert next(requests,None) is None
    assert len(allrows)==2000 and not obs and not details and not batches
    assert set(k[:3] for k in allrows)==set(product(SUITES,range(10),range(50)))
    rows=list(allrows.values())
    compare(summary,episodes=2000,**counts,**totals(rows),violations=0,deployment_sha256=deploy,signature_sha256=official['signature_sha256'])
    assert all(proof[k]==v for k,v in counts.items())
    assert counts['logical_calls']==90*proof['requests'] and counts['padding']==4*counts['batches']-proof['requests']
    masks=tab('routing',lambda z:z['mask'])
    pcounts=Counter(x for r in rows for x in r['metrics']['pro'])
    for i,name in enumerate(MASK):
        z=proposals[i];proposed=pcounts[name];selected=len(z)
        values=dict(mask_id=i,proposed=proposed,accepted=selected if i else 0,executed=selected,
            proposal_rate=proposed/proof['requests'],execution_rate=selected/proof['requests'],
            episodes=len(set(z)),tasks=len({k[:2] for k in z}))
        compare(masks.pop(name),**values)
        compare(summary['routing'][i],mask=name,**values)
    assert not masks
    table=tab('suite_scores',lambda z:z['method'])
    for m in ['R18C',*CASES]:
        scores={s:sum(v[m] for k,v in allrows.items() if k[0]==s) for s in SUITES}
        compare(table.pop(m),total=sum(scores.values()),**scores)
        if m=='R18C':assert scores==summary['suite_success']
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
    assert len(pairs)==len(summary_pairs)==6
    for method in ('F150','BS5-90','P90-B'):
        l,r='R18C',method
        for scope in ['all','Long']:
            sub={k:z for k,z in allrows.items() if scope=='all' or k[0]=='libero_10'}
            calc=infer(sub,l,r)
            compare(pairs.pop((l,r,scope)),**calc)
            compare(summary_pairs.pop((l,r,scope)),**calc)
    assert not pairs and not summary_pairs
    net=summary['success']-1941
    verified={str(p.relative_to(D)):digest(p) for p in [*[OUT/(k+'.csv') for k in FILES],OUT/'summary.json',D/'checks/history18.json',
        D/'checks/waves_audit.json',D/'plans/eval.json',D/'review/history18.json',D/'plans/deployment.json']}
    details=dict(status='PASS',episodes=2000,success=summary['success'],suite_success=summary['suite_success'],requests=proof['requests'],**counts,
        violations=0,tasks=40,net_R18C_minus_F150=net,missing={'F150':['input_sha256','proprio_sha256']},
        paired_rows=6,replicates=20000,seed=42,files=verified)
    target=D/'checks/stats_audit.json'
    if readonly or target.exists():assert load(target)==details
    else:
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            f.write((json.dumps(details,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n').encode())
            f.flush();os.fsync(f.fileno())
        assert load(f.name)==details
        os.replace(f.name,target)
    print('independent verification PASS R18C minus F150',net,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--readonly',action='store_true')
    main(p.parse_args().readonly)
