"""Recompute R06 tables from raw episode stores. No best-run filtering."""
import csv,io,hashlib,statistics
from collections import Counter,defaultdict
from scipy.stats import binomtest
from common import *
from history import old
from evaluate import directory,db_path,finish,result_path,rows
from behaviour import commands,behavior,average

HIST=['B0_N2','B0_N5','R05 C']
CORE=['P1_N2','P1_N5','P1_N6','P2_N2','P2_N5']
PAIRS=[('P1_N5','B0_N5'),('P1_N2','B0_N2'),('P2_N5','P1_N5'),('P2_N2','P1_N2'),
       ('P2_N5','P1_N6'),('P1_N5','R05 C'),('P2_N5','R05 C')]

def file_text(path,value,verify):
    if verify:
        assert path.read_bytes()==value.encode(),str(path)
    else:
        tmp=path.with_suffix('.tmp'+str(os.getpid()))
        tmp.write_text(value)
        tmp.replace(path)

def table(path,records,verify):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(records)
    file_text(path,f.getvalue(),verify)

def record_json(path,d,verify):
    if verify: assert read(path)==json.loads(json.dumps(d,allow_nan=False)),str(path)
    else: save(path,d)

def aggregate_check(folder,done):
    p,=folder.glob('*_aggregate.json')
    agg=read(p)
    assert agg['harness_version'].endswith('a7d3f9d7f') and agg['mode']=='sync'
    one,=agg['tasks']
    assert len(one['episodes'])==len(done)
    assert sorted(e['episode_id'] for e in one['episodes'])==list(range(len(done)))
    for e in one['episodes']:
        r=done[e['episode_id']]
        assert e['eid']==r['eid'] and e['steps']==r['steps'] and e['metrics']==json.loads(r['metrics'])

def collect(label,verify=False):
    if label in HIST:
        scores,eps=old(label)
        if label!='B0_N2':
            for path in {v['db'] for v in eps.values()}:
                db=Path(path)
                aggregate_check(db.parent,rows(db)[0])
        return scores,eps
    pl=read(OUT/f'plans/{label}.json');cfg=pl['config']
    assert canonical(cfg)==pl['id'] and cfg['commit']==COMMIT and cfg['stats']==OFFICIAL_STATS_SHA
    for f,h in cfg['code'].items(): assert digest(OUT/f)==h,f
    assert cfg['sha256']==read(C/f"{cfg['name']}_export.json")['sha256']
    assert all(cfg[k]==v for k,v in dict(seed=42,settling=30,H=32,E=10,overlap=False,gpu_graph=False,
        envs=4,batch=4,wait_ms=15,visual=30,action=action_blocks(label),amp='bf16',weights='fp32').items())
    assert (cfg['name'],cfg['K'],cfg['N'])==CASES[label]
    assert cfg['init_states']==list(range(5 if label=='Step0' else 50))
    assert cfg['noise_sha256']=='dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5'
    episodes={};by_suite=defaultdict(dict)
    calls=Counter();cards=set()
    for j in pl['jobs']:
        s,i=j['suite'],j['task']
        path=db_path(label,j)
        assert path.exists() and result_path(label,j).exists()
        assert len(list(path.parent.glob('recording-*.sqlite')))==1
        records,err=rows(path)
        assert not err and len(records)==j['count']
        aggregate_check(path.parent,records)
        finish(label,j,pl['id'])
        obj=read(result_path(label,j))
        assert not obj['errors'] and obj['plan_id']==pl['id']
        by_suite[s][i]=obj['successes']
        for ep in obj['episodes']:
            ix=ep['episode']
            assert (s,i,ix) not in episodes
            episodes[s,i,ix]=dict(win=int(ep['success']),hash=ep['initial_state_sha256'],steps=ep['steps'],
                              sha=ep['action_sha256'],eid=ep['eid'],db=str(path))
            trace=path.parent/'traces'/f"{ep['eid']}.jsonl"
            for line in trace.read_text().splitlines():
                event=json.loads(line)
                assert event['episode']==ix and event['video_depth']==30 and event['action_blocks']==cfg['action']
                assert event['physical'] in range(8) and event['inference_batch'] in range(1,5)
                calls[event['physical'],event['worker'],event['batch_call'],event['inference_batch']]+=1
                cards.add(event['physical'])
    assert all(key[-1]==v for key,v in calls.items())
    assert len(episodes)==(50 if label=='Step0' else 2000) and len(cards)==8
    t=read(LOG/f'eval_{label}_times.json');secs=t['ended']-t['started']
    assert t['errors']==0 and t['total']==len(episodes)
    scores={}
    for s in SUITES:
        if s not in by_suite: continue
        arr=[by_suite[s][i] for i in range(10)]
        assert sum(arr)==t['counts'][s]
        scores[s]=dict(successes=sum(arr),trials=cfg['episodes']*10,per_task=arr)
    total=sum(r['win'] for r in episodes.values())
    assert total==sum(v['successes'] for v in scores.values())
    req=sum(calls.values())
    d=dict(suites=scores,successes=total,trials=len(episodes),sqlite_checked=len(pl['jobs']),case=label,errors=0,
           root=str(OUT/'results'/label),plan_id=pl['id'],weight=cfg['weight'],sha256=cfg['sha256'],K=cfg['K'],N=cfg['N'],
           action_blocks=cfg['action'],visual_blocks=30,started=t['started'],ended=t['ended'],wall_s=secs,
           mixed_batch=dict(requests=req,requests_s=req/secs,episodes_min=len(episodes)*60/secs,calls=len(calls),
                            mean_batch=req/len(calls),histogram=dict(Counter(calls.values()))))
    record_json(OUT/'results'/label/'summary.json',d,verify)
    return d,episodes

def pairing(a,b,only_long=False):
    w=l=both=neither=miss=sa=sb=0
    for key in sorted(a.keys()|b.keys()):
        if only_long and key[0]!=SUITES[-1]: continue
        if key not in a or key not in b or a[key]['hash']!=b[key]['hash']:
            miss+=1
            continue
        x=a[key]['win']; y=b[key]['win']
        sa+=x;sb+=y
        if x>y:w+=1
        elif x<y:l+=1
        elif x:both+=1
        else:neither+=1
    assert sa==sb+w-l==both+w and sb==both+l
    n=sa+neither+l
    assert n+miss==(500 if only_long else 2000)
    p=float(binomtest(w,w+l,p=.5,alternative='two-sided').pvalue) if w+l else 1.
    return dict(W=w,L=l,both_win=both,both_fail=neither,unmatched=miss,paired=n,A_matched=sa,B_matched=sb,
                net=w-l,p=p,identity_checked=True)

def long_stats(label,episodes):
    first=[];fail=[];steps=[];per={};details=[]
    for i in range(10):
        obs=[];failed=[]
        for j in range(50):
            r=episodes[SUITES[-1],i,j]
            x=commands(r['db'],r['eid'],r['steps'],r['sha'])
            assert len(x)>=100
            b=behavior(x[:100]);first.append(b);obs.append(b)
            details.append(dict(case=label,task_id=i,init_state=j,success=r['win'],steps=r['steps'],**b))
            if not r['win']:
                steps.append(len(x))
                full=behavior(x);fail.append(full);failed.append(full)
        per[i]=dict(n=50,fail=len(failed),first100=average(obs),failed_full=average(failed) if failed else None)
    return dict(first100=average(first),failed_full=average(fail) if fail else None,fail_steps=dict(Counter(steps)),
                per_task=per),details

def materialize(final=False,verify=False):
    chosen=base() if (C/'base.json').exists() else 'ep6'
    order=HIST+CORE
    fallback=(LOG/'eval_P1_ep3_N5_times.json').exists()
    aliases={k:k for k in order}
    if fallback:
        for n in (2,5,6):
            ids=[f'P1_ep3_N{n}',f'P1_ep6_N{n}']
            order.extend(ids)
            aliases[ids[0]]=ids[0];aliases[ids[1]]=f'P1_N{n}'
            if chosen=='ep3':aliases[f'P1_N{n}']=ids[0]
    scores={};epis={};loaded={}
    for label in order:
        raw=aliases[label]
        if raw not in HIST:
            t=LOG/f'eval_{raw}_times.json'
            if not t.exists() or not read(t).get('ended'):
                assert not final,label
                continue
        if raw not in loaded:loaded[raw]=collect(raw,verify)
        scores[label],epis[label]=loaded[raw]
    extra=[]
    if fallback:extra=[(f'P1_{ep}_N5','B0_N5') for ep in ('ep3','ep6')]
    pairs={}
    for a,b in PAIRS+extra:
        if a not in scores or b not in scores: continue
        pairs[f'{a} − {b}']={name:pairing(epis[a],epis[b],flag) for name,flag in [('all',False),('Long',True)]}
    tasks=[];individual=[]
    names={(t['suite'],t['task']):t['language'] for t in read(C/'task_inputs.json')['tasks']}
    for s in SUITES:
        for i in range(10):
            row=dict(suite=s,task_id=i,instruction=names[s,i],trials=50)
            for label,d in scores.items(): row[label]=d['suites'][s]['per_task'][i]
            tasks.append(row)
            for j in range(50):
                key=s,i,j
                h=epis['B0_N5'][key]['hash']
                rec=dict(suite=s,task_id=i,init_state=j,stabilized_state_hash=h)
                for k,items in epis.items():
                    v=items[key]
                    for name in ('win','steps','hash'): rec[f'{k}_{name}']=v[name]
                individual.append(rec)
    assert len(tasks)==40 and len(individual)==2000
    table(OUT/'per_task_results.csv',tasks,verify)
    table(OUT/'per_episode_pairing.csv',individual,verify)
    if pairs:
        table(OUT/'pair_summary.csv',[dict(contrast=k,subset=s,**v) for k,p in pairs.items() for s,v in p.items()],verify)
    long={};details=[]
    if final:
        for label in ['B0_N5','R05 C']+CORE:
            long[label],extra_rows=long_stats(label,epis[label]);details.extend(extra_rows)
        table(OUT/'review'/'long_first100.csv',details,verify)
        if fallback:
            expected='ep3' if scores['P1_ep3_N5']['successes']>scores['P1_ep6_N5']['successes'] else 'ep6'
            assert scores['P1_ep6_N5']['successes']<1921 and chosen==expected
        else: assert chosen=='ep6' and scores['P1_N5']['successes']>=1921
        assert all(scores[k]['sha256']==read(C/'base.json')['sha256'] for k in CORE[:3])
        assert len(pairs)>=7
    return dict(scores=scores,pairs=pairs,long=long,aliases=aliases),tasks

