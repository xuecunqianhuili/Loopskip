"""Post-run audit. Read only recorded environment commands, episode metrics and plan identities."""
import csv
import hashlib
import json
import math
import sqlite3
import statistics
from collections import Counter
from contextlib import closing
import numpy as np
from scipy.stats import binomtest
from common import OUT, STATS, SUITES, COMMIT, HARNESS, CASES, TIMING_CASES, SEED, STEPS
from common import OFFICIAL_SHA, OFFICIAL_STATS_SHA, OFFICIAL_MODEL, OFFICIAL_STATS
from common import read, digest, canonical, eval_labels, action_blocks
from evaluate import db_path, result_path, directory
from analysis30 import CONTROL, collect
from report30 import REQUIRED

MAIN=('B0_N5','E1a','E1b','E1d','E1c')
EXTRA=(('E1c','E1b'),('E1d','E1a'),('E1c','B0_N5'))
C=OUT/'checks'
def readcsv(filename):
    with (OUT/filename).open() as stream:
        return list(csv.DictReader(stream))

def paired(rows, a, b, suite=None):
    table=Counter()
    for r in rows:
        if suite and r['suite']!=suite:
            continue
        assert r[a+'_hash']==r[b+'_hash']==r['stabilized_state_hash']
        table[int(r[a+'_win']),int(r[b+'_win'])]+=1
    w,l,ww,ll=table[1,0],table[0,1],table[1,1],table[0,0]
    p=binomtest(w,w+l,p=0.5,alternative='two-sided').pvalue if w+l else 1.
    return dict(W=w,L=l,both_win=ww,both_fail=ll,unmatched=0,paired=sum(table.values()),
                succ_A_matched=w+ww,succ_B_matched=l+ww,p_exact=p)

def meanrows(records):
    assert records
    return {k:statistics.fmean(r[k] for r in records) for k in records[0]}

def behavior(x):
    a=x[:,:6].astype(np.float64)
    dv=np.diff(a,axis=0)
    # Row 10 starts the second chunk. Its change relative to row 9 is a boundary transition.
    boundary=np.arange(1,len(a))%10==0
    dx2=np.square(dv).mean(axis=1)
    return dict(translation_l2=float(np.linalg.norm(a[:,:3],axis=-1).mean()),
                rotation_l2=float(np.linalg.norm(a[:,3:],axis=-1).mean()),
                second_diff_mse=float(np.square(np.diff(a,n=2,axis=0)).mean()),
                switches=int(np.count_nonzero(np.diff(x[:,6]))),
                boundary_mse=float(dx2[boundary].mean()),inside_mse=float(dx2[~boundary].mean()),
                outside_fraction=float((np.abs(a)>1).mean()))

def check_plan(s,c):
    pl=read(OUT/f'plans/{c}.json')
    cfg=pl['config']
    assert canonical(cfg)==pl['id']
    assert pl['config']==s['evaluations'][c]['config']
    assert cfg['commit']==COMMIT and cfg['harness']==str(HARNESS)
    assert (cfg['name'],cfg['K'],cfg['N'])==CASES[c]
    assert cfg['episodes']==50 and cfg['init_states']==list(range(50)) and cfg['seed']==SEED
    assert (cfg['settling'],cfg['H'],cfg['E'],cfg['batch'],cfg['envs'],cfg['wait_ms'])==(30,32,10,4,4,15)
    assert [cfg['horizon_limits'][k] for k in SUITES]==[400,400,400,700]
    assert not cfg['overlap'] and not cfg['gpu_graph'] and (cfg['amp'],cfg['weights'])==('bf16','fp32')
    assert cfg['sha256']==(OFFICIAL_SHA if c=='B0_N5' else s['training']['M1']['finished']['ema_sha256'])
    assert cfg['stats']==(OFFICIAL_STATS_SHA if c=='B0_N5' else digest(STATS))
    assert cfg['noise_sha256']==s['evaluations']['B0_N5']['config']['noise_sha256']
    assert cfg['action']==action_blocks(c) and cfg['visual']==30
    for path,sha in cfg['code'].items():
        current=OUT/path
        if c=='B0_N5' and digest(current)!=sha:
            current=OUT/'logs/baseline'/current.name
        assert digest(current)==sha,(c,path)
    assert len(pl['jobs'])==40 and {(j['suite'],j['task']) for j in pl['jobs']}=={(u,i) for u in SUITES for i in range(10)}
    return pl

def actions(s,c,episodes):
    pl=check_plan(s,c)
    stats=Counter()
    gpus=set()
    long_start=[]
    long_fails={}
    for job in pl['jobs']:
        suite,t=job['suite'],job['task']
        d=directory(c,job)
        p=db_path(c,job)
        obj=read(result_path(c,job))
        assert obj['plan_id']==pl['id'] and obj['errors']==0 and obj['trials']==50
        with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as conn:
            assert conn.execute('pragma quick_check').fetchone()[0]=='ok'
            records=conn.execute('select episode_id,eid,status,steps,metrics from episode_results order by episode_id').fetchall()
            assert [r[0] for r in records]==list(range(50))
            stats['sqlite_files']+=1
            for i,eid,status,n,metrics in records:
                m=json.loads(metrics)
                ref=episodes[suite,t,i]
                assert n==ref['steps'] and ref['hash']==m['initial_state_sha256']
                assert status in ('success','fail') and int(status=='success')==ref['win']
                assert status=='success' or n==job['limit']
                steps=conn.execute('select step_id,fields from step_rows where eid=? order by step_id',(eid,)).fetchall()
                assert len(steps)==n and all(v[0]==k for k,v in enumerate(steps))
                x=np.array([json.loads(v[1])['action'] for v in steps],dtype='<f4')
                assert x.shape==(n,7) and np.isfinite(x).all()
                assert hashlib.sha256(x.tobytes()).hexdigest()==m['action_sha256']
                assert np.isin(x[:,6],[-1.,0.,1.]).all()
                stats['episodes']+=1
                stats['steps']+=n
                stats['outside_six']=stats['outside_six']+int(np.count_nonzero(np.abs(x[:,:6])>1))
                stats['zero_gripper']+=int(np.count_nonzero(x[:,6]==0))
                stats['timeouts']+=int(status=='fail')
                traces=[json.loads(v) for v in (d/'traces'/(eid+'.jsonl')).read_text().splitlines()]
                assert len(traces)==(n+9)//10
                stats['planning_requests']+=len(traces)
                for a,trace in enumerate(traces):
                    assert trace['physical_step']==10*a and trace['episode']==i
                    assert (trace['case'],trace['K'],trace['N'])==(c,*CASES[c][1:])
                    assert trace['plan_id']==pl['id'] and trace['video_depth']==30
                    assert trace['action_blocks']==action_blocks(c) and 1<=trace['inference_batch']<=4
                    assert trace['gripper_cmd']==float(x[10*a,-1])
                    gpus.add(trace['physical'])
                if suite==SUITES[-1]:
                    assert n>=100
                    long_start.append(behavior(x[:100]))
                    if status=='fail':
                        long_fails[t,i]=behavior(x)
    assert stats['episodes']==2000 and gpus==set(range(8)) and len(long_start)==500
    assert stats['timeouts']==2000-s['evaluations'][c]['successes']
    assert math.isclose(stats['planning_requests']/s['evaluations'][c]['wall_s'],s['evaluations'][c]['requests_s'])
    return dict(**stats,infra_errors=0,physical_cards=sorted(gpus),first_100_long=meanrows(long_start),
                all_long_failures=meanrows(list(long_fails.values()))),long_fails

def timing(s):
    l=read(OUT/'latency_benchmark.json')
    assert l==s['latency'] and l['eval_cases']==list(MAIN)
    assert not l['run_n6'] and l['closest_k1']=='E1d'
    ms={k:v['total_ms']['mean'] for k,v in l['batch1'].items()}
    assert abs(ms['E1b']-ms['E1d'])<abs(ms['E1b']-ms['E1d_N6'])
    for b in (1,4):
        for k,(_,loop,n) in TIMING_CASES.items():
            rec=l[f'batch{b}'][k]
            assert (rec['K'],rec['N'])==(loop,n)
            mat=np.asarray(read(OUT/f'logs/timing_{b}_{k}.json'))
            assert mat.shape==(100,5) and (mat>0).all() and np.isfinite(mat).all()
            for col,values in zip(('vae_ms','prefill_ms','vis_ms','act_ms','total_ms','act_per_step_ms'),
                                  [*mat.T,mat[:,3]/n],strict=True):
                vals=[float(values.mean()),*np.percentile(values,[50,95]).tolist(),float(values.max())]
                assert np.allclose([rec[col][q] for q in ('mean','p50','p95','max')],vals,rtol=1e-10)
            assert math.isclose(rec['requests_per_s'],b*100/rec['wall_seconds'])
    return sum(len(l[k])*100 for k in ['batch1','batch4'])

def audit_curves(s):
    rows=readcsv('train_metrics.csv')
    assert [int(r['step']) for r in rows]==[1]+list(range(10,STEPS+1,10))
    for r in rows:
        assert r['model']=='M1' and all(math.isfinite(float(v)) for k,v in r.items() if k!='model')
        assert abs(float(r['loss_total'])-.4*float(r['loss_k1'])-.6*float(r['loss_k2']))<1e-6
        assert int(r['effective_batch'])==(81 if int(r['step'])%2170==0 else 128)
    epoch=[]
    for e in range(1,11):
        sub=[r for r in rows if (e-1)*2170<int(r['step'])<=e*2170]
        keys=['loss_total','loss_k1','loss_k2','grad_norm','beta2_mean','delta2_batch','norm_B_re','norm_e2']
        epoch.append(dict(epoch=e,n=len(sub),**{k:statistics.fmean(float(r[k]) for r in sub) for k in keys}))
    done=read(OUT/'training/M1/done.json')
    assert done==s['training']['M1']['finished'] and done['step']==STEPS
    assert done['finite'] and not done['unused'] and done['config']['cards']==list(range(8))
    assert done['config']['shards']==[[8,8]]*8 and done['config']['pack']
    a=read(C/'training_acceptance.json')
    assert a['status']=='PASS' and a['raw_ema_export_equal'] and a['tensors']==1656
    assert a['csv_sha256']==digest(OUT/'train_metrics.csv') and a['latency_sha256']==digest(OUT/'latency_benchmark.json')
    assert a['ema_sha256']==done['ema_sha256'] and a['raw_sha256']==done['raw_sha256']
    assert a['stats_file_sha256']==digest(STATS)==s['stats_file_sha256']
    assert not (OUT/'training/M0').exists() and s['gate1']==read(OUT/'zscore_check.json')
    assert s['gate0']['status']==s['gate1']['status']=='PASS'
    assert s['diagnostics']==read(OUT/'probes_loop_diagnostics.json')
    assert s['diagnostics']['ema_sha256']==done['ema_sha256'] and s['diagnostics']['split']=='IN_DIST_PROBE'
    assert s['diagnostics']['indices']==read(C/'probe_ids.json')['indices']
    return epoch

def compare(s,data):
    pairlist={}
    for a,b in [tuple(k.split(' vs ')) for k in s['paired']]+list(EXTRA):
        name=f'{a} vs {b}'
        allpairs={k:paired(data,a,b,u) for k,u in zip(['overall','spatial','object','goal','long'],[None,*SUITES])}
        for region,stat in allpairs.items():
            expect=2000 if region=='overall' else 500
            assert stat['paired']==expect and stat['succ_A_matched']==stat['succ_B_matched']+stat['W']-stat['L']
            if name in s['paired'] and region in ('overall','long'):
                ref=s['paired'][name][region]
                assert all(v==ref[k] if k!='p_exact' else math.isclose(v,ref[k],rel_tol=1e-10,abs_tol=0.0) for k,v in stat.items())
        pairlist[name]={'scope':'primary' if name in s['paired'] else 'post_hoc',**allpairs}
    return pairlist

def combine(s,action_data,epochs,data):
    pairs=compare(s,data)
    behavior_data=action_data['results']
    fails=action_data['failures']
    paired_long={}
    for a,b in (('E1b','B0_N5'),('E1c','E1b'),('E1b','E1a')):
        both=sorted(fails[a].keys() & fails[b].keys())
        assert len(both)==pairs[f'{a} vs {b}']['long']['both_fail']
        paired_long[f'{a} vs {b}']=dict(n=len(both),**{c:meanrows([fails[c][k] for k in both]) for c in (a,b)})
    taskdeltas=[]
    names={(r['suite'],r['task']):r['language'] for r in read(C/'task_inputs.json')['tasks']}
    for r in readcsv('per_task_results.csv'):
        taskdeltas.append(dict(suite=r['suite'],task=int(r['task_id']),name=names[r['suite'],int(r['task_id'])],
            E1b_minus_B0=int(r['E1b'])-int(r['B0_N5']),E1b_minus_E1a=int(r['E1b'])-int(r['E1a']),
            E1c_minus_E1b=int(r['E1c'])-int(r['E1b']),E1c_minus_B0=int(r['E1c'])-int(r['B0_N5'])))
    m=s['diagnostics']['metrics']
    avg5={key:statistics.fmean(m[f't{i}'][key]['mean'] for i in range(1,6))
          for key in ('delta2','velocity_correction','K1_fm','K2_fm','K1_fm_weighted','K2_fm_weighted')}
    events=list(map(json.loads,(OUT/'logs/events.jsonl').read_text().splitlines()))
    coverage=[e for e in events if e['event']=='coverage']
    assert [v['case'] for v in coverage]==list(MAIN) and all(v['workers_failed']==0 and v['completed']==2000 for v in coverage)
    watch=list(map(json.loads,(OUT/'logs/watch.jsonl').read_text().splitlines()))
    periodic=[e for e in watch if e['reason']=='1800 seconds']
    assert all(z['controller_running'] for z in periodic)
    first=next(e for e in events if e.get('label')=='train_M1')
    times=dict(start=first['utc'],ema=next(e['utc'] for e in events if e.get('label')=='EMA_EXPORTED'),
               complete=s['stage']['utc'],verified=watch[-1]['utc'],runs={c:read(OUT/f'logs/eval_{c}_times.json') for c in MAIN})
    for c in MAIN:
        assert abs(times['runs'][c]['ended']-times['runs'][c]['started']-s['evaluations'][c]['wall_s'])<.001
    return dict(pairs=pairs,epochs=epochs,results=behavior_data,both_failed_long=paired_long,
                task_deltas=taskdeltas,probe_averages=avg5,periodic_checks=len(periodic),timestamps=times,
                timing_rechecked=timing(s),accepted=read(C/'training_acceptance.json'),
                primary_cases=list(MAIN),posthoc_scope='secondary comparisons and command statistics',
                status='PASS',suite_hash='suite,task_id,init_state,stabilized_state_hash',
                evaluation_episodes=sum(v['episodes'] for v in behavior_data.values()),
                evaluation_sqlite=sum(v['sqlite_files'] for v in behavior_data.values()),
                action_steps=sum(v['steps'] for v in behavior_data.values()),
                gate='A triggered. B/C inapplicable after M0 cancellation. D measured on E1b and best M1.',
                advice='Hold K>=3 and dynamic skipping. First audit action execution, observation alignment and direct-training recipe. Use a controlled K=1 N=4 follow-up to disambiguate K and N.')

def audit(s,reuse=False):
    assert s['stage']['label']=='COMPLETE' and not s['pending'] and tuple(eval_labels())==MAIN
    assert all((OUT/p).stat().st_size>0 for p in REQUIRED)
    data=readcsv('per_episode_pairing.csv')
    tasks=readcsv('per_task_results.csv')
    assert len(data)==2000 and len(tasks)==40
    assert {(r['suite'],int(r['task_id']),int(r['init_state'])) for r in data}=={(u,i,j) for u in SUITES for i in range(10) for j in range(50)}
    assert len({(r['suite'],r['task_id']) for r in tasks})==40
    assert read(C/'evaluation.json')==dict(scores=s['evaluations'],pairs=s['paired'])
    assert read(C/'history.json')==s['history']
    epochs=audit_curves(s)
    action_data=read(C/'full_action_audit.json') if reuse else dict(results={},failures={})
    for c in [*MAIN,CONTROL]:
        obj,eps=collect(c)
        assert json.loads(json.dumps(obj))==s['evaluations'][c]
        assert obj['successes']==sum(int(r[c]) for r in tasks)==sum(int(r[c+'_win']) for r in data)
        assert obj['sqlite_checked']==40 and len(eps)==2000
        for r in tasks:
            assert obj['suites'][r['suite']]['per_task'][int(r['task_id'])]==int(r[c])
        for r in data:
            entry=eps[r['suite'],int(r['task_id']),int(r['init_state'])]
            assert all(str(v)==r[c+'_'+k] for k,v in entry.items())
            assert r[c+'_paired_E1b']=='1' and entry['hash']==r['stabilized_state_hash']
        if c!=CONTROL:
            check_plan(s,c)
            if not reuse:
                action_data['results'][c],fails=actions(s,c,eps)
                action_data['failures'][c]={f'{i}-{j}':val for (i,j),val in fails.items()}
        print('Checked',c,obj['successes'],len(eps),flush=True)
    return combine(s,action_data,epochs,data)
