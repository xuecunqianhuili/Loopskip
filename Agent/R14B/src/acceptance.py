"""Cross-check independent audits, original commitments, B4 populations, timings and B1 blocks."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib, csv, math, statistics, os, json, time, datetime
from status14 import write,bj,D
from progress import lines,read,L,RT,C,R
A=D/'plans'
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()
def rows(name):
    with (R/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)
def verify():
    signed=read(A/'frozen.json')
    assert digest(A/'frozen.json')==(A/'frozen.sha256').read_text().split()[0]
    assert all(digest(D/k)==v for k,v in signed['versions'].items())
    cases=read(A/'paths.json')
    contrasts=read(A/'comparisons.json')
    raw=read(C/'rev_stats.json')
    b=read(C/'bench.json')
    assert raw['complete'] and raw['status']==b['status']=='PASS'
    assert raw['comparison_sha256']==digest(A/'comparisons.json')
    assert set(raw['cases'])==set(cases)==set(signed['priority']+signed['references'])
    assert len(cases)==13 and len(signed['priority'])==10
    assert all(digest(D/'src'/k)==v for k,v in raw['code'].items())
    assert all(digest(R/(k+'.csv'))==v for k,v in raw['tables'].items())
    assert all(digest(R/k)==v for k,v in b['files'].items())
    assert b['model']==signed['sha256'] and b['noise']==read(C/'protocol.json')['spec']['noise_sha256']
    assert b['cases']==13 and b['requests']==1560 and b['b1_rounds']==b['profile_B1_rounds']==120
    assert b['profile_B4_rounds']>=40 and b['instrumentation_agreement']
    assert b['manifest_sha256']==digest(A/'b1_inputs.json')
    assert b['review_sha256']==digest(D/'src/bench_verify.py')
    assert read(C/'step0.json')['status']=='PASS'
    summary={r['case']:r for r in rows('summary')}
    assert set(summary)==set(cases)
    devs={};jobs=defaultdict(set)
    for r in rows('wave_devices'):
        key=r['case'],int(r['wave'])
        assert key not in devs
        devs[key]=r
        jobs[r['uuid']].add(r['case'])
    assert len(devs)==6500
    for case in cases:
        assert digest(C/f'rev_raw_{case}.json')==raw['sources'][case]
        if case in signed['priority']:
            m=read(R/case/'spec.json')
            assert m['signature_sha256']==signed['signatures'][case]
            assert read(R/case/'run.json')['episodes']==2000
            assert sum(1 for x in (D/'recordings'/case).glob('wave_*.json'))==500
            mark=read(C/f'repeat_{case}.json')
            assert mark['status']=='PASS' and mark['excluded']==64 and mark['differences']==0
            assert len(mark['waves'])==8 and [z['wave'] for z in mark['waves']]==[i*62 for i in range(8)]
            for w in range(500):
                d=devs[case,w]
                f=D/f"recordings/{case}/wave_{w:03}.json"
                assert digest(f)==d['sha256'],(case,w)
                evidence=C/f"path_gpu{d['gpu']}.json"
                assert evidence.exists() and int(d['worker_pid'])>0
        else:
            mark=read(C/f'replay_{case}.json')
            assert mark['status']=='PASS' and len(mark['evidence'])==8
            assert read(C/f'rev_archive_{case}.json')['episodes']==2000
    suites=('libero_spatial','libero_object','libero_goal','libero_10')
    allkeys={(s,t,i) for s in suites for t in range(10) for i in range(50)}
    seen=defaultdict(dict)
    base={}
    times=defaultdict(list)
    for r in rows('index'):
        case=r['case']
        k=(r['suite'],int(r['task_id']),int(r['episode']))
        assert case in cases and k in allkeys and k not in seen[case]
        assert r['model_sha256']==b['model'] and r['noise_sha256']==b['noise']
        a=tuple(r[k] for k in ['initial_state_sha256','first_frame_sha256','slot','wave','verified_proprio0_sha256','protocol_sha256','topology_sha256'])
        assert base.setdefault(k,a)==a and len(a[4])==64
        assert r['wave_sha256']==devs[case,int(r['wave'])]['sha256']
        assert '/repeat/' not in r['raw_wave'] and 'recordings/' in r['raw_wave']
        if case in signed['priority']:
            assert (D/r['raw_wave']).resolve()==D/f"recordings/{case}/wave_{int(r['wave']):03}.json"
        assert r['success'] in ('True','False','1','0')
        seen[case][k]=int(r['success'] in ('True','1'))
        assert int(r['requests'])==(int(r['steps'])+7)//8
        times[(case,*k[:2])].append((float(r['episode_s']),float(r['planning_s']),int(r['requests'])))
    assert all(set(seen[c])==allkeys for c in cases)
    for c in cases:
        r=summary[c]
        assert int(r['success'])==sum(seen[c].values())
        for label,s in zip(('Spatial','Object','Goal','Long'),suites):
            assert int(r[label])==sum(v for k,v in seen[c].items() if k[0]==s)
    tkeys=set()
    for r in rows('per_task_time'):
        k=(r['case'],r['suite'],int(r['task_id']))
        assert k not in tkeys
        tkeys.add(k)
        a,p,q=zip(*times[k])
        assert int(r['episodes'])==len(a)==50
        for label,v in [('episode_mean_s',statistics.mean(a)),('planning_mean_s',statistics.mean(p)),('request_mean_ms',sum(p)*1000/sum(q))]:
            assert math.isclose(float(r[label]),v,rel_tol=1e-10)
    assert len(tkeys)==520
    pairs={}
    for r in rows('paired'):
        if r['scope'] not in ('all','Long'):continue
        x,y=r['left'],r['right']
        ids=[k for k in allkeys if r['scope']=='all' or k[0]==suites[3]]
        hist=Counter((seen[x][k],seen[y][k]) for k in ids)
        assert len(ids)==int(r['n']) and int(r['W'])==hist[1,0] and int(r['L'])==hist[0,1]
        assert int(r['common_success'])==hist[1,1] and int(r['common_failure'])==hist[0,0]
        assert int(r['net'])==hist[1,0]-hist[0,1]==int(r['left_success'])-int(r['right_success'])
        assert (r['role']=='primary')==((x,y,r['scope'])==('S36','P36','all'))
        pairs[x,y,r['scope']]=r
    assert set(pairs)=={(a,d,s) for a,d in contrasts['contrasts_ordered'] for s in ('all','Long')}
    assert len(pairs)==60
    moves=defaultdict(list)
    for r in rows('b1_rounds'):
        moves[r['case']].append((int(r['round']),float(r['elapsed_ms'])))
    assert set(moves)==set(cases)
    for r in rows('b1'):
        v=moves[r['case']]
        assert sorted(a for a,b_ in v)==list(range(120))
        assert math.isclose(statistics.mean(y for x,y in v),float(r['mean_ms']),rel_tol=1.e-10)
    mods=list(rows('module_rounds'))
    assert len(mods)==(120+b['profile_B4_rounds'])*13
    assert len(list(rows('action_steps')))==2*sum(v['N'] for v in cases.values())*13
    infra=list(rows('infrastructure'))
    assert all(x['resolution'] in ('outside_wave','committed_before_exit','recovered') for x in infra)
    assert len(lines(L/'failures.jsonl'))==len(infra)
    assert not list(RT.glob('quarantine*.json'))
    problems=lines(L/'exceptions.jsonl')
    if problems:assert read(C/'incident_review.json')['resolved']==len(problems)
    return dict(status='PASS',configs=len(cases),waves=len(devs),episodes=sum(map(len,seen.values())),
        new=sum(len(seen[c]) for c in signed['priority']),history=sum(len(seen[c]) for c in signed['references']),
        excluded_new_cold=sum(read(C/f'repeat_{k}.json')['excluded'] for k in signed['priority']),
        historical_replay_distinct=sum(read(C/f'replay_{k}.json')['episodes'] for k in signed['references']),
        unique_tasks_per_case=40,initial_states_per_task=50,suite_episodes=500,task_time_rows=len(tkeys),
        complete_paired_comparisons=len(pairs)//2,primary=pairs['S36','P36','all'],
        b1_rounds=b['b1_rounds'],instrumented_b1=b['profile_B1_rounds'],instrumented_b4=b['profile_B4_rounds'],
        signatures={k:digest(D/k) for k in ['plans/frozen.json','checks/step0.json','checks/rev_stats.json','checks/bench.json','src/acceptance.py']},
        devices={k:sorted(v) for k,v in jobs.items()},infrastructure_attempts=len(infra),controller_incidents=len(problems))
if __name__=='__main__':
    result=verify()
    assert result['episodes']==26000 and result['new']==20000 and result['history']==6000
    write(C/'acceptance.json',result)
    print('PASS',result)
