"""Rebuild all R17 table entries from signed raw histories and the official slot map.

Run from R17. No inference and no training. The sole write is the final receipt,
which is disabled by --readonly. No reporting code is imported.
"""
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

R = Path(__file__).resolve().parents[1]
OUT = R/'results'
TASKS = R.parent/'R10F/checks/eval_tasks.json'
CHECK = R/'checks/pairs_audit.json'
REF = {
    'BS2-42': ('R14C/recordings/BS2-42', 1941, 474),
    'R16': ('R16/recordings', 1941, 476),
    'P42': ('R14B/recordings/P42', 1938, 476),
    'F60': ('R14B/recordings/F60', 1937, 475),
    'F150': ('R10F/recordings/F5_42', 1941, 472),
}
MASKS = ['P42'] + [''.join(map(str,c)) for c in itertools.combinations(range(1,7),3)]
ID = ['suite','task_id','episode','initial_state_sha256','noise_sha256','env_seed','slot','wave','first_frame_sha256']
OBS = ['proprio_sha256','input_sha256']
BASE = ['success','terminal','action_sha256','steps','requests','planning_s','episode_s']
CSV = ['episodes','requests','routes','per_task_time','paired','pairs_by_episode','by_suite',
       'batches','dynamics','dynamic_tasks','eval_proposals']
NOISE = '4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
NBOOT = 20000
assert __debug__ and R.name == 'R17'


def read(path):
    return json.loads(path.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def check_fields(row, expected, context):
    for k,v in expected.items():
        a = row[k]
        if v is None:
            ok = a == '' or a is None
        elif isinstance(v,(float,np.floating)):
            ok = math.isclose(float(a),v,rel_tol=1e-11,abs_tol=1e-12) and math.isfinite(v)
        else:
            ok = str(a) == str(v)
        assert ok, (context,k,a,v)


def key(r):
    return r['suite'], int(r['task_id']), int(r['episode'])


def task(r):
    return r['suite'], int(r['task_id'])


def index(name, field):
    path = OUT/(name+'.csv')
    result = {}
    with path.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            i = field(row)
            assert i not in result, (path,i)
            result[i] = row
    return result


def waves(where, hashes, protocol, case):
    for name, h in sorted(hashes.items()):
        raw = (where/name).read_bytes()
        assert sha(raw) == h, (where,name)
        entries = json.loads(raw)['rows']
        assert len(entries) == 4
        w = int(name[5:8])
        slots = protocol['waves'][w]['slots']
        for r,slot in zip(entries,slots,strict=True):
            assert r['case'] == case and r['wave'] == w and all(r[k] == v for k,v in slot.items())
            state = np.asarray(r['initial_state'], dtype='<f8')
            assert sha(state.tobytes()) == r['initial_state_sha256']
            assert r['noise_seed'] == r['env_seed'] == 42 and r['noise_sha256'] == NOISE
            assert r['first_frame_sha256'] == r['rgb_sha256'][0]
            assert type(r['success']) is bool and r['terminal'] == ('success' if r['success'] else 'timeout')
            assert r['steps'] <= protocol['horizon_limits'][r['suite']]
            if not r['success']:
                assert r['steps'] == protocol['horizon_limits'][r['suite']]
            assert r['requests'] == math.ceil(r['steps']/8)
            assert math.isclose(r['episode_s'], (r['end_ns']-r['start_ns'])/1e9, abs_tol=1e-10)
            yield r


def raw_current(protocol, proof, root=R, case='R17'):
    episodes = index('episodes',key)
    requests = index('requests',lambda r: task(r)+(int(r['init_state']),int(r['replan'])))
    assert len(episodes) == 2000 and len(requests) == proof['requests']
    assert len(proof['per_wave_sha256']) == 500
    physical = batches = 0
    trace_batches = index('batches', lambda r:(int(r['wave']),int(r['replan'])))
    trace_masks = defaultdict(dict)
    deployment = digest(R/'plans/deployment.json')
    proposals = Counter()
    current = {}
    for r in waves(root/'recordings',proof['per_wave_sha256'],protocol,case):
        i = key(r)
        z = {k:r[k] for k in ID+BASE}
        route = []
        for j,trace in enumerate(r['call_trace']):
            u = ''.join(map(str,trace['U'])) or 'P42'
            assert u in MASKS
            route.append(u)
            code=trace['proposal']
            assert 0 < code < 21 and u == (MASKS[code] if trace['gate']>0 else 'P42')
            assert trace['accepted'] == (u!='P42') and trace['gap']>=0
            proposals[MASKS[code]] += 1
            active = r['active_slots'][j]
            batch_id=(r['wave'],j)
            batch=trace_batches[batch_id]
            trace_masks[batch_id][r['slot']]=u
            if r['slot'] == min(active):
                batches += 1
                physical += trace['physical_calls']
                check_fields(batch,dict(active_slots=' '.join(map(str,active)),active=len(active),
                             logical_calls=42*len(active),physical_calls=trace['physical_calls'],
                             step1=' '.join(map(str,trace['batch_slots'][0])),
                             step2=' '.join(map(str,trace['batch_slots'][1])),
                             batch_ms=r['batch_ms'][j],uuid=r['physical']['uuid']),('B4',batch_id))
            plan = requests.pop(i+(j,))
            expected = dict(wave=r['wave'],slot=r['slot'],U=u,last_depth=30 if u=='P42' else 27,
                            physical_calls_B4=trace['physical_calls'],active=len(active),
                            request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j])
            expected.update(proposal_id=code,proposal=MASKS[code],score=trace['score'],gap=trace['gap'],
                            gate=trace['gate'],accepted=trace['accepted'],first_depth=42-expected['last_depth'],
                            logical_calls=42,gpu_uuid=r['physical']['uuid'],deployment_sha256=deployment,
                            signature_sha256=r['signature_sha256'],input_sha256=r['input_sha256'][j],
                            plan_sha256=r['plan_sha256'][j])
            check_fields(plan,expected,('requests',i,j))
            assert [list(map(int,plan[f'step{k}'].split())) for k in (1,2)] == trace['steps_slots']
        assert r['requests'] == len(route)
        z.update(switches=sum(u!=v for u,v in zip(route,route[1:])), full_last=route.count('P42'),
                 wall_s=r['wall_s'], route_sequence=' '.join(route), uuid_physical=r['physical']['uuid'],
                 gpu_physical=r['physical']['gpu'],deployment_sha256=deployment,
                 source='recordings/wave_%03d.json'%r['wave'])
        check_fields(episodes.pop(i),z,('episodes',i))
        current[i] = dict(z, **{k:r[k][0] for k in OBS})
    assert not episodes and not requests
    assert physical == proof['physical_calls'] and batches == proof['batches']
    assert len(trace_batches)==batches and set(trace_batches)==set(trace_masks)
    for b,seq in trace_masks.items():
        row=trace_batches[b]
        assert list(seq)==list(map(int,row['active_slots'].split()))
        assert list(seq.values())==row['masks'].split()
        sets=[set() if m=='P42' else set(m) for m in seq.values()]
        assert int(row['physical_calls'])==42+len(set.union(*sets))-len(set.intersection(*sets))
    assert {m:proposals[m] for m in MASKS[1:]}==proof['proposal_counts']
    props=index('eval_proposals',lambda r:r['proposal'])
    for m in MASKS[1:]:
        n=proposals[m]
        accepted=proof['mask_counts'][m]
        check_fields(props.pop(m),dict(proposed=n,accepted=accepted,rejected=n-accepted,
            frequency=n/proof['requests'],accept_rate=accepted/n if n else None),('proposal',m))
    assert not props
    return current


def compare(name, historical, protocol, current, by):
    directory, success, long_success = REF[name]
    if not historical['verified']:
        return {},dict(verified=0,gap=historical.get('gap','missing history'))
    ref = {}
    unmatched = []
    present = Counter()
    path = R/'review'/(name+'.json')
    assert digest(path) == historical['rows_sha256']
    cache = {key(z):z for z in read(path)}
    assert len(cache) == historical['verified']
    for old in waves(R.parent/directory, historical['raw'], protocol, 'F5_42' if name=='F150' else name):
        i = key(old)
        assert i not in ref
        z = {k:old[k] for k in ID+BASE}
        cur = current[i]
        missing=[k for k in ID if cur[k]!=z[k]]
        for column in OBS:
            if column in old:
                z[column] = old[column][0]
                if z[column]!=cur[column]:missing.append(column)
                present[column] += 1
        if name == 'R16':
            z['masks'] = [''.join(map(str,a['U'])) or 'P42' for a in old['call_trace']]
            z['batch_calls'] = [a['physical_calls'] if old['slot']==min(v) else 0
                                for a,v in zip(old['call_trace'],old['active_slots'],strict=True)]
        check_fields(cache.pop(i),z,('historical summary',name,i))
        ref[i] = z
        if missing:
            unmatched.append(dict(baseline=name,suite=i[0],task=i[1],episode=i[2],fields=missing))
            continue
        pair = by.pop((name,)+i)
        expected = {k:z[k] for k in ID}
        expected.update(success=cur['success'],ref_success=z['success'],episode_s=cur['episode_s'],
                        ref_episode_s=z['episode_s'],difference=int(cur['success'])-int(z['success']))
        check_fields(pair,expected,('pairs_by_episode',name,i))
    assert not cache and len(ref) == historical['verified']
    totals = sum(r['success'] for r in ref.values()), sum(r['success'] for k,r in ref.items() if k[0]=='libero_10')
    if len(ref) == 2000:
        assert totals == (success,long_success)
    assert totals == (historical['success'],historical['long'])
    metadata=dict(verified=len(ref),success=totals[0],long=totals[1],first_observations=dict(present),
                  mismatched=unmatched,missing_observation_hashes={k:len(ref)-present[k] for k in OBS})
    for entry in unmatched:ref.pop((entry['suite'],entry['task'],entry['episode']))
    return ref,metadata


def avg(values):
    return None if len(values)==0 else math.fsum(values)/len(values)


def paired(now, ref, ids):
    common = [i for i in ids if now[i]['success'] and ref[i]['success']]
    return dict(n=len(ids),common_success=len(common),episode_s=avg([now[i]['episode_s'] for i in common]),
                ref_episode_s=avg([ref[i]['episode_s'] for i in common]))


def by_task(now, refs, labels):
    tasks = index('per_task_time',task)
    routes = index('routes',lambda r:task(r)+(r['U'],))
    assert set(tasks) == set(labels) and len(routes) == 40*21
    counts, suites, switches = Counter(),Counter(),0
    for t, language in labels.items():
        a = tasks.pop(t)
        ids = [t+(i,) for i in range(50)]
        rows = [now[i] for i in ids]
        successful = [r for r in rows if r['success']]
        suites[t[0]] += len(successful)
        times = [r['episode_s'] for r in rows]
        total_plan = math.fsum(r['planning_s'] for r in rows)
        req = sum(r['requests'] for r in rows)
        sw = sum(r['switches'] for r in rows)
        switches += sw
        masks = Counter(v for r in rows for v in r['route_sequence'].split())
        assert sum(masks.values()) == req and masks[a['top_mask']] == max(masks.values())
        counts.update(masks)
        item = dict(instruction=language,n=50,success=len(successful),failures=50-len(successful),
                    timeouts=sum(r['terminal']=='timeout' for r in rows),mean_s=avg(times),
                    p95_s=float(np.quantile(times,.95)),planning_s=total_plan,mean_planning_s=total_plan/50,
                    requests=req,control_steps=sum(r['steps'] for r in rows),full_last=masks['P42'],
                    success_mean_s=avg([r['episode_s'] for r in successful]),split_last=req-masks['P42'],
                    switches=sw,adjacent=req-50,switch_rate=sw/max(1,req-50),distinct_masks=len(masks))
        item['split_fraction']=(req-masks['P42'])/req
        item['any_split_episodes']=sum(z['full_last']<z['requests'] for z in rows)
        item['switch_episodes']=sum(z['switches']>0 for z in rows)
        item['affected_tasks']=int(item['any_split_episodes']>0)
        item['mean_requests'] = req/50
        item['mean_control_steps'] = item['control_steps']/50
        for m in MASKS:
            item['mask_'+m] = masks[m]/req
            check_fields(routes.pop(t+(m,)),dict(requests=masks[m],fraction=masks[m]/req),('routes',t,m))
        for name,ref in refs.items():
            matched = [i for i in ids if i in ref]
            c = paired(now,ref,matched)
            item[name+'_n'] = c['n']
            item[name+'_success'] = sum(ref[i]['success'] for i in matched)
            item[name+'_both'] = c['common_success']
            item[name+'_R17_common_s'] = c['episode_s']
            item[name+'_common_s'] = c['ref_episode_s']
        check_fields(a,item,('per_task_time',t))
    assert not tasks and not routes
    return dict(suites),{m:counts[m] for m in MASKS},switches


def estimate(now, ref, scope):
    included = [i for i in ref if scope=='all' or i[0]=='libero_10']
    if len(included)!=(2000 if scope=='all' else 500):
        return None
    # Task-stratified resampling of the paired {-1,0,+1} histogram. Maintain
    # the prespecified win/loss/tie bin order for independent RNG replay.
    hist = defaultdict(Counter)
    for i in included:
        d = int(now[i]['success']) - int(ref[i]['success'])
        hist[i[:2]][d] += 1
    rng = np.random.default_rng(42)
    net = np.zeros(NBOOT,dtype=np.int64)
    wins = losses = 0
    for t,counts in sorted(hist.items()):
        bins = np.array([counts[k] for k in (1,-1,0)],np.int64)
        n = int(bins.sum())
        draws = rng.multinomial(n,bins/n,NBOOT)
        net += draws @ np.array([1,-1,0],dtype=np.int64)
        wins += counts[1]
        losses += counts[-1]
    lo,hi = np.quantile(net*100/len(included), [.025,.975])
    p = float(binomtest(wins,wins+losses,.5,alternative='two-sided').pvalue) if wins+losses else 1.
    assert wins-losses==sum(now[i]['success'] for i in included)-sum(ref[i]['success'] for i in included)
    failures=sum(not now[i]['success'] and not ref[i]['success'] for i in included)
    return dict(W=wins,L=losses,common_failure=failures,net=wins-losses,pp=100*(wins-losses)/len(included),
                p_exact=p,low95_pp=float(lo),high95_pp=float(hi),**paired(now,ref,included))


def check_aggregates(now,refs,summary):
    tab=index('by_suite',lambda r:r['suite'])
    assert set(tab)==set(summary['by_suite'])
    for suite in [None,*tab]:
        block={i:r for i,r in now.items() if suite is None or i[0]==suite}
        n=len(block)
        assert n==(2000 if suite is None else 500)
        rows=list(block.values())
        routes=Counter(m for r in rows for m in r['route_sequence'].split())
        q=sum(routes.values())
        durations=[r['episode_s'] for r in rows]
        won=[r['episode_s'] for r in rows if r['success']]
        switches=sum(r['switches'] for r in rows)
        splitting=[i for i,r in block.items() if r['full_last']<r['requests']]
        values=dict(n=n,success=len(won),failures=n-len(won),timeouts=n-len(won),
                    mean_s=avg(durations),p95_s=float(np.quantile(durations,.95)),success_mean_s=avg(won),
                    planning_s=math.fsum(r['planning_s'] for r in rows),requests=q,
                    control_steps=sum(r['steps'] for r in rows),full_last=routes['P42'],split_last=q-routes['P42'],
                    split_fraction=1-routes['P42']/q,switches=switches,adjacent=q-n,switch_rate=switches/max(1,q-n),
                    distinct_masks=len(routes),any_split_episodes=len(splitting),
                    switch_episodes=sum(len(set(r['route_sequence'].split()))>1 for r in rows),
                    affected_tasks=len(set(i[:2] for i in splitting)))
        for name in ('planning_s','requests','control_steps'):
            values['mean_'+name]=values[name]/n
        values.update({'mask_'+m:routes[m]/q for m in MASKS})
        for candidate in ((summary,) if suite is None else (summary['by_suite'][suite],tab[suite])):
            check_fields(candidate,values,('totals',suite))
            assert routes[candidate['top_mask']]==max(routes.values())

    dst=index('dynamics',lambda r:r['method'])
    tasks=index('dynamic_tasks',lambda r:(r['method'],)+task(r))
    assert set(dst)==set(summary['dynamic']) and 'R17' in dst
    for method in dst:
        if method=='R17':
            paths={i:z['route_sequence'].split() for i,z in now.items()}
            batches=summary['batches']
            calls=summary['physical_calls']
            wall=summary['resources']['eval_wall_s']
        else:
            assert method=='R16'
            legacy=refs[method]
            if len(legacy)!=2000:
                legacy={key(r):r for r in read(R/'review/R16.json')}
            paths={i:z['masks'] for i,z in legacy.items()}
            physical=[n for z in legacy.values() for n in z['batch_calls'] if n]
            batches=len(physical)
            calls=sum(physical)
            wall=float(dst[method]['wall_s'])
        assert len(paths)==2000
        varying=affected=switched=split=changes=0
        for k in {i[:2] for i in paths}:
            seq=[paths[k+(j,)] for j in range(50)]
            masks=Counter(m for line in seq for m in line)
            q=sum(masks.values())
            sw=sum(sum(a!=b for a,b in zip(line,line[1:])) for line in seq)
            ne=sum(set(line)!={'P42'} for line in seq)
            se=sum(len(set(line))>1 for line in seq)
            values=dict(requests=q,any_split_episodes=ne,switch_episodes=se,switches=sw,adjacent=q-50,
                        split_fraction=1-masks['P42']/q,**{'count_'+m:masks[m] for m in MASKS})
            check_fields(tasks.pop((method,)+k),values,('dynamic task',method,k))
            affected+=int(ne>0)
            varying+=int(len(masks)>1)
            switched+=se
            split+=ne
            changes+=sw
        masks=Counter(m for line in paths.values() for m in line)
        q=sum(masks.values())
        expected=dict(requests=q,batches=batches,logical_calls=42*q,physical_calls=calls,mean_calls=calls/batches,
                      extra_calls=calls-42*batches,padding_fraction=(4*batches-q)/(4*batches),
                      full_last=masks['P42']/q,split_last=1-masks['P42']/q,switches=changes,adjacent=q-2000,
                      switch_rate=changes/max(1,q-2000),affected_tasks=affected,any_split_episodes=split,
                      switch_episodes=switched,varying_tasks=varying,wall_s=wall,episodes_per_h=7200000/wall,
                      **{'mask_'+m:masks[m]/q for m in MASKS})
        for candidate in (dst[method],summary['dynamic'][method]):
            check_fields(candidate,expected,('dynamic totals',method))
    assert not tasks
    costs=summary['resources']
    raw=(R/'logs/jobs.jsonl').read_bytes()[:costs['jobs_bytes']]
    elapsed=[json.loads(line) for line in raw.splitlines()]
    gpu_s=math.fsum(z['elapsed'] for z in elapsed if z['gpu'] is not None and 'elapsed' in z)
    assert math.isclose(gpu_s,3600*costs['total_gpu_h'])
    assert math.isclose(gpu_s,3600*sum(costs['gpu_h_by_stage'].values()))
    sessions=[read(p) for p in (R/'logs/R17/formal').glob('*/session.json')]
    assert math.isclose(costs['waiting_s'],math.fsum(q['wait_s'] for q in sessions))
    assert math.isclose(costs['active_s'],math.fsum(q['net_s'] for q in sessions))
    assert math.isclose(costs['episodes_per_h'],7200000/costs['eval_wall_s'])


def build():
    proof = read(R/'checks/waves_audit.json')
    assert proof['status'] == 'PASS' and proof['episodes'] == 2000 and proof['violations'] == 0
    history = read(R/'checks/history.json')
    assert set(history) == set(REF)
    protocol = read(R/'plans/waves.json')['protocol']
    assert digest(TASKS) == protocol['tasks_sha256']
    labels = {(t['suite'],int(t['task'])):t['language'] for t in read(TASKS)['tasks'] if t['count']==50}
    assert len(labels) == 40
    now = raw_current(protocol,proof)
    assert len(now) == 2000 and set(now) == {t+(i,) for t in labels for i in range(50)}
    by = index('pairs_by_episode',lambda r:(r['baseline'],)+key(r))
    table = index('paired',lambda r:(r['baseline'],r['scope']))
    refs, old, scores = {},{},{}
    for name in REF:
        refs[name], old[name] = compare(name,history[name],protocol,now,by)
        for scope in ('all','Long'):
            result = estimate(now,refs[name],scope)
            if result is not None:
                check_fields(table.pop((name,scope)),result,(name,scope))
                scores[name+'/'+scope] = result
        print('audited',name,old[name],flush=True)
    assert not by and not table
    suites,masks,switches = by_task(now,refs,labels)
    assert sum(suites.values()) == proof['success'] and suites['libero_10'] == proof['long_success']
    assert switches == proof['switches'] and masks == proof['mask_counts']
    summary=read(OUT/'summary.json')
    assert summary['suite_success']==suites and summary['masks']==masks
    assert summary['proposal_counts']==proof['proposal_counts'] and summary['signature']==proof['signature']
    assert summary['episodes']==len(now) and summary['logical_calls']==42*sum(masks.values())
    assert summary['physical_calls']==proof['physical_calls'] and summary['violations']==0
    assert summary['deployment_sha256']==digest(R/'plans/deployment.json')
    order=lambda r:(r['baseline'],r['suite'],r['task'],r['episode'])
    gaps=[x for t in old.values() for x in t.get('mismatched',[])]
    assert sorted(gaps,key=order)==sorted(summary['pair_gaps'],key=order)
    assert len(summary['pairs'])==len(scores)
    for row in summary['pairs']:
        name=row['baseline']+'/'+row['scope']
        check_fields(row,scores[name],('summary',name))
    check_aggregates(now,refs,summary)
    files = [OUT/(n+'.csv') for n in CSV] + [OUT/'summary.json',R/'plans/waves.json',R/'checks/history.json',R/'checks/waves_audit.json']
    return dict(status='PASS',auditor=digest(Path(__file__)),episodes=len(now),tasks=len(labels),success=sum(suites.values()),
                long=suites['libero_10'],suite_success=suites,history=old,pairs=scores,switches=switches,masks=masks,
                requests=sum(masks.values()),files={str(p.relative_to(R)):digest(p) for p in files},
                bootstrap=dict(seed=42,replicates=NBOOT,unit='episode pairs within each task'))


def main():
    assert Path.cwd() == R and sys.argv[1:] in ([],['--readonly'])
    report = build()
    if '--readonly' not in sys.argv and not CHECK.exists():
        tmp = CHECK.with_name('.'+CHECK.name+'.'+uuid.uuid4().hex+'.tmp')
        with tmp.open('x',encoding='utf-8') as f:
            json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        assert read(tmp) == report
        os.replace(tmp,CHECK)
        fd = os.open(CHECK.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    assert read(CHECK) == report
    print('pair tables PASS', report['episodes'],report['tasks'],report['requests'],len(report['pairs']),flush=True)


if __name__ == '__main__':
    main()
