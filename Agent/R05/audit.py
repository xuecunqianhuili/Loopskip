#!/usr/bin/env python3
"""CPU-only R05 verification. Source env.sh "" first, or use the easywam interpreter.

python audit.py history    recheck R04 E1/E2/E3 and write only to R05
python audit.py A          recheck a completed new group, combine validated cached predecessors
python audit.py all        recheck all completed groups from native sources

No working group is inspected before the real scheduler exits.
"""
import argparse
import re
import math
import struct
from datetime import datetime,timezone,timedelta
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Auditing requires assertions, remove python -O")
R = Path(__file__).resolve().parent
F = R.parent/'FullEval'
PROJECT = R.parents[1]
sys.path.insert(0,str(R))
import stats
v = runpy.run_path(str(F/'verify.py'))          # hides GPU and uses query_only SQLite
compare, decode, limits = v['compare'], v['decode'], v['LIMIT']
assert stats.DEPTH == v['DEPTH']
TASKS = [(s,t) for s in limits for t in range(10)]
STATES = list(range(50))
HIST = ('E1','E2','E3')
PREV = R.parent/'R04'
MODES = dict(E1='6', E2='4', E3='router')
VERSION = '0.8.1.dev3+ga7d3f9d7f'
STUDENT = 'e61cacd7ad90f188fdf98ea9d2353d0bbf5d1f62a1a2f83680cd01fe5c1cc473'
JOINT = '8555c50cb221e9c7d78a794aef03baac3e3afe6ef01afb091eba501444acd961'
EXPECTED = dict(E1=[486,495,490,452],E2=[487,495,483,451],E3=[488,494,486,445])
BEIJING = timezone(timedelta(hours=8))

def read(path):
    return decode(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(4<<20),b''):
            h.update(part)
    return h.hexdigest()


def save(path,obj):
    path = R/path
    tmp = path.with_suffix(f'.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        if path.suffix=='.csv':
            cols = dict.fromkeys(k for row in obj for k in row)
            w = csv.DictWriter(f,fieldnames=list(cols))
            w.writeheader()
            for row in obj:
                w.writerow({k:json.dumps(x,sort_keys=True,allow_nan=False) if isinstance(x,(list,dict)) else x
                            for k,x in row.items()})
        else:
            json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
    tmp.replace(path)


def load_plan(root,name):
    path = root/'plans'/f'{name}.json'
    checks = [s.split() for s in (root/'raw/plan.sha256').read_text().splitlines() if s.strip()]
    digest = sha(path)
    assert [h for key,h in checks if key==name]==[digest],path
    plan = read(path)
    mode = plan['mode']
    router = mode=='router'
    E,N = plan['E'],plan['N']
    assert isinstance(E,int) and 2<=E<=32 and isinstance(N,int) and N>=1
    assert router or mode in [str(i) for i in range(7)]
    if name in HIST:
        assert (E,N,mode)==(10,2,MODES[name])
        assert digest==read(PREV/'manifest.json')['evaluations'][name]['plan_sha256']
    else:
        assert plan['pool_prefix']==10
        if name in ('A','B'):
            assert (mode,E,N,plan['parent'])==('router',*( (5,2) if name=='A' else (10,5) ),'E3')
    compare(plan,dict(name=name,H=32,seed=42,step=21700,settling=30,fixed_noise=True,graphs=False,
        ema=True,harness=VERSION,max_batch_size=4,batch_wait_ms=15,envs_per_gpu=4),name)
    if name in (*HIST,'A','B'):
        assert plan['video_mode']==('auto' if router else 'full30')
    argv = plan['argv']
    for key,value in [('mode',mode),('video-mode',plan['video_mode']),('tag',name),
                      ('out',str(root/'results'/name)),('steps',str(N)),('seed','42'),('trials','50')]:
        assert argv[argv.index('--'+key)+1]==value,(name,key)
    assert not {'--rolling-noise','--official','--max-steps'} & set(argv)
    assert plan['student_sha256']==STUDENT
    if router:
        compare(plan,dict(epsilon=[.08,.16],video_threshold=.12),name)
        assert plan['router'] and plan['router_sha256']==JOINT
    else:
        assert not plan.get('router') and not plan.get('router_sha256') and '--router' not in argv
    for key,field in [('checkpoint','student_sha256'),('router','router_sha256')]:
        if plan.get(key):
            target = Path(plan[key]).resolve()
            candidates = [h for k,h in plan['weights'].items() if (PROJECT/k).resolve()==target]
            assert candidates==[plan[field]],(name,key)
            assert argv[argv.index('--'+key)+1]==plan[key]
    jobs = {(j['suite'],j['task']):j for j in plan['tasks']}
    assert set(jobs)==set(TASKS) and len(plan['tasks'])==len({j['eval_id'] for j in jobs.values()})==40
    for (s,t),j in jobs.items():
        assert j['episodes']==STATES and j['max_steps']==limits[s]
    return plan,jobs,digest


# Same native checks as FullEval, but preserve an absent hash as unpaired.
check,finite,digest,jerk = (v[k] for k in ('check','finite','digest','jerk'))
def read_steps(db, row, meta, prefix):
    """Validate native SQL evidence first, without using task JSON or baseline success."""
    success, n = row["status"] == "success", row["steps"]
    check(1 <= n <= meta["limit"] and (success or n == meta["limit"]), f"steps={n}")
    check(finite(row["elapsed_sec"]) and row["elapsed_sec"] >= 0, "elapsed_sec")
    compare(decode(row["context"]), dict(suite=meta["suite"], task_id=meta["task"],
            episode_idx=row["episode_id"], task_idx=0, name=row["task_name"]), "context")
    metrics = decode(row["metrics"])

    check(metrics["task_name"] and row["task_name"], "missing task name")
    fields, actions, points = [], [], {}
    for i, (j, body) in enumerate(db.execute(
            "SELECT step_id,fields FROM step_rows WHERE sid=? AND eid=? ORDER BY step_id",
            (row["sid"], row["eid"]))):
        check(i == j and i < n, f"step_id {j} expected {i}")
        f = decode(body)
        a, state = f["action"], f["state"]
        final = i == n-1 and success
        check(f["done"] is final and f["success"] is final and finite(f["reward"])
              and f["reward"] == int(final), f"terminal, reward or success at {i}")
        check(len(a) == 7 and len(state) == 8 and all(map(finite, a+state))
              and a[-1] in (-1., 0., 1.), f"command/state at {i}")
        check(list(struct.unpack("<7f", struct.pack("<7f", *a))) == a, f"float32 action at {i}")
        if i % prefix == 0:
            delta = 0. if i == 0 else math.dist(fields[i-1]["state"][-2:], fields[i-2]["state"][-2:])
            points[i] = (a[-1], round(delta, 5))
        fields.append(dict(step=i, **f))
        actions.append(a)
    check(len(actions) == n, f"step_rows={len(actions)} expected {n}")
    compare(metrics, dict(success=success, action_sha256=digest(b"".join(struct.pack("<7f", *a)
            for a in actions)), jerk_2nd_mse=jerk(actions, 2), jerk_3rd_mse=jerk(actions, 3)), "metrics")
    return metrics, points, fields


def native(path,uid,s,t,E):
    """Verify every simulation step, environment signal, export and command digest."""
    cap = limits[s]
    rows, errors = {}, []
    with closing(v['sqlite_readonly'](path)) as db:
        assert db.execute('pragma quick_check').fetchall()[0][0]=='ok',path
        run, = db.execute('select * from run_metadata')
        assert run['eval_id']==uid
        meta, = db.execute('select * from eval_metadata')
        safe = f'ResumeBenchmark_{s}_task{t:02d}'
        key = uid+'-'+safe
        assert meta['eval_id']==key and meta['safe_name']==safe
        params = dict(suite=s,task_id=t,seed=42,prefix=E,max_steps=cap,fast_render=True)
        compare(decode(meta['metadata']),dict(harness_version=VERSION,mode='sync',
            render=dict(requested='gpu'),server_info=dict(harness_version=VERSION),
            config=dict(mode='sync',max_steps=cap,episodes_per_task=50,
                        recording=dict(record_step=True),params=params)),key)
        shard, = db.execute('select * from eval_shards')
        compare(dict(shard),dict(eval_id=key,shard_id=0,num_shards=1,complete=1),key)
        queue = list(db.execute('select * from work_queue order by item'))
        assert [r['item'] for r in queue]==STATES
        assert all(r['done']==1 and r['task_idx']==r['shard_id']==0 and r['eval_id']==key for r in queue)
        orphan = db.execute('select count(*) from step_rows s where not exists '
            '(select 1 from episode_results e where s.sid=e.sid and s.eid=e.eid)').fetchone()[0]
        assert orphan==0,(path,orphan)
        check_meta = dict(suite=s,task=t,limit=cap,safe_name=safe)
        for r in db.execute('select * from episode_results order by rowid'):
            i = r['episode_id']
            assert r['eval_id']==key and i in STATES and i not in rows,(path,i)
            if r['status']=='error':
                errors.append(i)
                continue
            assert r['status'] in ('success','fail') and not r['failure_reason'] and not r['failure_detail']
            m,points,fields = read_steps(db,r,check_meta,E)
            v['check_export'](path,r,check_meta,fields)
            actions = [struct.pack('<7f',*f['action']) for f in fields]
            hashes = {k:digest(b''.join(actions[k:k+E])) for k in range(0,len(actions)-E+1,E)}
            rows[i] = (r,m,points,stats.motion(fields,E),hashes)
        assert sorted(rows)==STATES,(path,'missing',set(STATES)-rows.keys())
        assert set(errors)<=rows.keys()
    agg_path = path.parent/(safe+'_aggregate.json')
    agg = read(agg_path)
    compare(agg,dict(benchmark=safe,mode='sync',harness_version=VERSION,eval_id=key,seed=42),key)
    assert not agg.get('partial') and not agg.get('queue_unfinished')
    group, = agg['tasks']
    # The native exporter retains the final committed row for each work item.
    # Verify that every such row is the sole valid result for that initial state.
    by_eid = {x['eid']:x for x in group['episodes']}
    assert len(by_eid)==len(group['episodes'])==50
    for i,(r,m,*_) in rows.items():
        compare(by_eid[r['eid']],dict(episode_id=i,sid=r['sid'],suite=s,task_id=t,episode_idx=i,
            task_idx=0,name=r['task_name'],metrics=m,steps=r['steps'],elapsed_sec=r['elapsed_sec']),key)
    rate = sum(m['success'] for _,m,*_ in rows.values())/50
    compare(group,dict(num_episodes=50,mean_success=rate),key)
    compare(agg,dict(num_episodes_total=50,mean_success=rate),key)
    assert agg['num_errors']==0
    return rows,errors,agg_path


def finish_args(out,plan,cfg):
    # prepare_run initializes the simulator and rewrites its config.yaml. The
    # identical run_config from all 40 tasks already contains every option that
    # ev.finish consumes. Use it directly to keep evaluation artifacts read-only.
    params = dict(cfg,run_config=cfg,suites=list(limits),tasks=list(range(10)),
                  out=str(out),checkpoint=plan['checkpoint'],router=plan.get('router'))
    return argparse.Namespace(**params)


def summary_for(out,plan,cfg):
    p = out/'summary.json'
    if not p.exists():
        assert out.parent==R/'results' and plan['name'] not in HIST
        original = Path.cwd()
        sys.path.insert(0,str(R/'work'))
        try:
            os.chdir(R/'work')
            from loopskip.wam import eval_libero as ev
            args = finish_args(out,plan,cfg)
            assert not args.official and ev.SETTLING_STEPS==30 and ev.MAX_STEPS==limits
            ev.finish(args)
        finally:
            os.chdir(original)
            sys.path.pop(0)
    return read(p),sha(p)


def events_for(root,name,config,trace):
    """Check committed requests against actual server events, keeping retries out of scores."""
    events = [e for e in map(decode,(root/'raw/events.jsonl').read_text().splitlines()) if e.get('name')==name]
    servers = {e['pid']:e for e in events if e['event']=='serve'}
    end = {e['pid']:e for e in events if e['event']=='released'}
    tasks = {(e['pid'],e['eval_id']) for e in events if e['event']=='assign'}
    extras = sum(e['event']=='exception' for e in events)
    for x in servers.values():
        assert x['config']==config, (name,x['pid'])
    counts = Counter()
    calls = defaultdict(set)
    for r in trace:
        pid = r['server_pid']
        assert pid in servers and (pid,r['eval_id']) in tasks
        assert servers[pid]['t']<=r['end']<=end.get(pid,{}).get('t',float('inf'))
        counts[pid]+=1
        calls[pid].add(r['batch_call'])
    for pid in counts.keys() & end.keys():
        assert counts[pid]<=end[pid]['requests'] and max(calls[pid])<=end[pid]['calls']
    return dict(server_count=len(servers),exceptions=extras,
        unclosed_servers=sorted(servers.keys()-end.keys()),
        peak_mib=round(max((e.get('peak',0) for e in events),default=0)/2**20,3),
        devices=sorted({s['device'] for s in servers.values()}),
        server_elapsed_s=round(max(e['t'] for e in events)-min(e['t'] for e in events),3))


def all_runs(root):
    return [read(path) for path in sorted((root/'raw').glob('run_*.json'))]


def timing(root,name):
    runs = [r for r in all_runs(root) if r['name']==name]
    assert runs and runs[-1].get('end') and runs[-1].get('exit_code')==0, (name,'not complete')
    assert all(set(map(int,r['physical']))<=set(range(7)) for r in runs)
    begin,end = runs[0]['started'],runs[-1]['end']
    durations = [x.get('elapsed_s') for x in runs]
    return dict(elapsed_s=round(sum(durations),3) if all(durations) else None,
                clock='controller_active',attempts=len(runs),exit_codes=[d.get('exit_code') for d in runs],
                wall_span_s=round(end-begin,3),
                start_bjt=datetime.fromtimestamp(begin,BEIJING).isoformat(timespec='seconds'),
                end_bjt=datetime.fromtimestamp(end,BEIJING).isoformat(timespec='seconds'))


def queue_check(ep,hashes,E,N):
    tr=ep['trace']
    for r in tr:
        tick=r['physical_step']
        assert re.fullmatch(r'[0-9a-f]{16}',r['obs_hash'])
        assert v['HASH'].fullmatch(r['submitted_sha256'])
        assert r['steps_executed']==N and r['queue_prefix']==E and r['pool_prefix']==10
        if tick in hashes:
            assert hashes[tick]==r['submitted_sha256'],(ep['episode'],tick,'command queue SHA')
        else:
            assert ep['success'] and tick==tr[-1]['physical_step'] and 0<ep['steps']-tick<E
    return dict(full_queue_hashes=len(hashes),truncated_final=len(tr)-len(hashes),
        changed_observations=sum(a['obs_hash']!=b['obs_hash'] for a,b in zip(tr,tr[1:])))


def audit(name):
    root = PREV if name in HIST else R
    clock = timing(root,name)
    out,data = root/'results'/name,root/'recordings'/name
    plan,jobs,plan_digest = load_plan(root,name)
    E,N = plan['E'],plan['N']
    assert len(list(out.glob('*/task*.json')))==len(list(data.rglob('*.sqlite')))==40,name
    entries,taskrows,episodes,trace,taskstats = [],[],{},[],{}
    cfg = None
    seen = set()
    trace_paths = set()
    queue_counts=Counter()
    for s,t in TASKS:
        d = data/s/f'task{t:02d}'
        path = out/s/f'task{t:02d}.json'
        q = read(path)
        uid = jobs[s,t]['eval_id']
        db = d/f'recording-{uid}.sqlite'
        rows,errors,agg = native(db,uid,s,t,E)
        wins = sum(m['success'] for _,m,*_ in rows.values())
        cfg = cfg or q['run_config']
        assert q['run_config']==cfg,uid
        compare(cfg,dict(official=False,seed=42,steps=N,trials=50,rolling_noise=False,
                         max_steps=None,backend='eager',mode=plan['mode'],video_mode=plan['video_mode'],
                         decision_mode='error_threshold',epsilon=[.08,.16],video_threshold=.12,tag=name),uid)
        for key in ['checkpoint','router']:
            resolved = str(Path(plan[key]).resolve()) if plan.get(key) else None
            assert (cfg[key][0] if cfg[key] else None)==resolved,(uid,key)
        compare(q,dict(suite=s,seed=42,trials=50,successes=wins,task_id=t,action_horizon=32,executed_actions=E,
            evaluator=dict(eval_id=uid,framework='vla-evaluation-harness',version=VERSION,mode='sync',
                recording=str(d),envs_per_gpu=4,max_batch_size=4,batch_wait_ms=15.,
                fast_render=True,timing='batch_wall',recorded_errors=len(errors))),uid)
        assert [ep['episode'] for ep in q['episodes']]==STATES,uid
        taskstats[s,t] = v['task_stats'](q['episodes'])
        compare(q,taskstats[s,t],uid)
        task_trace = []
        for i, ep in enumerate(q['episodes']):
            row,m,points,motion,hashes = rows[i]
            eid,n = row['eid'],row['steps']
            assert eid not in seen and row['task_name']==q['instruction'],eid
            assert m['task_name']==q['evaluator']['task_name']==q['task_name']
            seen.add(eid)
            compare(ep,dict(seed=42,episode=i,steps=n,**m),eid)
            tp = d/'traces'/f'{eid}.jsonl'
            trace_paths.add(tp)
            tr = [decode(x) for x in tp.read_text().splitlines()]
            assert tr==ep['trace'],tp
            counts = v['check_trace'](ep,cfg,q['evaluator'],E,points)
            if name not in HIST:
                queue_counts.update(queue_check(ep,hashes,E,N))
            task_trace.extend(dict(r,eid=eid,eval_id=uid,suite=s) for r in tr)
            state_hash=m.get('initial_state_sha256')
            episodes[s,t,i] = dict(initial_state_sha256=state_hash if v['HASH'].fullmatch(state_hash or '') else None,
                success=int(m['success']),steps=n,replans=len(tr),eid=eid,action_sha256=m['action_sha256'],
                action_blocks=counts['action_blocks'],fast12=counts['fast12'],
                video_blocks=sum(r['video_depth'] for r in tr),**motion)
        trace.extend(task_trace)
        group = [episodes[s,t,i] for i in STATES]
        state_hashes=[e['initial_state_sha256'] for e in group if e['initial_state_sha256']]
        assert len(set(state_hashes))==len(state_hashes),(s,t,'repeated state')
        taskrows.append(dict(config=name,historical=name in HIST,suite=s,task=t,task_name=q['evaluator']['task_name'],
            instruction=q['instruction'],success=wins,valid=50,success_rate=wins/50,H=32,E=E,N=N,
            **stats.controls(group,task_trace),**stats.profile(task_trace)))
        entries.append(dict(config=name,suite=s,task=t,eval_id=uid,sqlite=str(db),sqlite_sha256=sha(db),
            task_json=str(path),task_json_sha256=sha(path),aggregate=str(agg),aggregate_sha256=sha(agg),
            traces=str(d/'traces'),valid=len(rows),framework_errors=len(errors),
            sql_success=wins,json_success=q['successes']))
    assert len(episodes)==len(seen)==2000
    assert len({x['eval_id'] for x in entries})==40
    groups = {s:sum(x['success'] for x in taskrows if x['suite']==s) for s in limits}
    wins = sum(groups.values())
    assert wins==sum(r['success'] for r in episodes.values())
    replans = sum(x['replans'] for x in episodes.values())
    attempt_errors = sum(r['framework_errors'] for r in entries)
    assert len(trace)==replans
    runtime = events_for(root,name,cfg,trace)
    assert set(runtime['devices'])<=set(range(7))
    details = stats.batches(trace)
    if name not in HIST:
        details.update(stats.verify_slots(trace,root,name,details))
    extra = set(data.glob('*/task*/traces/*.jsonl'))-trace_paths
    if not attempt_errors and not extra and not runtime['unclosed_servers']:
        assert not details['partial_batches'],name
    runtime['unselected_traces'] = len(extra)
    suites = {}
    for s in limits:
        tr = [r for r in trace if r['suite']==s]
        group = [ep for (u,t,i),ep in episodes.items() if u==s]
        assert len(group)==500
        suites[s] = dict(success=groups[s],valid=500,**stats.controls(group,tr),**stats.profile(tr))
    summary,summary_sha = summary_for(out,plan,cfg)
    compare(summary,v['summary_stats'](taskstats,cfg,32,E),name)
    assert summary['overall']['successes']==wins
    run = dict(config=name,historical=name in HIST,parent=plan.get('parent'),mode=cfg['mode'],H=32,E=E,N=N,
        pool_prefix=10,intervention=plan.get('intervention'),variant=plan.get('variant'),video_mode=cfg['video_mode'],
        updates=plan['step'],student_sha256=plan['student_sha256'],
        router_sha256=plan.get('router_sha256'),**groups,success=wins,valid=2000,fail=2000-wins,
        success_rate=wins/2000,delta_to_1970=wins-1970,missing=0,duplicates=0,framework_errors=attempt_errors,
        unresolved=0,**clock,**stats.controls(episodes.values(),trace),**stats.profile(trace),**details,**runtime,
        **queue_counts)
    run['dynamic'] = bool(cfg['mode']=='router' and run['route_count']>1 and run['skipped_core_steps'])
    run['policy_type'] = 'dynamic' if run['dynamic'] else 'collapsed' if cfg['mode']=='router' else 'fixed'
    run['verdict'] = ('PASS' if run['dynamic'] else 'FIXED_PASS') if wins>=1970 else 'FAIL'
    if run['elapsed_s']:
        run['episodes_h'] = round(7200000/run['elapsed_s'],2)
    run['wall_episodes_h'] = round(7200000/run['wall_span_s'],2)
    if name in HIST:
        assert list(groups.values())==EXPECTED[name]
        baseline=read(PREV/'audit.json')[name]['master']
        for key in ('replans','action_blocks','video_blocks','core_blocks','physical_steps','total_ms','p95_ms','batches'):
            assert run[key]==baseline[key],(name,key)
    else:
        assert run['full_queue_hashes']+run['truncated_final']==replans
    info = dict(master=run,plan_sha256=plan_digest,summary=str(out/'summary.json'),summary_sha256=summary_sha,
                tasks=len(entries),unique=len(episodes),suites=suites,routes=stats.route_table(name,trace))
    return info,entries,taskrows,episodes


def checked(name):
    path=R/f'raw/verified_{name}.json'
    info,entries,taskrows,episodes=audit(name)
    item=dict(info=info,entries=entries,tasks=taskrows,
              episodes=[[s,t,i,x] for (s,t,i),x in episodes.items()])
    save(path,item)
    save(f'raw/audit_{name}.json',info)
    print(name,{k:info['master'][k] for k in ('valid','success','replans','action_per_control','elapsed_s','verdict')},flush=True)
    return info,entries,taskrows,episodes


def cached(name):
    p=R/f'raw/verified_{name}.json'
    if not p.is_file():
        return checked(name)
    data=read(p)
    info=data['info']
    plan,jobs,h=load_plan(PREV if name in HIST else R,name)
    assert info['plan_sha256']==h and info['master']['config']==name
    assert len(data['episodes'])==2000
    return info,data['entries'],data['tasks'],{(s,t,i):v for s,t,i,v in data['episodes']}


def all_tables(by_name):
    assert len({x['eval_id'] for _,entries,_,_ in by_name.values() for x in entries})==40*len(by_name)
    order = list(by_name)
    report = {name:by_name[name][0] for name in order}
    pairs,totals,taskpairs = [],[],[]
    for a,b in combinations(order,2):
        rows,summary = stats.pair(a,b,by_name[a][3],by_name[b][3],limits)
        pairs.extend(rows)
        totals.extend(summary)
        for s,t in TASKS:
            items=[r for r in rows if (r['suite'],r['task'])==(s,t)]
            assert len(items)==50
            before=sum(r['base_success'] for r in items)
            after=sum(r['new_success'] for r in items)
            counts=Counter(r['pair'] for r in items)
            taskpairs.append(dict(baseline=a,candidate=b,suite=s,task=t,
                base_success=before,new_success=after,net=after-before,
                **{k:counts[k] for k in ('both_success','new_failure','rescue','both_fail','unmatched')}))
    assert len({report[k]['master']['student_sha256'] for k in order})==1
    for name in order:
        r=report[name]['master']
        if name in HIST:
            continue
        for tag,baseline in [('parent',r['parent']),('E3','E3'),('E1','E1')]:
            row,=[x for x in totals if (x['baseline'],x['candidate'],x['suite'])==(baseline,name,'total')]
            for k in ('net','new_failure','rescue','unmatched','both_fail','both_success','without_top','evidence'):
                r[f'{tag}_{k}']=row[k]
    report.update(paired=totals,verification_source=sha(F/'verify.py'),audit_sha256=sha(Path(__file__)),
        stats_sha256=sha(R/'stats.py'),definitions={
        'action_blocks':'按规划样本累计实际选挡的动作层，每个去噪步含共享首层一次。在线校验各槽调用数和 K/V 映射。',
        'action_per_step':'单个去噪步的平均动作层数。每次规划统计见 action_per_plan。',
        'action_per_control':'动作层数除以实际执行控制步总数，含最后未完整执行前缀的整次规划计算量，排除稳定空动作。',
        'video_per_control':'预填充视觉层数除以实际控制步总数。视觉与动作层并非等成本。',
        'core_blocks':'动作专家共享循环核心层的样本调用次数，不计首尾段。',
        'grouped_calls':'按同一模型服务批次及视觉深度合批，每去噪步共享首层，之后按该步实际挡位分别执行尾部。部分批缺失时留空。',
        'total_ms':'按实际请求加权的 predict_many 整批墙钟毫秒，含冷启动，不含排队、环境和网络。',
        'batch_ms':'按实际批次去重后的平均整批墙钟毫秒。p50、p95、p99 按请求加权。',
        'elapsed_s':'各次真实控制器运行时长之和。wall_span_s 为首轮开始到最后一次结束，包含恢复间隔。',
        'paired':'按套件、任务、初态及稳定后 SHA-256 完全匹配。未匹配含哈希缺失和不符两列。',
        'evidence':'整组正净增 >2 且减去贡献最大任务仍正标 follow。该标记不表达显著性。',
        'monotone_affected_steps':'按已观测序列计算当前挡小于同规划前面最大挡的步数。没有模拟改挡后的轨迹。',
        'motion':'相邻已执行动作前三维平移增量指令差的欧氏范数；boundary 为重规划交界，inner 为其余位置。',
        'historical':'E1、E2、E3 为 R04 的只读历史记录。空白表示没有该同口径记录。',
        'dynamic':'实际出现多种动作路径且有跳层，并使用 Router。固定策略达标单列。'})
    return {'runs.csv':[report[k]['master'] for k in order],
            'tasks.csv':[r for k in order for r in by_name[k][2]],
            'routes.csv':[r for k in order for r in report[k]['routes']],
            'raw_index.csv':[r for k in order for r in by_name[k][1]],
            'paired.csv':pairs,'pair_summary.csv':totals,'task_pairs.csv':taskpairs,'audit.json':report}


def publish(by_name):
    tables=all_tables(by_name)
    for file,obj in tables.items():
        save(file,obj)
    rows=read_csv('runs.csv')
    assert len(rows)==len(by_name)
    for name,row in zip(by_name,rows):
        info,entries,tasks,_=by_name[name]
        assert row['config']==name
        assert int(row['success'])==sum(x['sql_success'] for x in entries)==sum(x['success'] for x in tasks)
        assert int(row['valid'])==sum(x['valid'] for x in entries)==2000
        assert all(int(row[s])==sum(x['json_success'] for x in entries if x['suite']==s) for s in limits)
    print('verified',list(by_name),flush=True)


def read_csv(filename):
    with (R/filename).open() as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',help='history, all, tables, or one completed R05 ID')
    name=parser.parse_args().name
    assert re.fullmatch('[A-Za-z0-9_-]+',name)
    if name=='history':
        historical={key:checked(key) for key in HIST}
        if not (R/'runs.csv').exists() or len(read_csv('runs.csv'))<=3:
            publish(historical)
        return
    finished={}
    for m in all_runs(R):
        finished[m['name']]=m
    complete=[key for key,m in finished.items() if m.get('exit_code')==0 and m.get('end') and (R/'plans'/f'{key}.json').is_file()]
    if name not in ('all','tables') and name not in complete:
        raise SystemExit(f'Await a completed R05 run before auditing {name}')
    if any(not m.get('end') and Path(f"/proc/{m['controller']}").exists() for m in finished.values()):
        raise SystemExit('Controller is still running, defer the audit')
    by_name={k:checked(k) if name=='all' or k==name else cached(k) for k in (*HIST,*complete)}
    publish(by_name)


if __name__=='__main__':
    main()
