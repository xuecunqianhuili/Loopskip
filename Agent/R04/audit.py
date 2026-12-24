#!/usr/bin/env python3
"""CPU-only verification of complete runs. Use source env.sh, then python "$R/audit.py" P1.
Use "all" after all four groups. "history" is a read-only self-test. Never launch inference.
Input artifacts are read-only. A missing R04 summary is built with the evaluator after all
40 native databases, exports, traces and task JSONs have passed the episode-level checks.
"""
import argparse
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
R04 = ('P1','E1','E2','E3')
HIST = ('j32','Ka4')
MODES = dict(P1='6', E1='6', E2='4', E3='router', j32='router')
VERSION = '0.8.1.dev3+ga7d3f9d7f'
J32 = 'c6eebce36a8f9e53bcb1008b46a480a07af4cc47a3503ed7ed814e96465e49aa'
JOINT = '73c4923781d8d6b015bcfc8d9ec514afb29fd47f94a8d95e4647f28bc8a13a29'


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
    router = MODES[name]=='router'
    compare(plan,dict(name=name,H=32,E=10,N=2,seed=42,settling=30,fixed_noise=True,graphs=False,
        ema=True,harness=VERSION,max_batch_size=4,batch_wait_ms=15,envs_per_gpu=4,
        video_mode='auto' if router else 'full30'),name)
    argv = plan['argv']
    for key,value in [('mode',MODES[name]),('video-mode',plan['video_mode']),('tag',name),
                      ('out',str(root/'results'/name)),('steps','2'),('seed','42'),('trials','50')]:
        assert argv[argv.index('--'+key)+1]==value,(name,key)
    assert not {'--rolling-noise','--official','--max-steps'} & set(argv)
    assert v['HASH'].fullmatch(plan['student_sha256'])
    assert (plan['student_sha256']==J32)==(name in ('P1','j32'))
    if router:
        compare(plan,dict(epsilon=[.08,.16],video_threshold=.12),name)
        assert plan['router'] and v['HASH'].fullmatch(plan['router_sha256'])
        assert (plan['router_sha256']==JOINT)==(name=='j32')
    else:
        assert not plan.get('router') and not plan.get('router_sha256') and '--router' not in plan['argv']
    for key,field in [('checkpoint','student_sha256'),('router','router_sha256')]:
        if plan.get(key):
            target = Path(plan[key]).resolve()
            candidates = [h for k,h in plan['weights'].items() if (PROJECT/k).resolve()==target]
            assert candidates==[plan[field]],(name,key)
            assert plan['argv'][plan['argv'].index('--'+key)+1]==plan[key]
    jobs = {(j['suite'],j['task']):j for j in plan['tasks']}
    assert set(jobs)==set(TASKS) and len(plan['tasks'])==len({j['eval_id'] for j in jobs.values()})==40
    for (s,t),j in jobs.items():
        assert j['episodes']==STATES and j['max_steps']==limits[s]
    return plan,jobs,digest


def native(path,uid,s,t,official):
    """Recompute every success, max-step failure, environment step and action digest from SQL."""
    cap = limits[s]
    rows, errors = {}, []
    with closing(v['sqlite_readonly'](path)) as db:
        assert db.execute('pragma quick_check').fetchall()[0][0]=='ok',path
        run, = db.execute('select * from run_metadata')
        assert run['eval_id']==uid
        meta, = db.execute('select * from eval_metadata')
        safe = ('WAMBenchmark' if official else 'ResumeBenchmark')+f'_{s}_task{t:02d}'
        key = uid+'-'+safe
        assert meta['eval_id']==key and meta['safe_name']==safe
        params = dict(suite=s,task_id=t,seed=42,prefix=10,max_steps=cap)
        if not official:
            params['fast_render'] = True
        compare(decode(meta['metadata']),dict(harness_version=VERSION,mode='sync',
            render=dict(requested='gpu'),server_info=dict(harness_version=VERSION),
            config=dict(mode='sync',max_steps=cap,episodes_per_task=50,
                        recording=dict(record_step=True),params=params)),key)
        shard, = db.execute('select * from eval_shards')
        compare(dict(shard),dict(eval_id=key,shard_id=0,num_shards=1,complete=1),key)
        queue = list(db.execute('select * from work_queue order by item'))
        if queue or not official:     # Historical Ka4 predates the durable queue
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
            m,points,fields = v['read_steps'](db,r,check_meta,10)
            v['check_export'](path,r,check_meta,fields)
            grip = [f['action'][-1] for f in fields]
            flips = sum(a!=b for a,b in zip(grip,grip[1:]))
            rows[i] = (r,m,points,flips)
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
    for i,(r,m,_,_) in rows.items():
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
        assert out.parent==R/'results' and plan['name'] in R04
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


def timing(name):
    if name=='Ka4':
        return {}
    if name=='j32':
        return dict(elapsed_s=read(F/'raw/j32_verified.json')['duration'],clock='first_load_to_last_release')
    runs = [d for d in map(read,sorted((R/'raw').glob('run_*.json'))) if d.get('name')==name]
    if not runs:
        return {}
    finished = [d for d in runs if d.get('end') and d.get('elapsed_s')]
    elapsed = round(sum(d['elapsed_s'] for d in finished),3)
    return dict(elapsed_s=elapsed if len(finished)==len(runs) else None,
                clock='controller_active',attempts=len(runs),exit_codes=[d.get('exit_code') for d in runs],
                wall_span_s=round(max(d['end'] for d in finished)-min(d['started'] for d in runs),3)
                        if finished and runs[-1].get('end') else None)


def audit(name):
    official = name=='Ka4'
    root = F if name=='j32' else R
    if official:
        out = v['REF']
        data = PROJECT/'outputs/wam_runs/harness'/out.name
        plan,jobs,digest = {},{},None
    else:
        out,data = root/'results'/name,root/'recordings'/name
        plan,jobs,digest = load_plan(root,name)
        if name in R04:
            compare(plan,dict(mode=MODES[name],step=4340 if name=='P1' else 21700),name)
    assert len(list(out.glob('*/task*.json')))==len(list(data.rglob('*.sqlite')))==40,name
    entries,taskrows,episodes,trace,taskstats = [],[],{},[],{}
    cfg = None
    seen = set()
    trace_paths = set()
    for s,t in TASKS:
        d = data/s/f'task{t:02d}'
        path = out/s/(f'task{t}.json' if official else f'task{t:02d}.json')
        q = read(path)
        uid = q['evaluator']['eval_id'] if official else jobs[s,t]['eval_id']
        db = d/f'recording-{uid}.sqlite'
        rows,errors,agg = native(db,uid,s,t,official)
        wins = sum(m['success'] for _,m,*_ in rows.values())
        cfg = cfg or q['run_config']
        assert q['run_config']==cfg,uid
        compare(cfg,dict(official=official,seed=42,steps=2,trials=50,rolling_noise=False,
                         max_steps=None,backend='eager'),uid)
        compare(q,dict(suite=s,seed=42,trials=50,successes=wins,
            evaluator=dict(eval_id=uid,framework='vla-evaluation-harness',version=VERSION,mode='sync')),uid)
        assert [ep['episode'] for ep in q['episodes']]==STATES,uid
        if official:
            compare(cfg,dict(action_loops=4,router=None),uid)
            assert q['task']==t
        else:
            compare(cfg,dict(mode=MODES[name],video_mode=plan['video_mode'],decision_mode='error_threshold',
                             epsilon=[.08,.16],video_threshold=.12,tag=name),uid)
            for key in ['checkpoint','router']:
                resolved = str(Path(plan[key]).resolve()) if plan.get(key) else None
                assert (cfg[key][0] if cfg[key] else None)==resolved,(uid,key)
            compare(q,dict(task_id=t,action_horizon=32,executed_actions=10,
                evaluator=dict(recording=str(d),envs_per_gpu=4,max_batch_size=4,batch_wait_ms=15.,
                    fast_render=True,timing='batch_wall',recorded_errors=len(errors))),uid)
            taskstats[s,t] = v['task_stats'](q['episodes'])
            compare(q,taskstats[s,t],uid)
        task_trace = []
        for i, ep in enumerate(q['episodes']):
            row,m,points,flips = rows[i]
            eid,n = row['eid'],row['steps']
            assert eid not in seen and row['task_name']==q['instruction'],eid
            assert m['task_name']==q['evaluator']['task_name']
            seen.add(eid)
            compare(ep,dict(seed=42,episode=i,steps=n,**m),eid)
            detail = {}
            if official:
                assert [r['physical_step'] for r in ep['trace']]==list(range(0,n,10))
                assert all((r['gripper_cmd'],r['contact_delta'])==points[r['physical_step']] for r in ep['trace'])
            else:
                assert m['task_name']==q['task_name']
                tp = d/'traces'/f'{eid}.jsonl'
                trace_paths.add(tp)
                tr = [decode(x) for x in tp.read_text().splitlines()]
                assert tr==ep['trace'],tp
                check = v['check_trace'](ep,cfg,q['evaluator'],10,points)
                detail = dict(action_blocks=check['action_blocks'],fast12=check['fast12'])
                task_trace.extend(dict(r,eid=eid,eval_id=uid,suite=s) for r in tr)
            episodes[s,t,i] = dict(initial_state_sha256=m['initial_state_sha256'],success=int(m['success']),
                steps=n,replans=len(ep['trace']),gripper_flips=flips,eid=eid,action_sha256=m['action_sha256'],**detail)
        trace.extend(task_trace)
        group = [episodes[s,t,i] for i in STATES]
        assert len({e['initial_state_sha256'] for e in group})==50,(s,t,'repeated state')
        taskrows.append(dict(config=name,historical=name in HIST,suite=s,task=t,task_name=q['evaluator']['task_name'],
            instruction=q['instruction'],success=wins,valid=50,success_rate=wins/50,
            physical_steps=sum(x['steps'] for x in group),replans=sum(x['replans'] for x in group),
            **stats.profile(task_trace)))
        entries.append(dict(config=name,suite=s,task=t,eval_id=uid,sqlite=str(db),sqlite_sha256=sha(db),
            task_json=str(path),task_json_sha256=sha(path),aggregate=str(agg),aggregate_sha256=sha(agg),
            traces=str(d/'traces') if not official else '',valid=len(rows),framework_errors=len(errors),
            sql_success=wins,json_success=q['successes']))
    assert len(episodes)==len(seen)==2000
    assert len({x['eval_id'] for x in entries})==40
    groups = {s:sum(x['success'] for x in taskrows if x['suite']==s) for s in limits}
    wins = sum(groups.values())
    assert wins==sum(r['success'] for r in episodes.values())
    replans = sum(x['replans'] for x in episodes.values())
    attempt_errors = sum(r['framework_errors'] for r in entries)
    runtime,details,suites = {},{},{}
    if not official:
        assert len(trace)==replans
        runtime = events_for(root,name,cfg,trace)
        details = stats.batches(trace)
        extra = set(data.glob('*/task*/traces/*.jsonl'))-trace_paths
        if not attempt_errors and not extra and not runtime['unclosed_servers']:
            assert not details['partial_batches'],name
        runtime['unselected_traces'] = len(extra)
        for s in limits:
            tr = [r for r in trace if r['suite']==s]
            suites[s] = dict(replans=len(tr),**stats.profile(tr))
    summary,summary_sha = summary_for(out,plan,cfg)
    if official:
        assert Path(cfg['checkpoint'][0])==(PROJECT/summary['checkpoint']).resolve()
        assert list(groups.values())==[490,495,489,448]
        compare(summary,dict(seed=42,action_loops=4,steps=2,average=wins/2000,suites={
            s:dict(successes=groups[s],trials=500,success_rate=groups[s]/500,
                   per_task=[r['success_rate'] for r in taskrows if r['suite']==s]) for s in limits}),name)
    else:
        compare(summary,v['summary_stats'](taskstats,cfg,32,10),name)
        assert summary['overall']['successes']==wins
        if name=='j32':
            assert list(groups.values())==[483,495,480,423]
            ref = read(F/'raw/j32_verified.json')
            assert replans==ref['requests'] and details['batches']==ref['calls']
            assert Counter('%s/%s'%tuple(x['action_gears']) for x in trace)==ref['route_counts']
    run = dict(config=name,historical=name in HIST,mode='official_Ka4' if official else cfg['mode'],
        video_mode=None if official else cfg['video_mode'],updates=None if official else plan.get('step',4340),
        student_sha256=plan.get('student_sha256'),router_sha256=plan.get('router_sha256'),
        **groups,success=wins,valid=2000,fail=2000-wins,success_rate=wins/2000,
        delta_to_1970=wins-1970,verdict='PASS' if wins>=1970 else 'FAIL',missing=0,duplicates=0,
        framework_errors=attempt_errors,unresolved=0,physical_steps=sum(x['steps'] for x in episodes.values()),
        replans=replans,**timing(name),**stats.profile(trace),**details,**runtime)
    if run.get('elapsed_s'):
        run['episodes_h'] = round(7200000/run['elapsed_s'],2)
    info = dict(master=run,plan_sha256=digest,summary=str(out/'summary.json'),summary_sha256=summary_sha,
                tasks=len(entries),unique=len(episodes),suites=suites,routes=stats.route_table(name,trace))
    return info,entries,taskrows,episodes


def all_tables(by_name):
    assert len({x['eval_id'] for _,entries,_,_ in by_name.values() for x in entries})==40*len(by_name)
    order = [name for name in (*R04,*HIST) if name in by_name]
    report = {name:by_name[name][0] for name in order}
    pairs,totals = [],[]
    for a,b in combinations([*reversed(HIST),*(k for k in R04 if k in report)],2):
        rows,summary = stats.pair(a,b,by_name[a][3],by_name[b][3],limits)
        pairs.extend(rows)
        totals.extend(summary)
    if 'P1' in report:
        assert len({report[name]['master']['student_sha256'] for name in ('E1','E2','E3')})==1
        assert report['P1']['master']['student_sha256']==report['j32']['master']['student_sha256']
    report.update(paired=totals,verification_source=sha(F/'verify.py'),audit_sha256=sha(Path(__file__)),
        stats_sha256=sha(R/'stats.py'),definitions={
        'action_blocks':'按样本累计实际执行的动作层，每步含共享首层一次。R04 在线逐批校验 _run_slot 调用数和 K/V 索引。',
        'core_blocks':'按样本累计动作共享循环核心层的执行次数，去除首尾块。',
        'video_blocks':'按实际视觉路径累计每个样本的预填充层数，每次规划只计一次。',
        'grouped_calls':'依据批记录和 batched.dispatch 复算的模块调用次数，同批同视觉路径共用首层，再按挡位合批计算尾层。缺少批内同伴时留空。',
        'total_ms':'按每次规划加权的 predict_many 整批墙钟毫秒，含冷启动，不含排队、环境和网络。分段时间受 CUDA 异步影响，不能相加当作总时延。',
        'batch_ms':'按实际服务批次去重后的平均整批墙钟毫秒。p50、p95、p99 按规划计算。',
        'elapsed_s':'R04 各次控制器运行时长之和。j32 为原档首次装载到最后服务退出。Ka4 无可比逐条时延记录。',
        'paired':'基准到候选按套件、任务、初态编号和稳定后 SHA-256 比较。未匹配单列，不计入翻转。',
        'historical':'j32 与官方 Ka4 为历史原始记录，只读复算。空白表示无此项或无可比证据。'})
    return {'runs.csv':[report[k]['master'] for k in order],
            'tasks.csv':[r for k in order for r in by_name[k][2]],
            'routes.csv':[r for k in order for r in report[k]['routes']],
            'raw_index.csv':[r for k in order for r in by_name[k][1]],
            'paired.csv':pairs,'pair_summary.csv':totals,'audit.json':report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=[*R04,'all','history'])
    name = parser.parse_args().name
    names = (*R04,*HIST) if name=='all' else HIST if name=='history' else (name,)
    results = {}
    for key in names:
        results[key] = audit(key)
        info = results[key][0]
        print(json.dumps(info['master'],allow_nan=False),flush=True)
        if key in R04:
            save(f'raw/audit_{key}.json',info)
    if name in ('all','history'):
        tables = all_tables(results)
        if name=='all':
            for file,obj in tables.items():
                save(file,obj)
        else:
            assert tables['pair_summary.csv'][-1]['unmatched']==0
            print(tables['pair_summary.csv'][-1])

if __name__=='__main__':
    main()
