"""After the controller exits, run from easywam with 'source env.sh; python "$R/audit.py"'.
No inference. Historical verification functions only read the original records.
"""
import csv
import hashlib
import json
import os
import runpy
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

R = Path(__file__).resolve().parent
OLD = R.parent / 'FullEval'
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Do not use -O for audits")
v = runpy.run_path(str(OLD / 'verify.py'))
compare = v['compare']
limits = v['LIMIT']
tasks = [(s,t) for s in limits for t in range(10)]
states = list(range(50))


def read(path):
    return v['decode'](path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(name, rows):
    tmp = R / (name + '.tmp')
    with tmp.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(R / name)


def native(path, job, version):
    suite,t,uid,cap = (job[k] for k in ('suite','task','eval_id','max_steps'))
    rows, errors, ids = {}, [], set()
    with closing(v['sqlite_readonly'](path)) as db:
        assert db.execute("pragma quick_check").fetchall()[0][0] == "ok"
        run, = db.execute("select * from run_metadata")
        assert run['eval_id'] == uid
        meta, = db.execute("select * from eval_metadata")
        key = uid + '-' + meta['safe_name']
        assert meta['eval_id'] == key
        compare(v['decode'](meta['metadata']), dict(harness_version=version, mode='sync',
            render=dict(requested='gpu'), server_info=dict(harness_version=version),
            config=dict(mode='sync', max_steps=cap, episodes_per_task=50, recording=dict(record_step=True),
            params=dict(suite=suite,task_id=t,seed=42,prefix=10,max_steps=cap,fast_render=True))), key)
        shard, = db.execute('select * from eval_shards')
        compare(dict(shard), dict(eval_id=key,shard_id=0,num_shards=1,complete=1), key)
        queue = list(db.execute("select * from work_queue order by item"))
        assert [r['item'] for r in queue] == states
        assert all(r['done']==1 and r['task_idx']==0 and r['shard_id']==0 and r['eval_id']==key for r in queue)
        orphan = db.execute("select count(*) from step_rows s where not exists "
            "(select 1 from episode_results e where s.sid=e.sid and s.eid=e.eid)").fetchone()[0]
        assert orphan == 0, (path, orphan)
        check_meta = dict(suite=suite, task=t, limit=cap, safe_name=meta['safe_name'])
        for row in db.execute('select * from episode_results order by rowid'):
            i = row['episode_id']
            assert row['eval_id']==key and i in states and i not in rows, (path,i)
            if row['status']=='error':
                errors.append(i)
                continue
            assert row['status'] in ('success','fail') and not row['failure_reason'] and not row['failure_detail']
            m, points, fields = v['read_steps'](db, row, check_meta, 10)
            v['check_export'](path, row, check_meta, fields)
            grip = [f['action'][-1] for f in fields]
            flips = sum(a!=b for a,b in zip(grip,grip[1:]))
            assert row['eid'] not in ids
            ids.add(row['eid'])
            rows[i] = (row['eid'], row['steps'], m, points, flips, row['task_name'])
        assert sorted(rows)==states, (path, set(states)-rows.keys())
        assert set(errors)<=rows.keys()
    return rows, errors


def audit(root,name):
    planpath = root / f'plans/{name}.json'
    plan = read(planpath)
    assert sha(planpath)==dict(line.split() for line in (root/'raw/plan.sha256').read_text().splitlines())[name]
    compare(plan,dict(H=32,E=10,N=2,seed=42,settling=30,fixed_noise=True,graphs=False,
                      harness='0.8.1.dev3+ga7d3f9d7f',max_batch_size=4,batch_wait_ms=15,
                      envs_per_gpu=4,epsilon=[0.08,0.16],video_threshold=0.12),name)
    assert plan['student_sha256'].startswith('c6eebce36a8f') and plan['router_sha256'].startswith('73c4923781d8')
    jobs = {(j['suite'],j['task']):j for j in plan['tasks']}
    assert set(jobs)==set(tasks) and len(plan['tasks'])==len({j['eval_id'] for j in jobs.values()})==40
    out = root/'results'/name
    data = root/'recordings'/name
    assert len(list(out.glob('*/task*.json')))==len(list(data.rglob('*.sqlite')))==40
    entries, episodes, stats, seen, batches = [], {}, {}, set(), {}
    cfg = None
    for suite,t in tasks:
        job = jobs[suite,t]
        uid = job['eval_id']
        assert job['episodes']==states and job['max_steps']==limits[suite]
        d = data / suite / f'task{t:02d}'
        db = d / f'recording-{uid}.sqlite'
        task = out / suite / f'task{t:02d}.json'
        rows, errors = native(db,job,plan['harness'])
        wins = sum(m['success'] for _,_,m,*_ in rows.values())
        q = read(task)
        cfg = cfg or q['run_config']
        assert cfg==q['run_config']
        compare(cfg, dict(seed=42,steps=2,trials=50,rolling_noise=False,epsilon=[0.08,0.16],
                          video_threshold=0.12,backend='eager',mode='router',video_mode='auto'),uid)
        assert cfg['checkpoint'][0]==plan['checkpoint'] and cfg['router'][0]==plan['router']
        compare(q,dict(suite=suite,task_id=t,seed=42,trials=50,action_horizon=32,executed_actions=10,
            evaluator=dict(eval_id=uid,framework='vla-evaluation-harness',version=plan['harness'],
            mode='sync',envs_per_gpu=4,max_batch_size=4,batch_wait_ms=15.,recorded_errors=len(errors))),uid)
        assert [ep['episode'] for ep in q['episodes']]==states
        stats[suite,t] = v['task_stats'](q['episodes'])
        compare(q,stats[suite,t],uid)
        assert q['successes']==wins
        for i, ep in enumerate(q['episodes']):
            eid, n, m, points, flips, instruction = rows[i]
            assert eid not in seen and instruction==q['instruction'] and m['task_name']==q['task_name']
            seen.add(eid)
            compare(ep,dict(seed=42,episode=i,steps=n,**m),eid)
            trace = [v['decode'](x) for x in (d/'traces'/f'{eid}.jsonl').read_text().splitlines()]
            assert trace==ep['trace'] and [r['physical_step'] for r in trace]==list(range(0,n,10))
            for r in trace:
                assert (r['gripper_cmd'],r['contact_delta'])==points[r['physical_step']]
                b = r['inference_batch']
                assert 1<=b<=4 and not r.get('cuda_graph',False)
                assert len(r['action_depths'])==2 and sum(r['action_depths'])==r['total_action_blocks']
                batches.setdefault((r['server_pid'],r['batch_call']),[]).append(b)
            episodes[suite,t,i] = dict(initial_state_sha256=m['initial_state_sha256'],success=int(m['success']),
                steps=n,replans=len(trace),gripper_flips=flips,eid=eid,action_sha256=m['action_sha256'])
        entries.append(dict(config=name,suite=suite,task=t,eval_id=uid,sqlite=db,sqlite_sha256=sha(db),
            task_json=task,task_json_sha256=sha(task),traces=d/'traces',valid=len(rows),
            framework_errors=len(errors),sql_success=wins,json_success=q['successes']))
    assert len(episodes)==2000
    if not any(x['framework_errors'] for x in entries):
        assert all(a==[len(a)]*len(a) for a in batches.values())
    summary = out / 'summary.json'
    if not summary.exists():
        assert root==R
        os.chdir(R/'work')
        sys.path.insert(0,str(R/'work'))
        from loopskip.wam import eval_libero as ev
        args,todo = ev.prepare_run(plan['argv'])
        assert not todo and Path(args.out).resolve()==out
        ev.finish(args)
    master = read(summary)
    compare(master,v['summary_stats'](stats,cfg,32,10),name)
    count = master['overall']['successes']
    assert count==sum(r['success'] for r in episodes.values())
    groups = {s:master['suites'][s]['successes'] for s in limits}
    assert list(groups.values())==[483,495,480,423] if name=='j32' else True
    row = dict(config=name,student=plan['student_sha256'][:12],router=plan['router_sha256'][:12],
               **{s:f'{a}/500' for s,a in groups.items()},success=count,valid=2000,fail=2000-count,
               missing=0,delta=count-1970,complete=True,verdict='PASS' if count>=1970 else 'FAIL')
    metrics = dict(master=row,plan_sha256=sha(planpath),summary_sha256=sha(summary),tasks=len(entries),
        physical_steps=sum(x['steps'] for x in episodes.values()),replans=sum(x['replans'] for x in episodes.values()),
        framework_errors=sum(e['framework_errors'] for e in entries),duplicates=0,unresolved=0,
        batch_histogram=Counter(a[0] for a in batches.values()),unique=len(episodes))
    return episodes, entries, metrics


def pair(old,new):
    classes = {(1,1):'both_success',(1,0):'new_failure',(0,1):'rescue',(0,0):'both_fail'}
    table = []
    for s,t,i in old:
        a,b = old[s,t,i], new[s,t,i]
        label = (classes[a['success'],b['success']] if a['initial_state_sha256']==b['initial_state_sha256']
                 else 'unmatched')
        table.append(dict(suite=s,task=t,episode=i,pair=label,**{
            prefix+'_'+k:v for prefix,x in [('j32',a),('comp',b)] for k,v in x.items()}))
    stats = {}
    for suite in [*limits,'total']:
        rows = [x for x in table if suite=='total' or x['suite']==suite]
        counts = Counter(x['pair'] for x in rows)
        a,b = (sum(x[c+'_success'] for x in rows) for c in ('j32','comp'))
        if not counts['unmatched']:
            assert b==a+counts['rescue']-counts['new_failure']
        stats[suite] = dict(j32=a,comp=b,n=len(rows),delta_pp=round((b-a)*100/len(rows),2),
                          **{k:counts[k] for k in [*classes.values(),'unmatched']})
    return table,stats


if __name__=='__main__':
    old,oldpaths,j32 = audit(OLD,'j32')
    new,newpaths,comp = audit(R,'comp')
    assert not {x['eval_id'] for x in oldpaths} & {x['eval_id'] for x in newpaths}
    table,stats = pair(old,new)
    save_csv('master_table.csv',[j32['master'],comp['master']])
    save_csv('raw_index.csv',oldpaths+newpaths)
    save_csv('paired.csv',table)
    report=dict(j32=j32,comp=comp,paired=stats,verification_source=sha(OLD/'verify.py'))
    (R/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
