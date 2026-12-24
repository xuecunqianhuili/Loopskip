"""Audit only native, previously completed 05 and E-Ka4 evaluations. No benchmark imports."""
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import re
import sqlite3

import numpy as np
from archive import (ROOT, DATA, FIVE, EMA, REF, ROUTER, DEPTH, SUITES,
                     Path, read_json, filehash, rel)

EXP_BASE = FIVE/'outputs/joint_n2'
REF_BASE = ROOT/'results/libero/baselines/loopedwam_e_ka4_n2'
VERSION = '0.8.1.dev3+ga7d3f9d7f'


def sqlite_read(p):
    assert p.exists()
    for ext in ('-wal','-journal'):
        x=Path(str(p)+ext)
        if x.exists() and x.stat().st_size:
            raise RuntimeError(f'Active or uncheckpointed file: {x}')
    db=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
    db.row_factory=sqlite3.Row
    return db


def config(data, official):
    r=data['run_config']
    assert r['official']==official
    assert r['steps']==2 and r['seed']==42 and r['max_steps'] is None
    assert not r['rolling_noise'] and r['trials']==(50 if official else 5)
    assert r['backend']=='eager'
    assert Path(r['checkpoint'][0])==(REF if official else EMA)
    assert Path(r['dataset_stats'][0])==(REF.parent if official else DATA)/'dataset_stats.json'
    for v in ['checkpoint','router','dataset_stats','vae']:
        if r[v] is None:
            assert official and v=='router'
            continue
        name,n,mtime=r[v]
        st=Path(name).stat()
        assert (n,mtime)==(st.st_size,st.st_mtime_ns),name
    if official:
        assert r['action_loops']==4
    else:
        assert Path(r['router'][0])==ROUTER
        assert r['tag']=='epoch2_joint_balanced_n2'
        assert (r['mode'],r['decision_mode'],r['epsilon'])==('router','error_threshold',[.08,.16])
        assert (r['video_mode'],r['video_threshold'])==('auto',.12)
        assert (data['action_horizon'],data['executed_actions'])==(32,10)
    return r


def read_task(s,t,official,configs):
    p=(REF_BASE/s/f'task{t}.json') if official else EXP_BASE/s/f'task{t:02}.json'
    data=read_json(p)
    label='E' if official else 'J'
    cfg=config(data,official)
    assert cfg==configs.setdefault(label,cfg)
    n=cfg['trials']
    assert (data['suite'],data['task' if official else 'task_id'],data['seed'],data['trials'])==(s,t,42,n)
    v=data['evaluator']
    assert (v['framework'],v['version'],v['mode'])==('vla-evaluation-harness',VERSION,'sync')
    if not official:
        assert (v['envs_per_gpu'],v['max_batch_size'],v['fast_render'],v['reused_render_assets'],v['timing'])==(4,1,True,True,'single_graph')
    path=ROOT/v['recording']/('recording-'+v['eval_id']+'.sqlite')
    assert path.parent.name==f'task{t:02}' and path.parent.parent.name==s
    limit=700 if s=='libero_10' else 400
    with closing(sqlite_read(path)) as db:
        assert db.execute('PRAGMA quick_check').fetchall()[0][0]=='ok'
        assert db.execute('select eval_id from run_metadata').fetchone()[0]==v['eval_id']
        assert [tuple(r) for r in db.execute('select shard_id,num_shards,complete from eval_shards')]==[(0,1,1)]
        assert db.execute('select count(*) from work_queue').fetchone()[0]==0
        meta=json.loads(db.execute('select metadata from eval_metadata').fetchone()[0])
        conf=meta['config']
        pa=conf['params']
        assert (meta['harness_version'],meta['server_info']['harness_version'])==(VERSION,VERSION)
        assert (conf['mode'],conf['episodes_per_task'],conf['max_steps'])==('sync',n,limit)
        assert (pa['suite'],pa['task_id'],pa['prefix'],pa['seed'],pa['max_steps'])==(s,t,10,42,limit)
        assert pa['videos']==0 and not conf['recording']['record_video'] and conf['recording']['record_step']
        rows=list(db.execute('select rowid,* from episode_results order by rowid'))
        assert [r['episode_id'] for r in rows]==list(range(n))
        assert len({r['eid'] for r in rows})==n and len({r['sid'] for r in rows})==1
        assert sum(r['steps'] for r in rows)==db.execute('select count(*) from step_rows').fetchone()[0]
        assert len(rows)==len(data['episodes'])==n
        assert data['successes']==sum(r['status']=='success' for r in rows)
        assert len(list(path.parent.rglob('*.jsonl')))==n
        samples=[]
        for i,(row,ep) in enumerate(zip(rows,data['episodes'])):
            ctx=json.loads(row['context'])
            assert (ctx['suite'],ctx['task_id'],ctx['episode_idx'])==(s,t,i)
            assert ep['episode']==i and ep['seed']==42 and ep['steps']==row['steps']
            assert data['instruction']==row['task_name']
            assert row['status'] in ('success','fail') and not row['failure_reason'] and not row['failure_detail']
            assert row['status']==('success' if ep['success'] else 'fail')
            assert 0<ep['steps']<=limit and (ep['success'] or ep['steps']==limit)
            m=json.loads(row['metrics'])
            for k in ('success','initial_state_sha256','action_sha256','task_name'):
                assert ep[k]==m[k]
            assert re.fullmatch('[0-9a-f]{64}',ep['initial_state_sha256'])
            if i>=5:
                continue
            line_path=path.parent/row['jsonl_path']
            jrows=[json.loads(line) for line in line_path.read_text().splitlines()]
            sql=list(db.execute('select step_id,fields from step_rows where sid=? and eid=? order by step_id',
                                (row['sid'],row['eid'])))
            assert len(jrows)==len(sql)==row['steps']
            assert all(x==dict(step=j,**json.loads(y['fields'])) and y['step_id']==j
                       for j,(x,y) in enumerate(zip(jrows,sql)))
            assert all(not x['done'] and not x['success'] for x in jrows[:-1])
            assert jrows[-1]['done']==jrows[-1]['success']==ep['success']
            actions=np.asarray([x['action'] for x in jrows],dtype='<f4')
            states=np.asarray([x['state'] for x in jrows],dtype='<f8')
            assert actions.shape==(row['steps'],7) and states.shape==(row['steps'],8)
            assert np.isfinite(states).all() and np.isfinite(actions).all() and np.isin(actions[:,-1],(-1,0,1)).all()
            assert hashlib.sha256(actions.tobytes()).hexdigest()==ep['action_sha256']
            assert [tr['physical_step'] for tr in ep['trace']]==list(range(0,row['steps'],10))
            for tr in ep['trace']:
                j=tr['physical_step']
                assert tr['gripper_cmd']==actions[j,-1]
                contact=math.dist(states[j-1,6:],states[j-2,6:]) if j else 0.
                assert tr['contact_delta']==round(contact,5)
                if not official:
                    assert tr['inference_batch']==1 and tr['cuda_graph'] and tr['video_gate_used']
                    assert (tr['video_mode'],tr['video_depth']) in (('full30',30),('fast12',12))
                    assert len(tr['action_gears'])==2 and all(0<=g<7 for g in tr['action_gears'])
                    assert tr['video_depth']==30 or max(tr['action_gears'])<=3
                    assert tr['action_depths']==[DEPTH[g] for g in tr['action_gears']]
                    assert tr['total_action_blocks']==sum(tr['action_depths'])==2*tr['mean_action_depth']
                    assert all(math.isfinite(tr[k]) and tr[k]>=0 for k in tr if k.endswith('_ms'))
            samples.append(dict(suite=s,task=t,init=i,policy=label,name=ep['task_name'],
                                initial_state_sha256=ep['initial_state_sha256'],action_sha256=ep['action_sha256'],
                                eval_id=v['eval_id'],sid=row['sid'],eid=row['eid'],status=row['status'],steps=row['steps'],
                                episode_seconds=row['elapsed_sec'],jsonl=rel(line_path),jsonl_sha256=filehash(line_path),
                                state=states,action=actions,trace=ep['trace']))
        if not official:
            tr=[r for e in samples for r in e['trace']]
            assert np.bincount([g for r in tr for g in r['action_gears']],minlength=7).tolist()==data['gear_histogram']
            assert round(float(np.mean([r['mean_action_depth'] for r in tr])),3)==data['mean_action_depth']
            assert round(float(np.mean([r['total_ms'] for r in tr])),3)==data['latency_ms']['total_ms']
        info=dict(suite=s,task=t,policy=label,eval_id=v['eval_id'],version=v['version'],
                  json_path=rel(p),json_sha256=filehash(p),db_path=rel(path),db_sha256=filehash(path),
                  trials=n,verified_steps_0_4=sum(e['steps'] for e in samples),
                  total_steps_in_db=sum(r['steps'] for r in rows),errors=0,missing=0,shard_complete=True,
                  success_0_4=sum(e['status']=='success' for e in samples),sid=rows[0]['sid'])
        return samples,info


def scan():
    configs={}
    episodes={}
    dbs=[]
    pairs=[]
    for s in SUITES:
        for t in range(10):
            both=[]
            for official in (False,True):
                samples,meta=read_task(s,t,official,configs)
                dbs.append(meta)
                for e in samples:
                    key=(s,t,e['init'],e['policy'])
                    assert key not in episodes
                    episodes[key]=e
                both.append(samples)
            for a,b in zip(*both):
                assert a['name']==b['name']
                match=a['initial_state_sha256']==b['initial_state_sha256']
                pair=''.join('S' if e['status']=='success' else 'F' for e in (a,b)) if match else 'NA'
                pairs.append(dict(suite=s,task=t,init=a['init'],task_name=a['name'],
                                  joint_hash=a['initial_state_sha256'],official_hash=b['initial_state_sha256'],
                                  pair=pair,joint_eid=a['eid'],official_eid=b['eid'],
                                  joint_steps=a['steps'],official_steps=b['steps'],
                                  joint_plans=len(a['trace']),official_plans=len(b['trace'])))
    assert len(set(d['eval_id'] for d in dbs))==80
    assert len(episodes)==400 and len(pairs)==200
    assert len(list((FIVE/'runs/harness/joint_n2').rglob('*.sqlite')))==40
    assert len(list(EXP_BASE.glob('libero_*/task*.json')))==40
    for name in ('export','joint','evaluation','controller','paired'):
        text=(FIVE/f'runs/{name}.log').read_text()
        assert not re.search(r'Traceback \(most recent call last\)|\b(?:ERROR|FAILED|Retrying)\b',text)
    text=(FIVE/'runs/evaluation.log').read_text()
    assert sorted(re.findall(r'\beval_id=(\w+)',text))==sorted(d['eval_id'] for d in dbs if d['policy']=='J')
    summary=read_json(EXP_BASE/'summary.json')
    assert summary['overall']['successes']==sum(x['status']=='success' and x['policy']=='J' for x in episodes.values())
    counts={s:dict(Counter(e['pair'] for e in pairs if s=='all' or e['suite']==s)) for s in (*SUITES,'all')}
    return configs,episodes,dbs,pairs,counts


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions')
    print(scan()[-1])
