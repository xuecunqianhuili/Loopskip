"""Recompute outcomes from historical native SQLite and exports. Never operate on a live queue."""
import csv
import hashlib
import json
import re
import sqlite3
import struct
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from archive import ROOT, FIVE, REF, EMA, ROUTER, SUITES, read_json, rel
from inventory import ONE,TWO,THREE,FOUR,H8,J8,R01,R02,R03,ORIG,TEACHER

RESULT=ROOT/'results/libero'
FIELDS=('initial_state_sha256','action_sha256')
K4='loopedwam_e_ka4_n2'
K1='loopedwam_e_ka1_n2'
TEA='teacher_loopedwam_n10'
HIST='h8_e8_joint2d_dual_balanced_n2'
J05='epoch2_joint_balanced_n2'
VERSION='0.8.1.dev3+ga7d3f9d7f'


def csv_records(p):
    with p.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def connect(p):
    assert p.exists(),p
    for ext in ('-wal','-journal'):
        ext_path=Path(str(p)+ext)
        if ext_path.exists() and ext_path.stat().st_size:
            raise RuntimeError(f'Active journal, skipped: {ext_path}')
    c=sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
    c.row_factory=sqlite3.Row
    return c


def record(run,policy,s,t,i,ok,n,initial='',command='',eval_id='',eid='',src='',include=True):
    return dict(run=run,policy=policy,suite=s,task=t,init=i,success=int(ok),steps=n,
                initial_state_sha256=initial,action_sha256=command,eval_id=eval_id,eid=eid,
                included=int(include),source=src)


def native(p,kind,dbs,*,hash_actions=True):
    with closing(connect(p)) as db:
        eid=db.execute('select eval_id from run_metadata').fetchone()[0]
        assert p.stem.endswith(eid)
        metarow=db.execute('select metadata from eval_metadata').fetchone()
        meta=json.loads(metarow[0]) if metarow else {}
        cfg=meta.get('config',{})
        rows=[dict(r) for r in db.execute('select * from episode_results order by rowid')]
        qtotal,qdone=db.execute('select count(*),coalesce(sum(done),0) from work_queue').fetchone()
        sh=list(db.execute('select * from eval_shards'))
        versions=meta.get('harness_version','')
        counts=Counter(r['status'] for r in rows)
        assert not (set(counts)-{'success','fail','error'})
        native_steps=db.execute('select count(*) from step_rows').fetchone()[0]
        step_count=sum(r['steps'] for r in rows)
        dbs.append(dict(kind=kind,file=rel(p),eval_id=eid,harness=versions,
                        success=counts['success'],fail=counts['fail'],errors=counts['error'],
                        sessions=len(set(r['sid'] for r in rows)),queue_count=qtotal,queue_done=qdone,
                        max_steps=cfg.get('max_steps'),complete_shards=sum(int(r['complete']) for r in sh),
                        metadata_rows=len(sh),native_steps=native_steps,orphan_steps=native_steps-step_count,
                        action_check=bool(hash_actions and rows)))
        if rows:
            assert versions==VERSION and meta['mode']=='sync'
        index={}
        for r in rows:
            assert r['eid'] not in index
            assert r['status']!='error' and not r['failure_reason'] and not r['failure_detail'],r['eid']
            r['metrics']=json.loads(r['metrics'])
            r['context']=json.loads(r['context'])
            assert r['metrics']['success']==(r['status']=='success')
            index[r['eid']]=r
        if hash_actions and rows:
            hashed={r['eid']:hashlib.sha256() for r in rows}
            checked=Counter()
            for step in db.execute('select sid,eid,step_id,fields from step_rows order by sid,eid,step_id'):
                pk=step['eid']
                if pk not in index:
                    continue
                r=index[pk]
                assert step['sid']==r['sid'] and step['step_id']==checked[pk]
                obj=json.loads(step['fields'])
                hashed[pk].update(struct.pack('<7f',*obj['action']))
                checked[pk]+=1
                assert obj['done']==(r['status']=='success' and checked[pk]==r['steps'])
            for pk,r in index.items():
                assert checked[pk]==r['steps']
                digest=hashed[pk].hexdigest()
                if 'action_sha256' in r['metrics']:
                    assert digest==r['metrics']['action_sha256'],(p,pk)
                else:
                    assert kind=='03'
                    r['metrics']['action_sha256']=digest
        return eid,cfg,rows


def official_and_05(eps,dbs,notes):
    configs={}
    baseline_rows=csv_records(RESULT/'paired_stats_and_plots/master_table.csv')
    notes['master']=baseline_rows
    for tag in (K4,K1,TEA,J05):
        is05=tag==J05
        ref=FIVE/'outputs/joint_n2' if is05 else RESULT/'baselines'/tag
        summary=read_json(ref/'summary.json')
        assert summary['seed']==42 and summary['steps']==(10 if tag==TEA else 2)
        n=5 if is05 else 50
        ckpt=EMA if is05 else TEACHER if tag==TEA else REF
        assert ROOT/summary['checkpoint']==ckpt
        for suite in SUITES:
            total=0
            for t in range(10):
                fn=ref/suite/(f'task{t:02}.json' if is05 else f'task{t}.json')
                d=read_json(fn)
                assert d['suite']==suite and d['trials']==n and d['seed']==42
                assert d.get('task',d.get('task_id'))==t
                assert [x['episode'] for x in d['episodes']]==list(range(n))
                assert sum(x['success'] for x in d['episodes'])==d['successes']
                total+=d['successes']
                matched=[]
                ev=d.get('evaluator')
                if ev:
                    run=d['run_config']
                    assert run==configs.setdefault(tag,run)
                    for k in ('checkpoint','router','dataset_stats','vae'):
                        refid=run.get(k)
                        if refid:
                            st=Path(refid[0]).stat()
                            assert (st.st_size,st.st_mtime_ns)==tuple(refid[1:]),refid
                    assert Path(run['checkpoint'][0])==ckpt and run['steps']==2 and run['seed']==42
                    assert not run['rolling_noise'] and run['official']!=is05
                    if is05:
                        assert Path(run['router'][0])==ROUTER and run['mode']=='router'
                        assert (run['epsilon'],run['video_threshold'],run['video_mode'])==([.08,.16],.12,'auto')
                        assert (d['action_horizon'],d['executed_actions'])==(32,10)
                        assert (ev['timing'],ev['max_batch_size'])==('single_graph',1)
                    else:
                        assert run['action_loops']==(4 if tag==K4 else 1)
                    p=ROOT/ev['recording']/('recording-'+ev['eval_id']+'.sqlite')
                    eid,cfg,matched=native(p,tag,dbs)
                    assert eid==ev['eval_id'] and ev['version']==VERSION and len(matched)==n
                    assert dbs[-1]['complete_shards']==1 and dbs[-1]['orphan_steps']==0
                    assert cfg['episodes_per_task']==n and cfg['max_steps']==(700 if suite=='libero_10' else 400)
                    par=cfg['params']
                    assert (par['prefix'],par['suite'],par['task_id'],par['seed'])==(10,suite,t,42)
                else:
                    assert tag==TEA or (tag==K1 and suite=='libero_spatial' and t<7)
                for i,x in enumerate(d['episodes']):
                    limit=700 if suite=='libero_10' else 400
                    assert 0<x['steps']<=limit and (x['success'] or x['steps']==limit)
                    if matched:
                        r=matched[i]
                        assert r['episode_id']==i and r['context']['episode_idx']==i and r['steps']==x['steps']
                        assert r['task_name']==d['instruction']
                        for k in ('success',*FIELDS):
                            assert x[k]==r['metrics'][k]
                        assert [z['physical_step'] for z in x['trace']]==list(range(0,x['steps'],10))
                        if is05:
                            assert all(z['cuda_graph'] and z['inference_batch']==1 for z in x['trace'])
                    eps.append(record('05' if is05 else 'official',tag,suite,t,i,x['success'],x['steps'],
                                      *(x.get(k,'') for k in FIELDS),eid if matched else '',
                                      matched[i]['eid'] if matched else '',rel(fn)))
            assert total==summary['suites'][suite]['successes']
        if not is05:
            row,=[r for r in baseline_rows if r['experiment_tag']==tag]
            assert sum(e['success'] for e in eps if e['policy']==tag)==round(float(row['macro_success'])*2000)
    notes['archived_config']=configs
    for name,folder,kinds in [('05',FIVE/'runs/harness',{J05}),('original',ORIG/'harness',{K1,K4,'orig8'})]:
        expected={rel(p) for p in folder.rglob('*.sqlite')}
        checked={x['file'] for x in dbs if x['kind'] in kinds}
        notes[f'unlisted_{name}_db']=sorted(expected-checked)
        assert expected==checked,(name,expected^checked)
    notes['original_unlisted_outputs']=[rel(p) for folder in ('dynamic_routing','static_gears','ablations')
                                        for p in (RESULT/folder).rglob('*.json')]


def old_original(eps,dbs,notes):
    seen={}
    for p in sorted((ORIG/'harness'/HIST).rglob('recording-*.sqlite')):
        eid,cfg,rows=native(p,'orig8',dbs)
        assert (cfg['params']['prefix'],cfg['params']['seed'],cfg['max_steps'])==(8,42,400)
        seen[eid]=rows
        for r in rows:
            m,c=r['metrics'],r['context']
            eps.append(record('orig8',HIST,c['suite'],c['task_id'],c['episode_idx'],m['success'],
                              r['steps'],*(m[k] for k in FIELDS),eid,r['eid'],rel(p)))
    copies=0
    for p in sorted((FOUR/'runs').glob('partial_recording-*.sqlite')):
        eid,_,rows=native(p,'04 backup',dbs)
        assert seen[eid]==rows
        copies+=len(rows)
    notes['04_duplicate_backup_rows']=copies
    for rn,root,limit in [('04 smoke',FOUR/'runs/smoke_db',17),('upgrade smoke',ORIG/'upgrade/db',11)]:
        for p in sorted(root.rglob('recording-*.sqlite')):
            _,cfg,rows=native(p,rn,dbs)
            if rows:
                assert cfg['max_steps']==limit and all(x['steps']==limit for x in rows)
    notes['six_update_sanity']=read_json(ORIG/'sanity/rollout/summary.json')['overall']
    notes['other_original_harness_dirs']=[rel(p) for p in (ORIG/'harness').iterdir()
                                           if p.is_dir() and p.name not in (HIST,K1,K4)]


def agents(eps,dbs,notes):
    r2={r['eid']:r for r in csv_records(R02/'raw/episodes.csv')}
    used=set()
    for root in (R01,R02,R03):
        for p in sorted((root/'raw/bench').glob('*/recording-*.sqlite')):
            eid,cfg,rows=native(p,root.name,dbs)
            plan=read_json(p.parent/'plan.json')
            assert eid==plan['eval_id']
            assert dbs[-1]['queue_done']==dbs[-1]['queue_count']==len(rows)
            if root==R01:
                r=plan['run_config']
                assert (r['mode'],r['video_mode'],r['steps'],r['seed'])==('4','full30',2,42)
                assert Path(r['checkpoint'][0])==H8
            if root==R02:
                assert (plan['H'],plan['E'],plan['N'],plan['seed'],plan['settling'])==(8,8,2,42,30)
                assert plan['thresholds']==[.08,.16,.12] and plan['fixed_noise'] and plan['ema']
                assert str(H8) in plan['weights'] and str(J8) in plan['weights']
                for name,(n,mtime) in plan['weights'].items():
                    st=Path(name).stat()
                    assert (n,mtime)==(st.st_size,st.st_mtime_ns)
            for row in rows:
                c=row['context']
                m=row['metrics']
                if root==R02:
                    a=r2[row['eid']]
                    used.add(row['eid'])
                    assert a['policy']==c['policy'] and a['suite']==c['suite']
                    assert (int(a['task']),int(a['init']))==(c['task'],c['init'])
                    assert all(a[k]==m[k] for k in FIELDS)
                    assert (a['success']=='True')==m['success']
                    run='R02-'+p.parent.name if a['group']=='calibration' else 'R02'
                else:
                    run=root.name+'-'+p.parent.name
                eps.append(record(run,c.get('policy','G4'),c['suite'],c.get('task',c.get('task_id')),
                                  c.get('init',c['episode_idx']),m['success'],row['steps'],
                                  *(m[k] for k in FIELDS),eid,row['eid'],rel(p)))
    assert used==r2.keys()
    notes['r03_recordings']=[rel(p) for p in R03.rglob('recording-*.sqlite') if '/tmp/' not in str(p)]


def early(eps,dbs,notes):
    for num,dir_ in [('01 serial',ONE),('03 serial',THREE)]:
        raw=sorted((dir_/'runs/rollout').glob('*.json'))
        assert len(raw)==(36 if dir_==ONE else 25)
        b=read_json(dir_/'runs/frozen.json')
        for p in raw:
            r=read_json(p)
            assert r['commit']==b['commit']
            if dir_==THREE:
                assert r['seed']==42
            eps.append(record(num,r['policy'],r['suite'],r['task'],r['init'],r['success'],r['steps'],
                              r['initial'],src=rel(p)))
    assert read_json(THREE/'runs/serial.json')==read_json(THREE/'runs/closed.json')
    notes['03_partials']=[rel(p) for p in (THREE/'runs/rollout').glob('*.partial')]
    notes['03_status_queue']=dict()
    n=Counter()
    for p in sorted((THREE/'runs/harness').rglob('recording-*.sqlite')):
        eid,_,rows=native(p,'03',dbs)
        plan=read_json(p.parent/'config.json')
        assert len(plan['jobs'])==dbs[-1]['queue_count'] and len(rows)==dbs[-1]['queue_done']
        n.update(x['policy'] for x in plan['jobs'])
        for r in rows:
            c=r['context']
            ep=read_json(p.parent/'episodes'/(c['name']+'.json'))
            assert ep['steps']==r['steps'] and ep['success']==r['metrics']['success']
            digest=hashlib.sha256(b''.join(struct.pack('<7f',*a) for a in ep['executed'])).hexdigest()
            assert digest==r['metrics']['action_sha256']
            eps.append(record('03 harness',c['policy'],c['suite'],c['task'],c['init'],ep['success'],ep['steps'],
                              ep['initial'],digest,eid,r['eid'],rel(p)))
    notes['03_status_queue']=dict(n)
    attempts=csv_records(TWO/'reports/all_attempts.csv')
    all02={(x['eval_id'],x['action_sha256']):x for x in attempts}
    match={(x['eval_id'],x['action_sha256']) for x in csv_records(TWO/'reports/episodes.csv')}
    assert len(attempts)==len(all02)==40 and len(match)==28
    seen=set()
    for p in sorted((TWO/'runs/paired_recordings').rglob('*.sqlite')):
        eid,cfg,rows=native(p,'02',dbs)
        for r in rows:
            m=r['metrics']
            key=(eid,m['action_sha256'])
            x=all02[key]
            seen.add(key)
            assert (key in match)==bool(int(x['matched']))
            assert m['initial_state_sha256']==x['initial_state_sha256']
            assert m['success']==bool(int(x['success'])) and r['steps']==int(x['steps'])
            eps.append(record('02',x['gear'],x['suite'],int(x['task']),int(x['initial_state']),m['success'],
                              r['steps'],*(m[k] for k in FIELDS),eid,r['eid'],rel(p),key in match))
    assert seen==all02.keys()
    copies=[]
    for p in sorted((ORIG/'gear_review/paired_recordings').rglob('*.sqlite')):
        eid,_,rows=native(p,'02 backup',dbs)
        copies.extend((eid,r['metrics']['action_sha256']) for r in rows)
    assert len(copies)==40 and set(copies)==seen
    notes['02_backup_copies']=len(copies)


def results(eps,dbs,notes):
    grouped=defaultdict(list)
    completed=defaultdict(set)
    key=lambda e:(e['suite'],e['task'],e['init'])
    refs={key(e):e['initial_state_sha256'] for e in eps if e['policy']==K4}
    assert len(refs)==2000 and all(refs.values())
    for e in eps:
        e['matches_E4']=int(refs[key(e)]==e['initial_state_sha256']) if e['initial_state_sha256'] else None
        grouped[(e['run'],e['policy'])].append(e)
        completed[(e['run'],key(e))].add(e['policy'])
    out=[]
    for (run,policy),rows in grouped.items():
        kept=[e for e in rows if e['included']]
        uniq={key(e) for e in kept}
        assert len(uniq)==len(kept),(run,policy)
        suite={s:[e for e in kept if e['suite']==s] for s in SUITES}
        n_ok=sum(e['success'] for e in kept)
        paired=[e for e in kept if len(completed[(run,key(e))])==4] if run.startswith(('01 ','03 ')) else []
        for e in paired:
            assert len({x['initial_state_sha256'] for x in eps if x['run']==run and key(e)==key(x)})==1
        init_ref=sum(e['matches_E4']==1 for e in kept)
        missing=sum(e['matches_E4'] is None for e in kept)
        planned={'01 serial':9,'02':4,'03 serial':9,'03 harness':9,'orig8':2000,
                 '05':200,'official':2000,'R02':3 if policy=='JointFull' else 35}.get(run,2)
        out.append(dict(run=run,policy=policy,**{s:f"{sum(e['success'] for e in xs)}/{len(xs)}" for s,xs in suite.items()},
                        n=len(kept),success=n_ok,fail=len(kept)-n_ok,planned=planned,missing_plan=planned-len(kept),
                        distinct_starts=len(uniq),untested_2000=2000-len(uniq),steps=sum(e['steps'] for e in kept),
                        repeats_raw=len(rows)-len(set(map(key,rows))),excluded=len(rows)-len(kept),
                        matches_E4=init_ref,hash_mismatch=len(kept)-missing-init_ref,no_hash=missing,
                        four_policy_paired_success=sum(e['success'] for e in paired),four_policy_paired_n=len(paired)))
    for k in ('05','orig8','official'):
        assert sum(x['hash_mismatch'] for x in out if x['run']==k)==0
    by_start={key(e):e for e in eps if e['policy']==K4}
    both=Counter((e['success'],by_start[key(e)]['success']) for e in eps if e['run']=='05')
    notes['05_vs_E4']={a:both[k] for a,k in [('both_success',(1,1)),('joint_only_failure',(0,1)),
                                              ('joint_rescue',(1,0)),('both_fail',(0,0))]}
    notes['native_status']=dict(errors=sum(d['errors'] for d in dbs),
                                orphan_steps=sum(d['orphan_steps'] for d in dbs),
                                empty_db=sum(d['native_steps']==0 for d in dbs))
    for run in ('R01','R02-cal'):
        cal=[e for e in eps if e['run'].startswith(run)]
        notes[run+'_calibration']={'total':len(cal),'distinct':len({key(e) for e in cal})}
    notes['R02_external_mismatch_starts']=len({key(e) for e in eps if e['run']=='R02' and e['matches_E4']==0})
    return out


def verify():
    eps=[];dbs=[];notes={}
    for f in (old_original,agents,early,official_and_05):
        f(eps,dbs,notes)
    counts=results(eps,dbs,notes)
    return eps,dbs,counts,notes


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    for row in verify()[2]:
        print(row['run'],row['policy'],row['success'],row['n'],row['hash_mismatch'])
