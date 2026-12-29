"""Read-only validation for one post-terminal SIGTERM incident. No inference."""
from pathlib import Path
from recheck import read, rows, local, sha, W, RID
import sqlite3
from contextlib import closing
EID='104d6901-8a0c-4722-9112-a7464e054d82'
PROOF=W/'checks'/('recovery_'+EID)/'proof.json'
def verify_incident(d,result):
    assert d==W/'records'/(RID+'_dev_Adaptive')/'episodes'/EID
    assert result['key']=='dev.place_burger_fries.clean.53580001'
    assert sha(PROOF.read_bytes())=='c2881166ea59799da3980b29d0d467f7ae8dbf636ed1ccd01635e8e36068f6a3'
    record=read(PROOF)
    assert record['run_id']==RID and record['metrics']==result and record['eid']==EID
    assert record['job']['exit_code']==-15 and record['job']['pid']==result['env_pid']
    assert all(sha(local(f).read_bytes())==h for f,h in record['sha256'].items())
    assert record['sha256'][str(d/'sim_events.jsonl')]=='92acd57add4313dad5c79d387a0a8370ec7b8cba947b64747d4a2c3b8217e90c'
    assert record['sha256'][str(d/'service_end.json')]=='c635cf1eddf327615693238a13f55d59f76355fb0ac9773df0d34fbd646534e2'
    before=PROOF.with_name('before.sqlite');after=PROOF.with_name('test.sqlite')
    assert sha(before.read_bytes())==record['before'] and sha(after.read_bytes())==record['test']==record['after']
    with closing(sqlite3.connect(before.as_uri()+'?mode=ro',uri=True)) as c:
        c.execute("ATTACH DATABASE ? AS final",(after.as_uri()+'?mode=ro',))
        for tab in ('run_metadata','eval_metadata','eval_shards','work_queue','episode_results','step_rows'):
            where=' WHERE eid!=?' if tab in ('episode_results','step_rows') else ' WHERE item!=117' if tab=='work_queue' else ''
            a,b=['SELECT * FROM '+p+'.'+tab+where for p in ('main','final')]
            for u,v in [(a,b),(b,a)]:
                assert not c.execute(u+' EXCEPT '+v+' LIMIT 1',(EID,EID) if '?' in where else ()).fetchall(),(tab,u)
        for schema,n in [('main',0),('final',1)]:
            assert c.execute(f'SELECT count(*) FROM {schema}.episode_results WHERE eid=?',(EID,)).fetchone()==(n,)
            assert c.execute(f'SELECT count(*) FROM {schema}.step_rows WHERE eid=?',(EID,)).fetchone()==(220*n,)
            assert c.execute(f'SELECT task_idx,shard_id,done FROM {schema}.work_queue WHERE item=117').fetchone()==(117,0,n)
    t=rows(d/'sim_events.jsonl')[-1];assert t['event']=='native_terminal'
    assert t['steps']==220 and t['plans']==10 and t['success'] and t['termination']=='eval_success'
    assert result['end_ns']==rows(d/'controls.jsonl')[-1]['end_ns'] and result['build_s']==t['setup_s']
    assert result['native_wall_s']==t['wall_s'] and abs(result['wall_s']-(result['end_ns']-result['start_ns'])/1e9)<1e-9
    assert read(d/'service_end.json')==record['service_end'] and record['service_end']['result']=={}
    assert sum(q['budget'] for q in record['requests'])==420
    return record
