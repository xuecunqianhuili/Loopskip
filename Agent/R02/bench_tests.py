"""CPU-only unit tests of native sharding, quarantine and idempotent recovery.
No model load, environment rollout, network or service. All fixture DBs are temporary.
"""
import anyio,hashlib,json,sqlite3,tempfile,time
from pathlib import Path
from unittest.mock import patch
from vla_eval import __version__
from vla_eval.recording import RecordingStore
from vla_eval.orchestrator import Orchestrator
from bench_records import native,save,status,export,recover
from r02_bench import CutoffRunner,jobs_from,parse_deadline,stopping

def cutoff(root):
    fake=type('Store',(),dict(claim=lambda *args:1))()
    r=object.__new__(CutoffRunner)
    r._store=fake
    r.config={'output_dir':str(root)}
    async def bypass(self,cfg):return self._store.claim('x',1,None,2)
    with patch.object(Orchestrator,'_run_benchmark',bypass):
        r.deadline=time.time()+10
        assert anyio.run(r._run_benchmark,{})==1
        r.deadline=time.time()-1
        assert anyio.run(r._run_benchmark,{}) is None
        assert r._store.claim()==1

def main(root):
    cutoff(root)
    assert parse_deadline('2026-12-15T23:35:00Z')==1797377700.
    jobs=jobs_from(Path(__file__).resolve().parent/'cohorts/seed.json')[:4]
    assert [j['policy'] for j in jobs]==['A','G6','A','G6']
    plan=dict(eval_id='unit',name='unit',jobs=jobs,queue=jobs,start=time.time(),harness=__version__,
              max_steps={'libero_spatial':400,'libero_object':400},batch=2,shards=2,threads=6,wait_ms=1500)
    save(root/'plan.json',plan)
    (root/'traces').mkdir()
    assert status(root)['missing']==4
    db=root/'recording-unit.sqlite';entry='unit-R02Queue'
    s=RecordingStore(db)
    s.set_run_metadata('unit',{})
    s.upsert_eval_metadata(entry,'R02Queue',dict(benchmark='R02Queue',harness_version=__version__,mode='sync',config={}))
    s.seed_queue(entry,list(range(4)))
    for idx,st in enumerate(['fail','error']):
        job=jobs[idx]
        s.upsert_episode_result(sid='fixture',eid=f'e{idx}',eval_id=entry,task_name=job['name'],
            episode_id=0,status=st,metrics={'success':False,'initial_state_sha256':'a'*64},
            steps=400 if st=='fail' else 0,elapsed_sec=1.,context=dict(job,task_idx=idx,episode_idx=0),
            jsonl_path='fixture.jsonl',failure_reason='fixture' if st=='error' else None,failure_detail=None)
        if idx==1:s.finish(entry,idx)
    s.close()
    before=hashlib.sha256(db.read_bytes()).hexdigest()
    actual=status(root)
    assert (actual['valid'],actual['success'],actual['missing'],actual['errors'])==(1,0,3,1)
    # A native task failure with deliberately omitted step artifacts must be quarantined
    # from scored exports, while recovery must preserve this task failure.
    summary=export(root)
    assert summary['quarantined']==1 and summary['valid']==0 and summary['errors']==2
    assert hashlib.sha256(db.read_bytes()).hexdigest()==before
    assert recover(root)
    assert [r['done'] for r in native(root)[2]]==[1,0,0,0]
    assert status(root)['valid']==1 and status(root)['success']==0
    s=RecordingStore(db)
    assert s.claim(entry,0,None,2)==1
    assert s.claim(entry,1,None,2)==2
    s.close()
    print('PASS: deadline gate, UTC offset, missing DB, native error handling, partial snapshot, preserved failure, live claims')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='r02-bench-test-') as tmp:
        main(Path(tmp))
