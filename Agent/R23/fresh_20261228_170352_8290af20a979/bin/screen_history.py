"""Reconstruct the native expert's in-process history before a specific signed shard.
No conditioning on a policy outcome. No replay of actions or copying of any planner state.
The subsequent environment is always built afresh by src/confirmed.py, through the harness.
"""
import sys,os,hashlib,json,runpy,time,traceback,sqlite3
from pathlib import Path as P
from master import W,R,read,save,log,now,sha
def opt(name):return sys.argv[sys.argv.index('--'+name)+1]
entry='src/confirmed.py'
assert P.cwd()==W==P(opt('work')) and opt('run-id')==R and opt('role')=='run'
path=P(opt('job')); job=read(path)
assert sha(path)==opt('signature') and job['run_id']==R
meta=read(path.parent/'history.json')
assert meta['run_id']==R and meta['job']==sha(path) and int(opt('index'))==meta['shard']
assert job['signature'][str(W/entry)]==sha(entry)
for file,h in {**job['signature'],**meta['sources']}.items():assert sha(file)==h,file
m=read(job['manifest']); target=m['rows'][meta['item']]
assert m['run_id']==R and target['key']==meta['key'] and sha(m['attempts'])==m['attempts_sha256']
attempts=sorted(map(json.loads,open(m['attempts'])),key=lambda a:a['end_ns'])
original,=[a for a in attempts if a.get('scene')==target]
seq=[a for a in attempts if a['pid']==original['pid'] and a['end_ns']<original['end_ns']]
assert len(seq)==meta['length'] and all(a['run_id']==R for a in seq)
out=path.parent/'construction_history';out.mkdir()
def check_pending():
 ev=job['eval_id'];db=W/'records'/ev/('recording-'+ev+'.sqlite')
 c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
 assert c.execute("SELECT item FROM work_queue WHERE done=0").fetchall()==[(meta['item'],)]
 assert c.execute("SELECT count(*) FROM episode_results WHERE task_name=? AND status IN ('success','fail')",(target['key'],)).fetchone()==(0,)
 c.close()
check_pending()
log('logs/priming.jsonl',dict(stage='start',pid=os.getpid(),original_pid=original['pid'],key=target['key'],directory=str(out),plan=meta,argv=sys.argv,entry=entry))
import sim,scenes,scenes_expert3 as adapter
assert sim.prepare is adapter.original_prepare
adapter.CLASSIFIER=meta['sources']
outcomes=[]
for i,a in enumerate(seq):
 row=a['reservation']['row'];assert row['run_id']==R and row['key']!=target['key']
 for filename,h in a['hashes'].items():assert sha(P(a['reservation']['record_dir'])/filename)==h
 dest=out/('%03d'%i);dest.mkdir()
 scenes.seal(dest/'reservation.json',dict(row=row,attempt=a['reservation']['attempt'],run_id=R,replica_of=a['reservation']['record_dir'],record_dir=str(dest)))
 y=adapter.prepare(row,dest)
 events=list(map(json.loads,open(dest/'sim_events.jsonl')))
 assert not any(x['event']=='native_terminal' for x in events) and not (dest/'controls.jsonl').exists()
 outcome='accepted' if y else 'rejected'
 evidence=dict(index=i,key=row['key'],actual=outcome,original=a['outcome'],equal_initial=y['initial']==a['scene']['initial'] if y and a.get('scene') else None,dir=str(dest),events=sha(dest/'sim_events.jsonl'))
 outcomes.append(evidence)
 log('logs/priming.jsonl',dict(stage='prepared',pid=os.getpid(),**evidence))
check_pending()
assert sim.prepare is adapter.original_prepare and not sim._busy
save(out/'audit.json',dict(run_id=R,meta=meta,events=outcomes,policy_requests=0,actions=0,protocol=sha('plans/protocol.json')))
log('logs/priming.jsonl',dict(stage='enter_signed_shard',pid=os.getpid(),program=entry,launcher=sys.argv,job_sha=sha(path),source_sha=sha(entry)))
runpy.run_path(entry,run_name='__main__')
