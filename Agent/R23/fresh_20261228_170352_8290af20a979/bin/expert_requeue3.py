"""Requeue a sealed scene only after a pre-inference expert rejection.
All mutations use the official recording store, under its BEGIN IMMEDIATE.
No transient or active claim or attempted prediction is eligible.
"""
import os,sys,sqlite3,fcntl,time,collections,json,hashlib,shlex
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from master import W,R,read,sha,log,now
from vla_eval.recording import RecordingStore
assert __debug__ and sys.argv[1:3]==[str(W),R] and P.cwd()==W
assert len(sys.argv)==5 and sys.argv[3] in ('Fixed42','Adaptive') and sys.argv[4] in ('--test','--commit')
kind=sys.argv[3];mode=sys.argv[4];tag='dev_'+kind;ev=R+'_'+tag
d=W/'records'/ev;db=d/f'recording-{ev}.sqlite';bench=ev+'-RoboTwinR23'
base=W/'runtime'/tag
guard=open(base/'rebuild.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
spec=read(base/'spec.json')
assert spec['eval_id']==ev and spec['policy']==kind and spec['run_id']==R
for path,h in spec['signature'].items():assert sha(path)==h
m=read(d/'manifest.json')
assert m['run_id']==R and m['eval_id']==ev and m['policy']==kind and m['num_shards']==spec['n']
rows=read(spec['manifest'])['rows']
assert m['rows']==rows and len(rows)==200
assert db.exists() and db.resolve()==db
keys={r['key']:j for j,r in enumerate(rows)}
assert len(keys)==200
def snapshots(c,key):
 return c.execute('SELECT rowid,eid,sid,eval_id,context,steps,status,failure_reason,failure_detail FROM episode_results WHERE task_name=? ORDER BY rowid',(key,)).fetchall()
def check(c,key):
 i=keys[key];items=snapshots(c,key)
 if not items:return
 for _,eid,sid,be,context,steps,status,why,msg in items:
  if not (status=='error' and steps==0 and why=='env_start' and be==bench):return
  ctx=json.loads(context);ep=d/'episodes'/eid
  assert ep.resolve().parent==d/'episodes' and read(ep/'input.json')==rows[i]
  assert ctx['task_idx']==ctx['index']==i and ctx['run_id']==R and ctx['policy']==kind and ctx['key']==key and ctx['eval_id']==ev
  identity=read(ep/'episode.json')
  assert identity['sid']==sid and identity['eid']==eid and identity['run_id']==R and identity['eval_id']==ev and identity['key']==key
  if any((ep/a).exists() for a in ('service_start.json','service_requests.jsonl','result.json','requests.jsonl','controls.jsonl','sim_steps.jsonl','sim_obs.jsonl','plans','initial_verified.json','initial_mismatch.json')):return
  if not (ep/'sim_events.jsonl').is_file():return
  events=[json.loads(line) for line in open(ep/'sim_events.jsonl')]
  assert all(e['run_id']==R and e['key']==key for e in events)
  names=[e['event'] for e in events]
  cause=events[-2].get('reason')
  if names==['candidate','expert_setup','expert_play','expert_end','rejected','closed']:
   if cause not in ('expert planning failed','expert check_success false') or not msg.strip().endswith('Rejected: '+cause):return
  elif names==['candidate','expert_setup','expert_play','error','closed']:
   if rows[i]['task']=='open_microwave' and cause=='target_pose cannot be None for move action.':
    if not msg.strip().endswith('AssertionError: '+cause):return
    tb=events[-2]['traceback']
    if not all(v in tb for v in ('info = env.play_once()',str(W/'deps/RoboTwin/envs/open_microwave.py'),str(W/'deps/RoboTwin/envs/_base_task.py'),'in grasp_actor','target_pose=pre_grasp_pose',str(W/'deps/RoboTwin/envs/utils/action.py'))):return
   else:
    if rows[i]['task']!='put_bottles_dustbin' or cause!='list index out of range':return
    if not msg.strip().endswith('IndexError: '+cause):return
    tb=events[-2]['traceback']
    if 'info = env.play_once()' not in tb or str(W/'deps/RoboTwin/envs/put_bottles_dustbin.py') not in tb:return
    if 'left_action[1][0].target_pose[2] -= delta_dis' not in tb and 'right_action[1][0].target_pose[2] -= delta_dis' not in tb:return
  else:return
  if c.execute('SELECT 1 FROM step_rows WHERE eid=? LIMIT 1',(eid,)).fetchone():return
 if time.time()-(ep/'sim_events.jsonl').stat().st_mtime<18:return
 return items
def queue(c):return c.execute('SELECT eval_id,item,task_idx,shard_id,done FROM work_queue ORDER BY item').fetchall()
def evaluate(store,emit):
 c=store._conn
 assert c.execute('select eval_id from run_metadata').fetchone()[0]==ev
 claims=queue(c);assert len(claims)==len(keys)
 released=0
 error_only={k for k, in c.execute("SELECT task_name FROM episode_results GROUP BY task_name HAVING sum(status!='error')=0")}
 prior=collections.defaultdict(set)
 for f in (d/'episodes').iterdir():
  if not (f/'episode.json').is_file():continue
  info=read(f/'episode.json')
  assert info['run_id']==R and info['eval_id']==ev and info['eid']==f.name
  prior[info['key']].add(f.name)
 for be,i,j,owner,done in claims:
  assert be==bench and i==j
  if done!=1 or owner is None:continue
  key=rows[i]['key']
  if key not in error_only:continue
  eligible=check(c,key)
  if not eligible:continue
  eids=[a[1] for a in eligible]
  if json.loads(eligible[-1][4])['shard_id']!=owner:continue
  interrupted={}
  if prior[key]!=set(eids):
   if kind!='Adaptive' or i!=95 or key!='dev.place_can_basket.randomized.53470001':continue
   interrupted={'71b2b800-c61d-46da-a228-6d9467673ccd':2390563,'9d38e224-9b91-454c-8c35-cb5083be3aba':3727890}
   if prior[key]!=set(eids)|set(interrupted):continue
   jobs=[j for j in map(json.loads,open('logs/stages.jsonl')) if j['run_id']==R and j['tag']==tag+'_run_0' and j.get('exit_code')==-15]
   for eid,pid in interrupted.items():
    ep=d/'episodes'/eid
    assert sum(j['pid']==pid for j in jobs)==1
    assert read(ep/'episode.json')['env_pid']==pid and read(ep/'input.json')==rows[i]
    history=list(map(json.loads,open(ep/'sim_events.jsonl')))
    assert all(t['pid']==pid and t['run_id']==R and t['key']==key for t in history)
    assert [t['event'] for t in history] in (['candidate','expert_setup'],['candidate','expert_setup','expert_play'])
    assert not any((ep/a).exists() for a in ['initial_verified.json','service_start.json','service_requests.jsonl','result.json','sim_steps.jsonl','controls.jsonl','requests.jsonl','sim_obs.jsonl','plans'])
    assert c.execute('select count(*) from episode_results where eid=?',(eid,)).fetchone()[0]==0
  if len(eids)>=32:continue
  files={str(d/'episodes'/eid/file):sha(d/'episodes'/eid/file) for eid in eids+list(interrupted) for file in ('sim_events.jsonl','episode.json','input.json')}
  evidence=dict(evidence=files,eval_id=ev,stage='expert_rebuild',item=i,key=key,old_shard=owner,errors=eids,prior_stopped_before_policy=interrupted,mode=mode,script=sha(__file__),input_sha256=spec['signature'][spec['manifest']])
  if emit:log(base/'rebuild.jsonl',dict(**evidence,phase='candidate'))
  with store.transaction():
   old=queue(c)
   if old[i]!=(be,i,j,owner,1) or snapshots(c,key)!=eligible:continue
   assert not any(c.execute('select 1 from step_rows where eid=? limit 1',(eid,)).fetchone() for eid in eids+list(interrupted))
   assert all(sha(p)==h for p,h in files.items())
   assert not any((d/'episodes'/eid/name).exists() for eid in eids+list(interrupted) for name in ['service_start.json','service_requests.jsonl','result.json','sim_steps.jsonl','controls.jsonl','requests.jsonl','plans'])
   assert c.execute('select eval_id from run_metadata').fetchone()[0]==ev
   assert sha(spec['manifest'])==evidence['input_sha256']
   store.release([(be,i)])
   expected=old.copy();expected[i]=(be,i,j,None,0)
   assert queue(c)==expected and snapshots(c,key)==eligible
   assert c.execute('select changes()').fetchone()[0]==1
   evidence.update(before=hashlib.sha256(json.dumps(old).encode()).hexdigest(),after=hashlib.sha256(json.dumps(expected).encode()).hexdigest())
  if emit:log(base/'rebuild.jsonl',dict(**evidence,phase='released'))
  print('RELEASE',mode,now(),i,key,len(eids),flush=True);released+=1
 return released
if mode=='--test':
 import uuid
 f=W/'tmp'/('rebuild_test_'+uuid.uuid4().hex+'.sqlite')
 original=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=10)
 dest=sqlite3.connect(f)
 original.backup(dest);dest.close()
 assert original.total_changes==0
 original.close()
 store=RecordingStore(f)
 before=queue(store._conn)
 count=evaluate(store,False)
 assert evaluate(store,False)==0
 assert sum(a!=b for a,b in zip(before,queue(store._conn)))==count
 log('logs/rebuild_check.jsonl',dict(source=ev,copy=str(f),script=sha(__file__),changed=count,source_changes=0,second_pass_changes=0))
 print('TEST',ev,count)
 store.close()
else:
 assert any(r['source']==ev and r['script']==sha(__file__) and r['changed']>0 for r in map(json.loads,open('logs/rebuild_check.jsonl')))
 store=RecordingStore(db)
 try:
  while True:
   with open(base/'lock','a') as group_lock:
    try:fcntl.flock(group_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:pass
    else:break
   s=read('STATUS.json')
   if s['run_id']!=R or not any(j['job'].startswith(tag+'_run_') and P('/proc',str(j['pid'])).exists() for j in s['active']):break
   if (base/(kind+'.hold_rebuild')).exists():break
   evaluate(store,True)
   time.sleep(33)
 finally:store.close()
