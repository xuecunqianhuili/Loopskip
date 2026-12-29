"""One-shot repair of a SIGTERM *after* a native terminal but before recorder.close.
Never rerun a completed policy. Preserve recorder preimage and all unmodified input files.
"""
import hashlib,json,sys,sqlite3,shutil,fcntl,os,contextlib
from pathlib import Path as P
import paired
from recheck import read,rows,same,verify_plan
sys.path.insert(0,str(P(__file__).resolve().parents[1]/'bin'))
from master import W,R,now,sha,save,log
from vla_eval.recording import RecordingStore,EpisodeRecorder,DEFAULT_FILENAME_STEM,recording_filename_context
from hbridge_recovery import require_stopped
assert __debug__ and W==P.cwd() and sys.argv[1:]==[str(W),R,'104d6901-8a0c-4722-9112-a7464e054d82']
eid=sys.argv[-1];tag='dev_Adaptive';ev=R+'_'+tag;bench=ev+'-RoboTwinR23'
base=W/'runtime'/tag;root=W/'records'/ev;d=root/'episodes'/eid;db=root/('recording-'+ev+'.sqlite')
out=W/'checks'/('recovery_'+eid);out.mkdir(exist_ok=True)
spec=read(base/'spec.json');assert spec['eval_id']==ev and spec['run_id']==R
for n,h in spec['signature'].items():assert sha(n)==h
for n,h in read('runtime/final_seal.json')['files'].items():assert sha(n)==h
assert all(sha(n)==h for n,h in read('runtime/dev_admission.json')['sources'].items() if n.startswith('checks/'))
with contextlib.ExitStack() as stack:
 for lock in ['runtime/deploy.lock',base/'lock',base/'rebuild.lock']:
  f=stack.enter_context(open(lock,'a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 require_stopped(stack,tag,spec,root)
 e=read(d/'episode.json');item=117;key=e['key'];sid=e['sid'];m=read(spec['manifest']);row=m['rows'][item]
 assert row==read(d/'input.json')==read(root/'manifest.json')['rows'][item]
 assert key==row['key']=='dev.place_burger_fries.clean.53580001'
 assert e['eid']==eid and e['run_id']==R and e['eval_id']==ev and e['shard_id']==0 and e['env_pid']==2411072
 cfg=root/f'shard_0_{sid}.config.json'
 launch=paired.launch_identity(cfg,'Adaptive',ev)
 assert launch['env_pid']==e['env_pid']
 orig,=[r for r in rows(W/'logs/stages.jsonl') if r['pid']==e['env_pid'] and 'exit_code' in r and r['run_id']==R and r['tag']=='dev_Adaptive_run_0']
 assert orig['exit_code']==-15 and 'SIM native_terminal '+key in P(orig['log']).read_text()
 events=rows(d/'sim_events.jsonl');t=events[-1]
 assert [r['event'] for r in events]=='candidate expert_setup expert_play expert_end rollout_setup rollout_ready initial_comparison native_terminal'.split()
 assert t['pid']==e['env_pid'] and t['success'] and t['termination']=='eval_success'
 same(row,t,'key run_id task setting seed step_limit instruction initial','original sealed scene')
 assert read(d/'initial_verified.json')['initial']==t['initial']
 controls=rows(d/'controls.jsonl');sim=rows(d/'sim_steps.jsonl');req=rows(d/'requests.jsonl');srv=rows(d/'service_requests.jsonl');obs=rows(d/'sim_obs.jsonl')
 assert len(controls)==len(sim)==t['steps']==220 and len(req)==len(srv)==len(obs)==t['plans']==10
 for k,(a,b) in enumerate(zip(controls,sim)):
  assert a['step_id']==k==b['step']-1 and a['plan_idx']==b['plan']==k//24 and a['offset']==b['offset']==k%24
  assert a['done']==b['done']==b['success']==(k==219) and a['qpos']==b['qpos']
  assert b['run_id']==R and b['key']==key and (not k or b['before']==sim[k-1]['after'])
 start=read(d/'service_start.json');end=read(d/'service_end.json')
 assert start['eid']==eid and start['pid']==end['pid']==launch['service_pid'] and end['plans']==10 and end['result']=={}
 assert not (d/'result.json').exists() and not (d/'modules.json').exists()
 assert all({k:a[k] for k in b}==b for a,b in zip(req,srv))
 fields='task setting seed instruction steps step_limit success termination plans render initial setup_s sim_start sim_end'.split()
 last=controls[-1]['end_ns']
 result={**{k:t[k] for k in fields},**e,'gpu':start['gpu'],'service_pid':start['pid'],'native_wall_s':t['wall_s'],'end_ns':last,'wall_s':(last-e['start_ns'])/1e9,'build_s':t['setup_s'],'plans_file':str(d/'requests.jsonl'),'steps_file':str(d/'controls.jsonl'),
   'recovery':dict(kind='native_terminal_before_recorder_close',proof=str(out/'proof.json'),missing=['closed','service metrics','original recorder end_ns','original recorder build_s','modules.json'],time_source='end_ns = last control end_ns. build_s = native setup_s. elapsed is through last control only.')}
 _,net=paired.frozen(W/'router/frozen/verified.json')
 audit=paired.AuditRoutes('Adaptive',net['Adaptive'])
 for i in range(10):verify_plan(d,result,i,obs[i],req[i],controls,True,route_checker=audit)
 assert len(audit.requests)==10
 evidence={str(p):sha(p) for p in [*d.rglob('*'),cfg,P(orig['log']),P(__file__).resolve(),base/'spec.json',P(spec['manifest'])] if p.is_file()}
 ctx={k:e[k] for k in ('key','shard_id','num_shards','run_id','eval_id','policy')}
 ctx.update(name=key,index=item,task_idx=item,episode_idx=0,recovery=result['recovery'])
 def write(path):
  store=RecordingStore(path);c=store._conn
  with store.transaction():
   assert c.execute("select eval_id from run_metadata").fetchone()==(ev,)
   q=c.execute('select * from work_queue order by item').fetchall()
   assert len(q)==200 and q[item]==(bench,item,item,0,0)
   assert not c.execute('select 1 from episode_results where task_name=? or eid=?',(key,eid)).fetchone()
   assert not c.execute('select 1 from step_rows where eid=?',(eid,)).fetchone()
   rec=EpisodeRecorder(store=store,sid=sid,eid=eid,eval_id=bench,output_dir=path.parent/'episodes',filename_stem=DEFAULT_FILENAME_STEM,context=ctx,filename_context=recording_filename_context(benchmark_safe_name='RoboTwinR23',task_idx=item,episode_id=0))
   for a in controls:rec.record_step(step=a['step_id'],**a)
   rec.close(status='success' if t['success'] else 'fail',metrics=result,task_name=key,steps=len(req),elapsed_sec=result['wall_s'])
   store.finish(bench,item)
   q[item]=(bench,item,item,0,1)
   assert q==c.execute('select * from work_queue order by item').fetchall()
   assert c.total_changes==len(controls)+2,c.total_changes
   assert [json.loads(x[0]) for x in c.execute('select fields from step_rows where sid=? and eid=? order by step_id',(sid,eid))]==controls
   assert json.loads(c.execute('select metrics from episode_results where eid=?',(eid,)).fetchone()[0])==result
   assert c.execute('pragma quick_check').fetchone()==('ok',)
  store.close()
 before=out/'before.sqlite';test=out/'test.sqlite'
 if not before.exists():shutil.copyfile(db,before)
 assert sha(before)==sha(db)
 if test.exists():test=out/('test_'+str(os.getpid())+'.sqlite')
 shutil.copyfile(before,test);write(test)
 proof=dict(run_id=R,eval_id=ev,when=now(),item=item,job=orig,sid=sid,eid=eid,key=key,sha256=evidence,before=sha(before),test=sha(test),metrics=result,service_end=end,requests=audit.requests,aborted_after_terminal=True)
 save(out/'verified.json',proof)
 assert sha(before)==sha(db) and all(sha(k)==h for k,h in evidence.items())
 write(db)
 proof.update(after=sha(db),committed=now());save(out/'proof.json',proof)
 save(d/'result.json',result)
 log('logs/repairs.jsonl',dict(stage='post_terminal_recording',key=key,eid=eid,proof=str(out/'proof.json'),digest=sha(out/'proof.json'),original_db=sha(before),new_db=sha(db)))
 print(key,'recovered via EpisodeRecorder from native event',len(controls),len(srv),out)
