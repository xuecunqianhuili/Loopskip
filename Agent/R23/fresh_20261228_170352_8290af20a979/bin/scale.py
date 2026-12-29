import os,sys,time,fcntl,subprocess as sp
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import W,R,sha,sign,group,now,read,save,select,log
assert sys.argv[1:3]==[str(W),R] and W==P.cwd()
resume=sys.argv[3:]==['--resume']
assert resume or len(sys.argv)==3
with open('runtime/scale.lock','w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 paths=[W/'checks'/f'{k}_pair.json' for k in ['clean','randomized']]
 while not all(t.exists() for t in paths):time.sleep(3)
 pairs=[read(t) for t in paths]
 assert all(p['run_id']==R and p['valid'] and p['exact'] for p in pairs) and any(p['feedback_observed'] for p in pairs)
 assert read('runtime/state.json')['signature']==sign()
 rows=[{k:p['native']['result'][k] for k in ['run_id','key','task','setting','seed','instruction','initial','step_limit']} for p in pairs]
 manifest=W/'plans/engineering_replay.json'
 spec=dict(run_id=R,rows=rows,protocol=sha('plans/protocol.json'))
 if manifest.exists():assert resume and read(manifest)==spec
 else:save(manifest,spec)
 cfg=W/'runtime/scale.json'
 if resume:
  c=read(cfg);assert c['run_id']==R and c['manifest']==sha(manifest)
 else:
  # Choose separate devices for one model, two renderers and a separate verification worker.
  u=select(4,minfree=9000)
  c=dict(run_id=R,manifest=sha(manifest),service=u[0],envs=u[1:3],pilot=u[3],ts=now());save(cfg,c)
 print('SCALE',c,flush=True)
 for label,envs in [('eng_parallel',c['envs']),('eng_single',c['envs'][:1])]:
  submitted=(W/'runtime'/label/'spec.json').exists()
  if submitted and not resume:raise ValueError('use --resume')
  group(label,'F60',manifest,envs,[c['service']],align=len(envs)>1,resume=submitted)
 sp.run([sys.executable,'checks/throughput.py','--single',R+'_eng_single','--parallel',R+'_eng_parallel','--pair',paths[0],'--pair',paths[1]],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
 print('THROUGHPUT COMPLETE',now())
