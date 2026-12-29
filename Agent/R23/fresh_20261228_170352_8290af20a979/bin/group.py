import sys,os,json,subprocess as sp,uuid,fcntl,time,sqlite3,signal,hashlib,shlex
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from master import read,save,sha,sign,gpu,now,log,stop,W,R
def launch(script,args,tag,role,u):
 cmd=['bash','bin/submit',str(W),R,'--tag',tag,'--gpu',u,'--role',role,'--','python',script,*map(str,args)]
 print(now(),shlex.join(cmd),flush=True);return sp.Popen(cmd)
def select(count,exclude=(),minfree=8500):
 while True:
  devices=gpu()
  eligible=sorted((v for v in devices if v['uuid'] not in exclude and v['free']>=minfree and v['util']<85),key=lambda g:-(g['free']-40*g['util']))
  if len(eligible)>=count and os.getloadavg()[0]<140:
   log('logs/selection.jsonl',dict(stage='group',eligible=eligible,chosen=eligible[:count],load=os.getloadavg()))
   return [g['uuid'] for g in eligible[:count]]
  time.sleep(20)
def group(label,policy,manifest,envs,services,bundle=None,align=False,resume=False):
 assert W==P.cwd() and all(read(f'checks/{k}_pair.json')['valid'] for k in ('clean','randomized'))
 manifest=P(manifest).resolve();rows=read(manifest)['rows']
 assert rows and all(r['run_id']==R for r in rows) and len(rows)>=len(envs)>=len(services)>0
 ev=R+'_'+label
 d=W/'runtime'/label;d.mkdir(exist_ok=True)
 lock=open(d/'lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 sources=sign();sources.update({str(p):sha(p) for p in [manifest,W/'src/cohort.py']})
 entry='src/cohort.py'
 if label in ('cal_Adaptive','dev_Adaptive','dev_Fixed42'):
  entry='src/confirmed.py'
  sources[str(W/entry)]=sha(W/entry)
 if policy!='F60':
  assert bundle
  sources.update({str(p):sha(p) for p in [P(bundle),P(bundle).with_suffix('.json'),W/'src/router.py']})
 obj=dict(run_id=R,policy=policy,eval_id=ev,bundle=str(bundle) if bundle else None,
          align_start=align,manifest=str(manifest),count=len(rows),n=len(envs),replicas=len(services),signature=sources)
 if resume:
  assert read(d/'spec.json')==obj
  if (d/'complete.json').exists():return read(d/'complete.json')
  from hbridge_recovery import recover
  print('RECOVERY',recover(obj,lock),flush=True)
 else:
  assert not (d/'spec.json').exists()
  save(d/'spec.json',obj)
 current=d/uuid.uuid4().hex[:12];current.mkdir()
 path=current/'job.json';save(path,obj)
 log(d/'attempts.jsonl',dict(start=now(),path=str(path),envs=envs,services=services,signature=sha(path)))
 args=['--work',W,'--run-id',R,'--job',path,'--signature',sha(path),'--action-loops',4,'--steps',2]
 def start(role,u,i):
  return launch(entry,[*args,'--role',role,'--index',i],label+'_'+role+'_'+str(i),role,u)
 ps=[];workers=[]
 try:
  for i,u in enumerate(services):ps.append(start('serve',u,i))
  deadline=time.monotonic()+420
  while not all((current/f'server_{i}.json').exists() for i in range(len(ps))):
   if time.monotonic()>deadline or any(p.poll() is not None for p in ps):raise RuntimeError('serve failed')
   time.sleep(1)
  for i,u in enumerate(envs):workers.append(start('run',u,i))
  while any(w.poll() is None for w in workers):
   if any(p.poll() is not None for p in ps):raise RuntimeError('server exited prematurely')
   time.sleep(2)
  db=W/'records'/ev/f'recording-{ev}.sqlite'
  conn=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True);conn.row_factory=sqlite3.Row
  q=list(conn.execute('select * from work_queue order by item'))
  terminals=list(conn.execute("select * from episode_results where status in ('success','fail')"))
  if any(p.returncode for p in workers) or len(q)!=len(rows) or not all(k['done'] for k in q) or len(terminals)!=len(rows):
   raise RuntimeError(f'check {db} for incomplete work, terminal count {len(terminals)}/{len(rows)}')
  ok={};outputs=[]
  for ep in terminals:
   f=db.parent/'episodes'/ep['eid']/'result.json';r=read(f)
   assert r['run_id']==R and r['policy']==policy and r['key'] not in ok
   assert r['plans']>0 and (r['success'] or r['steps']==r['step_limit'])
   ok[r['key']]=r
  for row in rows:
   z=ok[row['key']]
   assert all(z[k]==row[k] for k in ('task','setting','seed','instruction','step_limit'))
   outputs.append(z)
  report=dict(run_id=R,eval_id=ev,manifest_sha256=sha(manifest),attempt=str(current),results=outputs,finished=now())
  save(d/'complete.json',report)
  return report
 finally:
  for p in [*workers,*ps]:stop(p)
