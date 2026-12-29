"""Device admission only. Defer signed shard launches until a rendering slot is available."""
import sys,time,subprocess as sp,os,hashlib,fcntl,signal,sqlite3,json
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import deploy,group,resources_nvml as resources
from master import W,R,read,sha,log,now,sign
real_launch=group.launch
class Slot:
 def __init__(self,script,args,tag,role,slot):
  assert role=='run' and slot==f'deferred-shard-{args[-1]}' and script=='src/confirmed.py'
  self.cmd=(script,args,tag,role);self.tag=tag;self.p=None;self.uuid=None;self.cancel=False;self.returncode=None;self.hot=0
 def poll(self):
  if not self.cancel and not pool.shutdown:pool.update()
  if self.p is not None:self.returncode=self.p.poll()
  return self.returncode
 def terminate(self):
  self.cancel=True;pool.shutdown=True
  if self.p is not None:self.p.terminate()
  else:self.returncode=-15
 def wait(self,timeout=None):
  if self.p is not None:self.returncode=self.p.wait(timeout)
  return self.returncode
 def kill(self):
  if self.p is not None:self.p.kill()
class Pool:
 def __init__(self):
  self.slots=[];self.servers=[];self.next=0.;self.shutdown=False;self.good=time.monotonic();self.bad_since={}
 def sample(self):
  try:
   x=resources.sample();self.good=time.monotonic()
   return x
  except (sp.SubprocessError,OSError,ValueError) as e:
   log('logs/pool.jsonl',dict(stage='device_error',error=repr(e)))
   if time.monotonic()-self.good>110:raise
   return None
 def eligible(self,x,mem):
  return [u for u,g in x['devices'].items() if not g['jobs'] and g['free']>=mem and g['temp']<76 and g['bw']<60 and g['external_bw']<55 and g['power']<g['power_cap']*.78]
 def admit(self,label,n_env,n_server,allowed):
  assert n_env==signed['shards'] and n_server==signed['replicas'] and allowed is None
  self.label=label
  while True:
   x=self.sample()
   if x is not None:
    available=self.eligible(x,6912)
    available.sort(key=lambda u:x['devices'][u]['free'])
    # Preserve rendering capacity. Prefer services with more headroom on non-render cards.
    available=[u for u in reversed(available) if x['devices'][u]['free']<10900]+[u for u in available if x['devices'][u]['free']>=10900]
    # Leave cards with more VRAM to the renderers.
    services=available[:n_server]
    render=set(self.eligible(x,3500))-set(services)
    good=len(services)==n_server and len(render)>=1 and x['cpu_psi']<45 and x['free_cores']>=.08 and x['ram_gib']>120
    log('logs/pool.jsonl',dict(**x,stage='admission',label=label,ok=good,servers=services,available_env=list(render)))
    if good:
     self.servers=services
     return [f'deferred-shard-{i}' for i in range(n_env)],services
   time.sleep(5)
 def launch(self,script,args,tag,role,uuid):
  if role=='serve':
   assert uuid in self.servers
   return real_launch(script,args,tag,role,uuid)
  item=Slot(script,args,tag,role,uuid);self.slots.append(item)
  return item
 def update(self):
  if self.shutdown or time.monotonic()<self.next:return
  self.next=time.monotonic()+7
  x=self.sample()
  if not x:return
  active=[j for j in self.slots if j.p and j.p.poll() is None]
  pending=[j for j in self.slots if j.p is None and not j.cancel]
  for a in active:
   v=x['devices'][a.uuid]
   a.hot=a.hot+1 if v['external_bw']>=58 or v['power']>.9*v['power_cap'] or v['bw']>=82 or x['cpu_psi']>76 else 0
   if v['free']<1700 or v['temp']>=81 or x['ram_gib']<28 or a.hot>=3:
    if a.p.poll() is None:
     log('logs/pool.jsonl',dict(stage='retire',supervisor=a.p.pid,uuid=a.uuid,tag=a.tag,resource=v))
     print('YIELD ONE ENV',now(),a.tag,a.uuid,flush=True)
     a.p.terminate()
  taken=set(self.servers)|{a.uuid for a in active}
  choices=[u for u in self.eligible(x,3500) if u not in taken]
  choices.sort(key=lambda u:-(x['devices'][u]['free']-45*x['devices'][u]['external_bw']))
  # Low-priority jobs under CPU contention. Admit up to two renderers while
  # cores are busy. At higher idle core counts scale up to five as before.
  limit=0 if x['cpu_psi']>=47 or x['ram_gib']<120 or x['free_cores']<.06 else 2
  cap=min(len(choices),max(0,limit-len(active)))
  plans=[(j.tag,u) for j,u in zip(pending,choices[:cap])]
  log('logs/pool.jsonl',dict(**x,stage='running',label=self.label,active=[(a.tag,a.uuid) for a in active],pending=[a.tag for a in pending],start=plans))
  for slot,(_,u) in zip(pending,plans):
   slot.uuid=u;slot.p=real_launch(*slot.cmd,u)
def guard(label,uuids):
 assert set(pool.servers).issubset(uuids)
 return resources.Guard(label,pool.servers)
if __name__=='__main__':
 assert len(sys.argv)==4 and sys.argv[1:3]==[str(W),R] and P.cwd()==W and sys.argv[3] in ['Fixed42','Adaptive']
 assert sign()==read('runtime/state.json')['signature']
 mode=sys.argv[3];label='dev_'+mode
 signed=read('runtime/post_dev.json')
 assert signed['run_id']==R and signed['stage']=='dev'
 for path,h in signed['hashes'].items():assert sha(path)==h,path
 for path,h in read('runtime/final_seal.json')['files'].items():assert sha(path)==h,path
 spec=read('runtime/dev_admission.json')
 assert spec['run_id']==R and sha('scenes/dev/manifest.json')==spec['input']
 for path,h in spec['sources'].items():
  if path!='bin/resources.py':assert sha(path)==h,path
 if mode=='Adaptive':assert read('checks/dev_Fixed42.json')['n']==200
 if P('runtime',label,'spec.json').exists() and P('records',R+'_'+label,'episodes').exists():
  sp.run([sys.executable,'checks/checkpoint.py',str(W),R,label],check=True)
 # This endpoint may only join shards against an empty, fully committed queue.
 ev=R+'_'+label;db=W/'records'/ev/('recording-'+ev+'.sqlite')
 with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
  assert con.execute('select count(*) from work_queue where done=1').fetchone()==(200,)
  assert con.execute("select count(*),count(distinct task_name) from episode_results where status in ('success','fail')").fetchone()==(200,200)
  assert con.execute("select eval_id from run_metadata").fetchone()==(ev,)
 args=['bin/deploy.py',str(W),R,label,'--shards',str(signed['shards']),'--replicas',str(signed['replicas'])]
 if P('runtime',label+'_launch.json').exists():args.append('--resume')
 log('logs/pool.jsonl',dict(stage='launch',args=args,argv=sys.argv,signatures={p:sha(p) for p in ['bin/drain.py','bin/resources_nvml.py','bin/live_nvml.py','bin/resources.py','checks/checkpoint.py','bin/deploy.py','bin/group.py']}))
 # The original deploy/group functions validate the immutable spec, acquire
 # the lock, reconcile the real queue, verify every result and stop servers.
 # Install only these three resource-scheduling callbacks in this process.
 pool=Pool()
 deploy.admit=pool.admit;deploy.Guard=guard;group.launch=pool.launch
 sys.argv=args
 os.nice(6)
 deploy.main()
