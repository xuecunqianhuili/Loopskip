"""One framework server or shard, run-scoped. No direct policy for rollouts."""
import argparse,hashlib,json,os,time
from pathlib import Path as P
W=P(os.environ['WORK']);R=os.environ['RUN_ID']
def read(p):return json.loads(P(p).read_text())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def write(p,obj):
 t=p.with_suffix('.temp');t.write_text(json.dumps(obj,ensure_ascii=False)+'\n');os.replace(t,p)
def factory(row,folder):
 import sim
 ep=sim.env_factory(row,folder)
 if JOB['align_start'] and not READY.exists():
  raw=ep.obs
  def obs():
   value=raw()
   if ep.plans==1 and not READY.exists():
    write(READY,dict(key=row['key'],run_id=R,pid=os.getpid(),ready_ns=time.time_ns()))
    until=time.monotonic()+400
    while not all((READY.parent/f'ready_{i}.json').exists() for i in range(JOB['n'])):
     if time.monotonic()>until:raise TimeoutError('other shard did not initialize')
     time.sleep(.05)
    print('START_ALIGNED',row['key'],time.time_ns(),flush=True)
   return value
  ep.obs=obs
 return ep
def main():
 global JOB,READY
 p=argparse.ArgumentParser()
 for k in ['work','run-id','job','signature','role']:p.add_argument('--'+k,required=True)
 p.add_argument('--index',type=int,required=True)
 p.add_argument('--action-loops',type=int,choices=[4],required=True)
 p.add_argument('--steps',type=int,choices=[2],required=True)
 a=p.parse_args()
 assert P(a.work)==W==P.cwd() and a.run_id==R and sha(a.job)==a.signature
 JOB=read(a.job)
 assert JOB['run_id']==R and all(sha(p)==d for p,d in JOB['signature'].items())
 import hbridge
 out=P(a.job).parent
 kind=JOB['policy']
 if a.role=='serve':
  from policy_r23 import Policy
  router=None
  if kind!='F60':
   from router import load_router
   router=load_router(JOB['bundle'])
  model=Policy(router=router,action_loops=a.action_loops,steps=a.steps)
  write(out/f'loaded_{a.index}.json',dict(run_id=R,model=model.info,router=JOB['bundle'],signature=a.signature))
  return hbridge.serve(model.predict,out/f'server_{a.index}.json',policy=kind)
 assert a.role=='run'
 READY=out/f'ready_{a.index}.json'
 server=read(out/f"server_{a.index%JOB['replicas']}.json")
 assert server['run_id']==R and server['policy']==kind
 rows=read(JOB['manifest'])['rows']
 assert len(rows)==JOB['count']
 result=hbridge.run(rows,factory,server['url'],JOB['eval_id'],a.index,JOB['n'],policy=kind)
 write(out/f'results_{a.index}.json',result)
if __name__=='__main__':main()
