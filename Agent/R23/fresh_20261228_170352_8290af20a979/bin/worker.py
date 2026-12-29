import argparse,os,json,sys,hashlib,time
from pathlib import Path as P
W=P(os.environ['WORK']); R=os.environ['RUN_ID']
def get(p): return json.loads(P(p).read_text())
def write(p,d): 
 t=p.with_suffix('.writing');t.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n');os.replace(t,p)
def digest(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def run():
 p=argparse.ArgumentParser()
 for k in ['work','run-id','job','sha256']:p.add_argument('--'+k,required=True)
 p.add_argument('--action-loops',type=int,choices=[4],required=True);p.add_argument('--steps',type=int,choices=[2],required=True)
 a=p.parse_args()
 assert W==P(a.work).resolve()==P.cwd() and R==a.run_id and digest(a.job)==a.sha256
 j=get(a.job);assert j['run_id']==R and all(digest(k)==v for k,v in j['signature'].items())
 out=P(a.job).with_suffix('.out.json')
 assert not out.exists() and W in out.resolve().parents
 os.environ['R23_JOB']=a.job
 print('R23_WORKER',os.getpid(),a.job,os.environ['CUDA_VISIBLE_DEVICES'],a,flush=True)
 mode=j['mode']; policy=j.get('policy','F60')
 import hbridge
 if mode in ['native','serve']:
  from policy_r23 import Policy
  options={}
  if policy!='F60':
   from router import load_router
   options['router']=load_router(j['bundle'])
  model=Policy(action_loops=a.action_loops,steps=a.steps,**options)
  if mode=='serve':return hbridge.serve(model.predict,j['ready'],policy=policy)
 import sim
 if mode=='native':
  from hbridge_native import native
  row=j['rows'][0].copy()
  for i in range(100):
   row['key']=f"engineering.{row['task']}.{row['setting']}.{row['seed']}"
   folder=W/'records/native'/j['id']/row['key']
   try:
    result=native(row,sim.env_factory,model,folder)
    write(out,[result]);return
   except sim.Rejected as e:
    print('REJECT',row,str(e),flush=True)
    if 'instruction' in row:raise
    row['seed']+=1
  raise RuntimeError('100 consecutive expert rejections')
 elif mode=='run':
  results=hbridge.run(j['rows'],sim.env_factory,j['url'],j['eval_id'],j['shard_id'],j['num_shards'],policy=policy)
  write(out,results)
 else: raise ValueError(mode)
if __name__=='__main__':run()
