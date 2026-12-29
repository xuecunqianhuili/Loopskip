"""Start exactly the sealed, paired Dev200 study after validating both scene and policy seals."""
from pathlib import Path as P
import os,sys,json,time,fcntl,shlex,subprocess as sp
sys.path.insert(0,str(P(__file__).resolve().parent))
from master import W,R,read,save,sha,sign,now,log
from resources import sample
def healthcheck():
 # Require repeated slack. The 20-episode calibration peaked at 8830 MiB
 # per environment, scene preparation at 9854 MiB, and the B1 service at 4334.
 history=[]
 while True:
  try:x=sample()
  except Exception as e:
   log('logs/dev_admission.jsonl',dict(sample_error=repr(e)));time.sleep(10);continue
  history=(history+[x])[-3:]
  log('logs/dev_admission.jsonl',x)
  if len(history)<3:time.sleep(5);continue
  def good(v):
   return not v['jobs'] and v['temp']<76 and v['bw']<60 and v['external_bw']<55 and v['power']<.78*v['power_cap']
  def ok(u,t):return all(good(d['devices'][u]) and d['devices'][u]['free']>=t for d in history)
  env=[u for u in x['devices'] if ok(u,11776)]
  universe=[u for u in x['devices'] if ok(u,7900)]
  psi=max(d['cpu_psi'] for d in history)
  free=sum(d['free_cores'] for d in history)/len(history)
  cap=5 if psi<28 and free>4 else 4 if psi<36 and free>2.9 else 3
  n=min(cap,len(env),len(universe)-2)
  if n>=3 and free>=.7*n and psi<46 and min(d['ram_gib'] for d in history)>128:
   return n,2,dict(eligible_env=env,eligible_total=universe,psi=psi,free=free,history=history)
  print(now(),'Waiting for shared GPU headroom',len(env),len(universe),psi,free,flush=True);time.sleep(15)
def main():
 assert sys.argv[1:]==[str(W),R] and W==P.cwd() and sign()==read('runtime/state.json')['signature']
 lock=open('runtime/first_dev.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not P('runtime/post_dev.json').exists()
 man=W/'scenes/dev/manifest.json';v=W/'router/frozen/verified.json'
 while not man.with_suffix('.sha256').exists():time.sleep(10)
 print('PREFLIGHT',now(),flush=True)
 os.environ['CUDA_VISIBLE_DEVICES']=''
 sys.path.insert(0,str(W/'checks'))
 from paired import dev_manifest,frozen
 m=dev_manifest(man,True);proof,models=frozen(v)
 f=read('runtime/final_seal.json')
 assert f['run_id']==R and f['signature']==proof['signature']==read('checks/cal20_audit.json')['frozen']
 for a,h in f['files'].items():assert sha(a)==h,a
 keys={r['seed'] for r in m['rows']}
 for stream in ['training','training_bimanual','calibration']:
  assert not keys.intersection(r['seed'] for r in read('scenes/'+stream+'/manifest.json')['rows'])
 assert not keys.intersection(r['seed'] for r in read('plans/engineering_replay.json')['rows'])
 n,s,check=healthcheck()
 cmd=[sys.executable,'-u','bin/post.py',str(W),R,'dev','--shards',str(n),'--replicas',str(s)]
 record=dict(ts=now(),run_id=R,command=shlex.join(cmd),proof=proof['signature'],input=sha(man),
   sources={i:sha(i) for i in ['bin/dispatch_dev.py','bin/resources.py','bin/post.py','bin/submit.py','bin/active',
    'src/hbridge_recovery.py','checks/paired.py','checks/recheck.py']},resources=check,shards=n,replicas=s,batch=1)
 attempt=P('runtime/dev_admission.json')
 assert not attempt.exists();save(attempt,record)
 print(now(),record['command'],flush=True)
 sp.run(cmd,check=True)
 print('DEV TERMINALS READY',now(),flush=True)
if __name__=='__main__':main()
