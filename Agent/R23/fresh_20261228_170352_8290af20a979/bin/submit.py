"""Record a signed local subprocess launch and its outcome in this run's journal."""
import os,sys,subprocess as sp,fcntl,datetime as dt,json,hashlib,uuid,shlex,signal,argparse
from pathlib import Path as P
W=P(os.environ['WORK']);R=os.environ['RUN_ID']
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
def log(d):
 with open('logs/stages.jsonl','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  print(json.dumps(dict(d,ts=now()),ensure_ascii=False),file=f,flush=True)
p=argparse.ArgumentParser()
for k in ['work','run-id','tag','gpu','role']:p.add_argument('--'+k,required=True)
p.add_argument('cmd',nargs=argparse.REMAINDER)
a=p.parse_args();assert W==P.cwd()==P(a.work) and R==a.run_id
s=json.load(open('runtime/state.json'));assert s['run_id']==R and s['signature']['plans/protocol.json']==sha('plans/protocol.json')
assert all(json.load(open('checks/'+setting+'_pair.json'))['valid'] for setting in ('clean','randomized'))
assert a.tag.replace('_','').replace('-','').isalnum()
fp=open('runtime/'+a.tag+'.lock','w');fcntl.flock(fp,fcntl.LOCK_NB|fcntl.LOCK_EX)
cmd=a.cmd[1:] if a.cmd[0]=='--' else a.cmd
assert cmd[0]=='python' and cmd[1].endswith('.py') and W in P(cmd[1]).resolve().parents
if a.gpu!='cpu': assert a.gpu.startswith('GPU-')
argv=[sys.executable,'-u',*cmd[1:]]
job=dict(tag=a.tag,id=uuid.uuid4().hex[:10],gpu=a.gpu,role=a.role,run_id=R,cmd=shlex.join(argv),work=str(W),
         script=sha(cmd[1]),protocol=s['signature']['plans/protocol.json'],start=now())
path=W/'logs'/(a.tag+'_'+job['id']+'.log')
with path.open('x') as f:
 tree=a.tag.startswith('replay_') and a.role=='run'
 child=sp.Popen(argv,start_new_session=tree,stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if a.gpu=='cpu' else a.gpu,PYTHONHASHSEED='0'))
 job.update(pid=child.pid,log=str(path),supervisor=os.getpid());log(job);print(json.dumps(job))
 def stop(*_):
  if child.poll() is None:
   if tree:os.killpg(child.pid,signal.SIGTERM)
   else:child.terminate()
 signal.signal(signal.SIGTERM,stop)
 rc=child.wait()
log(dict(job,exit_code=rc,end=now()));sys.exit(rc)
