"""Isolated one-query intervention. Explicit input and eval ID, no scene discovery."""
from pathlib import Path as P
import uuid,subprocess as sp,sys,os,argparse,time,json,fcntl
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import launch,read,save,W,R,sign,sha,stop,log,now
from resources import Guard,admit
p=argparse.ArgumentParser()
p.add_argument('work',type=P);p.add_argument('run')
p.add_argument('--name',required=True);p.add_argument('--manifest',required=True,type=P)
p.add_argument('--allowed',nargs='+')
p.add_argument("--resume",action="store_true")
a=p.parse_args();os.nice(10)
assert P.cwd()==W==a.work and R==a.run and a.name.replace('_','').isalnum()
assert read('runtime/state.json')['signature']==sign()
assert a.manifest==W/'scenes/training_bimanual/manifest.json' and a.name=='bimanual'
while not a.manifest.with_suffix('.sha256').exists():time.sleep(8)
assert W in a.manifest.resolve().parents and sha(a.manifest)==a.manifest.with_suffix('.sha256').read_text().split()[0]
assert read(a.manifest)['run_id']==R and read(a.manifest)['split']=='training'
lock=open('runtime/branch.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
name='replay_'+a.name
ready=W/'runtime'/(name+'.'+uuid.uuid4().hex[:12]+'.ready.json');eid=R+'_'+name
root=W/'records'/eid
assert not ready.exists() and a.resume==root.exists()
assert len(read(a.manifest)['rows'])==4 and not ({r['key'] for r in read(a.manifest)['rows']}&{r['key'] for r in read('scenes/training/manifest.json')['rows']})
sp.run([sys.executable,'src/warm_replay.py','check','--work',str(W),'--run-id',R,'--manifest',str(a.manifest)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
while not (W/'router/fixed/done.json').is_file():time.sleep(10)
fixed=W/'router/Fixed42.pt';assert read(fixed.with_suffix('.json'))['run_id']==R and sha(fixed)==read(fixed.with_suffix('.json'))['sha256']
assert read('router/fixed/done.json')['signature']==read(fixed.with_suffix('.json'))['signature']
envs,services=admit(name,1,1,a.allowed)
args=['--work',W,'--run-id',R,'--ready',ready]
signature=sign()
for f in [a.manifest,fixed,W/"src/warm_replay.py",W/"src/warm_logging.py",W/"plans/additional_training.json",W/'src/replay.py',P(__file__),W/'src/router.py']:signature[str(f)]=sha(f)
save(ready.with_suffix('.launch.json'),dict(run_id=R,eval_id=eid,signature=signature,start=now(),envs=envs,services=services))
with Guard(name,envs+services):
 server=launch('src/replay.py',['serve',*args,'--fixed',fixed],name+'_serve','serve',services[0]);child=None
 try:
  deadline=time.monotonic()+440
  while not ready.exists():
   assert server.poll() is None and time.monotonic()<deadline
   time.sleep(2)
  child=launch('src/warm_logging.py',['run',*args,'--manifest',a.manifest,'--eval-id',eid,'--fork-plan',1]+(['--resume'] if a.resume else []),name+'_run','run',envs[0])
  while child.poll() is None:
   assert server.poll() is None
   time.sleep(4)
  assert child.returncode==0
  report=read(root/'summary.json');assert report['run_id']==R and report['eval_id']==eid and report['manifest_sha256']==sha(a.manifest)
  print('REPLAY',now(),json.dumps(report,ensure_ascii=False),flush=True)
 finally:
  if child is not None:stop(child)
  stop(server)
