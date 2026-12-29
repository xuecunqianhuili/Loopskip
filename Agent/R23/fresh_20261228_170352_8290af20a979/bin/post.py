"""Explicit continuation after Fixed42. No implicit input selection or formal evaluation."""
import os,sys,time,fcntl,argparse,subprocess as sp,shlex,json
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import launch,read,save,W,R,sign,sha,stop,now,log
from resources import admit,Guard
def pinned(files):
 return {**sign(),**{str(f):sha(f) for f in files}}
def run_trainer(stage,gpu,extra):
 cmd=[stage,'--work',W,'--run-id',R,'--manifest',W/'raw/expanded.jsonl',*extra]
 p=launch('src/router_train.py',cmd,'router_'+stage,'train',gpu)
 try:
  if p.wait():raise RuntimeError('Training worker exited: '+stage)
 finally:stop(p)
def run_deploy(label,envs,replicas,resume):
 cmd=[sys.executable,'-u','bin/deploy.py',str(W),R,label,'--shards',str(envs),'--replicas',str(replicas)]
 if (W/'runtime'/(label+'_launch.json')).exists():
  assert resume
  cmd+=['--resume']
 print('LAUNCH',now(),shlex.join(cmd),flush=True);sp.run(cmd,check=True)
 assert read('checks/'+label+'.json')['run_id']==R
def interventions(ids):
 assert ids and len(ids)==len(set(ids))
 evidence=[];lines=[];parents=set()
 for eid in ids:
  assert eid.startswith(R+'_replay_') and eid.replace('_','').isalnum()
  root=W/'records'/eid
  r=read(root/'summary.json');evidence.append(root/'summary.json')
  assert r['run_id']==R and r['eval_id']==eid and not r.get('error')
  assert r['manifest_sha256']==sha(r['manifest']) and r['seal']['fixed_sha256']==sha('router/Fixed42.pt')
  if r['exact'] is False:
   assert r['labels']==0 and r['first_mismatch']
  elif r['exact'] is True:
   f=root/'labels.jsonl';assert sha(f)==r['labels_sha256']
   seq=f.read_text().splitlines();assert len(seq)==r['independent_parents']==r['labels']
   for l in seq:
    item=json.loads(l)
    assert item['run_id']==R and item['replay_verified'] and item['parent_id'] not in parents
    parents.add(item['parent_id'])
   lines+=seq;evidence.append(f)
  else:raise ValueError('Inadequate replay evidence')
 if lines:
  f=W/'router/branches.jsonl';body='\n'.join(lines)+'\n'
  if f.is_file():assert f.read_text()==body
  else:
   t=f.with_suffix('.tmp');t.write_text(body);t.replace(f)
  return evidence+[f],['--branches',f]
 return evidence,[]
def main(a):
 assert a.work==W==P.cwd() and a.rid==R and sign()==read('runtime/state.json')['signature']
 assert a.shards>=a.replicas>0
 mutex=open('runtime/post.lock','w');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
 spec=W/'runtime'/('post_'+a.phase+'.json')
 files=[W/x for x in ('src/router_train.py','src/router.py','src/router_fit.py','src/router_labels.py','src/router_check.py','raw/expanded.jsonl',
          'src/cohort.py','src/confirmed.py','bin/deploy.py','bin/group.py','bin/post.py','router/Fixed42.pt','router/Fixed42.json',
          'router/fixed/done.json','router/control/budget_labels/done.json','scenes/calibration/manifest.json')]
 if a.phase=='prepare':
  e,extra=interventions(a.replay);files+=e
 else:
  assert not a.replay
  final=read('runtime/final_seal.json');assert final['run_id']==R
  for x,h in final['files'].items():assert sha(x)==h,x
  files.extend([W/'runtime/final_seal.json',W/'scenes/dev/manifest.json'])
 obj=dict(run_id=R,stage=a.phase,shards=a.shards,replicas=a.replicas,ids=a.replay,hashes=pinned(files))
 if a.resume:assert read(spec)==obj
 else:assert not spec.exists();save(spec,obj)
 if a.phase=='dev':
  for k in ('Fixed42','Adaptive'):run_deploy('dev_'+k,a.shards,a.replicas,a.resume)
 else:
  done=read('router/control/budget_labels/done.json')
  assert done['run_id']==R and done['phase']=='budget_labels' and done['windows']==4837 and done['trajectories']==500
  run_trainer('adaptive','cpu',extra)
  check=launch('src/router_check.py',['--work',W,'--run-id',R,'--kind','Adaptive','--manifest',W/'raw/expanded.jsonl'],'check_Adaptive','audit','cpu')
  assert check.wait()==0
  run_deploy('cal_Adaptive',a.shards,a.replicas,a.resume)
  first=P(read('checks/clean_pair.json')['native']['result']['record_dir'])/'plans/0000'
  cal=W/'calibration.jsonl'
  assert read('checks/cal_Adaptive.json')['index_sha256']==sha(cal)
  args=['--calibration',cal,'--plan-dir',first]
  env,svc=admit('verify_frozen',0,1)
  with Guard('verify_frozen',svc):
   for mode in ('freeze','verify'):run_trainer(mode,svc[0],args)
  os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(W/'checks'))
  from paired import frozen
  verified,_=frozen(W/'router/frozen/verified.json')
  files.extend(W/'router/frozen'/k for k in ['stage.json','frozen.json','verified.json','Fixed42.pt','Fixed42.json','Adaptive.pt','Adaptive.json'])
  files.extend(W/n for n in ['router/Adaptive.pt','router/Adaptive.json','router/adaptive/done.json','router/fixed/stats.pt','src/scenes.py',
                             'checks/cal_Adaptive.json','runtime/cal_Adaptive/complete.json','calibration.jsonl','plans/scenes_eval.json'])
  seal=dict(run_id=R,signature=verified['signature'],files=pinned(files))
  dest=W/'runtime/final_seal.json'
  if dest.exists():assert a.resume and read(dest)==seal
  else:save(dest,seal)
 print('POST COMPLETE',a.phase,now(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('work',type=P);p.add_argument('rid')
 p.add_argument('phase',choices=['prepare','dev'])
 p.add_argument('--shards',type=int,required=True);p.add_argument('--replicas',type=int,required=True)
 p.add_argument('--replay',nargs='+')
 p.add_argument('--resume',action='store_true')
 main(p.parse_args())
