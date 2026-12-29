"""Manual-only configuration for a separate, subsequent official test."""
from pathlib import Path as P
import sys, argparse, json,os,hashlib
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import W,R,sha,group,read
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--work',type=P,required=True)
 p.add_argument('--run-id',required=True)
 p.add_argument('--mode',required=True,choices=['prepare','merge','run'])
 p.add_argument('--policy',choices=['Adaptive','Fixed42'])
 p.add_argument('--num-shards',type=int,required=True)
 p.add_argument('--shard-id',type=int)
 p.add_argument('--resume',action='store_true')
 p.add_argument('--env-uuids',nargs='+')
 p.add_argument('--server-uuids',nargs='+')
 p.add_argument('--authorize-official',action='store_true')
 a=p.parse_args()
 if not a.authorize_official:p.error('Manual formal evaluation only')
 assert W==a.work.resolve()==P.cwd() and R==a.run_id
 cfg=read('plans/formal.json');assert cfg['run_id']==R and sha('plans/protocol.json')==cfg['protocol_sha256']
 assert all(read(path)['run_id']==R for path in cfg['requires'])
 root=W/'scenes/formal'
 if a.mode=='run':
  assert a.policy and len(a.env_uuids)==a.num_shards and a.server_uuids
  m=root/'manifest.json'
  assert sha(m)==(root/'manifest.sha256').read_text().split()[0] and len(read(m)['rows'])==10000
  group('formal_'+a.policy,a.policy,m,a.env_uuids,a.server_uuids,W/'router/frozen'/(a.policy+'.pt'),resume=a.resume)
  return
 import scenes
 a.tasks=['all'];a.settings=['all'];a.split='formal_do_not_dispatch';a.per_cell=cfg['per_cell'];a.name='formal';a.merge=a.mode=='merge'
 folder,spec,noise=scenes.plan_from_args(a)
 # Author starts each task and setting independently at 100000*(1+seed).
 for c in spec['cells']:c['first']=cfg['candidate_start_per_cell']
 spec['sources'][str(P(__file__).resolve())]=sha(__file__)
 spec['sources'][str(W/'plans/formal.json')]=sha('plans/formal.json')
 assert folder==root and len(spec['cells'])==100
 scenes.register(a,root,spec,noise)
 if a.merge:
  # Formal seeds recur in different tasks. Enforce the task/setting/seed triple as identity.
  import fcntl
  with (root/'merge.lock').open('a') as guard:
   fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
   rows=[];events=[];checkpoints={}
   for i in range(a.num_shards):
    d=root/f'shard_{i:04d}'
    with scenes.locked(d/'shard.lock'):
     complete=scenes.unseal(d/'complete.json')
     state=scenes.unseal(d/'state.json')
     pending,part=scenes.replay_state(root,spec,i,state,verify=True)
     assert pending is None and complete['state_sha256']==sha(d/'state.json')
     rows+=part;events+=state['events'];checkpoints[str(i)]=complete['state_sha256']
   assert len(rows)==len({r['key'] for r in rows})==10000
   rows.sort(key=lambda r:(r['cell_index'],r['candidate_offset']))
   out=root/'manifest.json'
   scenes.write(root/'attempts.jsonl',b''.join(scenes.raw(v) for v in events))
   scenes.write(out,scenes.raw(dict(run_id=R,split='formal',rows=rows,shard_checkpoints=checkpoints,plan=spec)))
   scenes.write(root/'manifest.sha256',f'{sha(out)}  {out}\n'.encode())
 else:scenes.run_shard(a,root,spec)
if __name__=='__main__':main()
