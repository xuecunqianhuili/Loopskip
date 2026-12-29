"""Continue the two explicit replay sets through Adaptive fit, calibration and freeze."""
import sys,os,subprocess as sp,fcntl,shlex,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import W,R,sign,read,sha,log,save,now
assert sys.argv[1:]==[str(W),R] and W==P.cwd() and read('runtime/state.json')['signature']==sign()
lock=open('runtime/after_forks.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
root=W/'records'/(R+'_replay_bimanual')
path=root/'summary.json'
while not path.exists():time.sleep(12)
r=read(path)
assert r['run_id']==R and r['eval_id']==root.name and r['manifest_sha256']==sha('scenes/training_bimanual/manifest.json')
assert len(r['parents'])==4 and r['parent_indices']==list(range(4))
for i,v in enumerate(r['parents']):
 assert v['eval_id']==root.name+f'_p{i:04d}'
 assert v['summary_sha256']==sha(W/'records'/v['eval_id']/'summary.json')
assert r['post_eval_ids']==[p['eval_id'] for p in r['parents'] if p['exact'] is not None]
assert read('checks/policy_budget_labels_recomputed.json')['run_id']==R
args=[sys.executable,'-u','bin/post.py',str(W),R,'prepare','--shards','3','--replicas','1','--replay',R+'_replay_pilot01',*r['post_eval_ids']]
cfg=dict(run_id=R,cmd=shlex.join(args),extra_sha256=sha(path),script=sha('bin/post.py'),start=now())
assert not P('runtime/prepare_launch.json').exists()
save('runtime/prepare_launch.json',cfg)
print(cfg,flush=True)
sp.run(args,check=True)
