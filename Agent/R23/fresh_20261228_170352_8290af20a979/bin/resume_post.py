"""Resume only the requested post-training stage using its signed immutable configuration."""
from pathlib import Path as P
import os,sys,hashlib,shlex,subprocess as sp
sys.path.insert(0,str(P(__file__).resolve().parent))
from master import W,R,read,sha,sign,log,now
assert len(sys.argv)==4 and sys.argv[1:3]==[str(W),R] and W==P.cwd() and sys.argv[3] in ('prepare','dev')
name=sys.argv[3]
spec=read(W/'runtime'/('post_'+name+'.json'))
assert spec['run_id']==R and spec['stage']==name and sign()==read('runtime/state.json')['signature']
for k,h in spec['hashes'].items():assert sha(k)==h,k
args=[sys.executable,'-u','bin/post.py',str(W),R,name,'--shards',str(spec['shards']),'--replicas',str(spec['replicas']),'--resume']
if spec['ids']:
 assert name=='prepare'
 args+=['--replay',*spec['ids']]
log('logs/post_resumes.jsonl',dict(name=name,arguments=args,signature=sha(W/'runtime'/('post_'+name+'.json'))))
print('RECOVERY',now(),shlex.join(args),flush=True)
os.execv(args[0],args)
