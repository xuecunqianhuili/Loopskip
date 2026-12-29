from pathlib import Path as P
import os,json,sys
W=P(os.environ["WORK"]); R=os.environ["RUN_ID"]
s=json.load(open(W/'STATUS.json'));assert R==s['run_id']
def read(p):return json.loads(P(p).read_text())
def lines(p):return [json.loads(l) for l in open(p)]
def terminal(folder):
 d=P(folder);r=read(d/'result.json')
 assert r['run_id']==R and r['steps'] and (r['success'] or r['steps']==r['step_limit'])
 q=lines(r['plans_file']);a=lines(r['steps_file']);sim=lines(d/'sim_steps.jsonl')
 assert len(a)==len(sim)==r['steps'] and len(q)==r['plans'] and sim[-1]['done']
 res={k:r[k] for k in ['run_id','task','setting','seed','instruction','eval_id','shard_id','num_shards','service_pid','gpu','env_pid','plans','steps','step_limit','success','termination','wall_s','build_s','steps_file','record_dir']}
 res['render']=r['render']['uuid']
 print(json.dumps(res,ensure_ascii=False))
 for item in q[:3]:
  m=read(P(item['plan_dir'])/'policy.json')
  print('PLAN',item['step_before'],m['calls'],m['d'],m['sha256']['head'][:16],m['sha256']['state'][:16],item['packet_sha256'][:16],m['sha256']['noise'][:16])
 print('QPOS',a[0]['qpos'])
if __name__=='__main__':
 for k in sys.argv[1:]:terminal(s['results'][k][0] if k in s['results'] else k)
