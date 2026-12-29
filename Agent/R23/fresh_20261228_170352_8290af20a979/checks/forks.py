"""R23 training-only independent checks for actual route slots, feedback, branch conditions and terminals."""
import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import expected_slots,PHYSICAL
from recheck import W,RID,local,read,rows,sha,same,verify_episode
from router import load_router
class ForkRoute:
 kind='TrainingFork'
 def __init__(self,b,i):
  self.controller=load_router(W/'router/Fixed42.pt')
  self.b=b;self.i=i;self.actions=[]
 def __call__(self,meta,tensors,j):
  force=self.b if j==self.i else None
  self.controller.force_budget=force
  name,d=self.controller(tensors['feature'])
  assert d==meta['decision'] and meta['route']==name and d['force_budget']==force
  slots=expected_slots(name);assert meta['slots']==slots
  assert meta['physical']==[[PHYSICAL[s] for s in step] for step in slots]
  assert meta['calls']==sum(map(len,slots))==(force or 42) and j==len(self.actions)
  self.actions.append((name,meta['calls'],meta['sha256']['actions']))
def check(l):
 obs=[];cases=[]
 for b in (None,42,39,45):
  f=local(l['branches'][str(b)]['result_path']) if b else local(l['reference'])/'result.json'
  controller=ForkRoute(b,l['plan_idx'])
  q,sim,scene=verify_episode(f,True,route_checker=controller)
  r=q['result'];d=f.parent;i=l['plan_idx']
  assert r['key']==l['key']==l['parent_id'] and r['seed']==l['seed'] and r['task']==l['task']
  before=rows(d/'sim_obs.jsonl')[i]
  current=read(d/'plans'/f'{i:04d}'/'policy.json')
  assert current['decision']['U']==l['U']
  obs.append((r['initial'],r['instruction'],[s['qpos'] for s in sim[:24*i]],before['hashes'],
              {k:v for k,v in current['sha256'].items() if k not in ['actions','normalized_actions']}))
  if b:
   m=l['branches'][str(b)]
   assert r['success']==m['success'] and r['steps']==m['steps'] and r['termination']==m['termination']
   assert q['calls']==m['cumulative_calls'] and m['routes']==[a[0] for a in controller.actions]
   assert m['intervention_controls']==min(24,r['steps']-24*i)
  cases.append(dict(budget=b,steps=r['steps'],plans=r['plans'],success=int(r['success']),calls=q['calls'],
                    termination=r['termination'],source=str(f),actual=controller.actions))
 assert all(c==obs[0] for c in obs[1:])
 assert all(cases[0][k]==cases[1][k] for k in ('steps','plans','success','termination','actual'))
 return dict(key=l['key'],prefix_sha256=l['prefix_sha256'],U=l['U'],cases=cases,
             discordant=len({c['success'] for c in cases})>1,common_conditions=sha(obs[0]))
if __name__=='__main__':
 assert len(sys.argv)==5 and Path(sys.argv[1])==W and sys.argv[2]==RID
 source=local(sys.argv[3]);out=local(sys.argv[4])
 labels=rows(source);assert len({l['parent_id'] for l in labels})==len(labels)>0
 assert all(l['run_id']==RID and l['split']=='train' and l['replay_verified'] for l in labels)
 results=[check(l) for l in labels]
 report=dict(run_id=RID,script_sha256=sha(Path(__file__).read_bytes()),source=str(source),sha256=sha(source.read_bytes()),
  parents=len(results),effective=sum(o['discordant'] for o in results),verified_terminals=4*len(results),results=results)
 out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print('VERIFIED_FORKS',len(results),report['effective'],report['verified_terminals'])
