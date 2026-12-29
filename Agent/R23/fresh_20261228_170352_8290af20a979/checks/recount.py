"""Independent R23 tally from the native events and physical call logs, after paired audit."""
import csv, hashlib, json, math, os, sqlite3, sys, statistics as st
from collections import Counter
from pathlib import Path as P
from contextlib import closing
W=P(os.environ["WORK"])
R=os.environ["RUN_ID"]
assert __debug__ and W==P.cwd() and R=="R23_"+W.name.removeprefix("fresh_")
assert len(sys.argv)==5 and sys.argv[1:3]==[str(W),R]
source,out=map(lambda v:P(v).resolve(),sys.argv[3:5])
assert source.parent==out.parent==W/"checks" and out.suffix==".json" and not out.exists() and not out.with_suffix(".csv").exists()
def read(p):return json.loads(P(p).read_text())
def sha(p):return hashlib.file_digest(open(p,"rb"),"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(P(p).read_bytes()).hexdigest()
def lines(p):return list(map(json.loads,open(p))) if P(p).exists() else []
a=read(source)
assert a['run_id']==R and a['status']=='audited' and a['dev_pairs']==200 and not a['partial']
m=W/'scenes/dev/manifest.json'
assert sha(m)==a['manifest_sha256']==read('runtime/dev_admission.json')['input']
rows=read(m)['rows']
manifest={row['key']:row for row in rows}
assert len(manifest)==len(rows)==200
kinds=['Fixed42','Adaptive']
jobs={}
for j in lines('logs/stages.jsonl'):
 assert j['run_id']==R
 if j['tag'].startswith('dev_'):jobs[j['id']]=j
output=dict(run_id=R,paired_sha256=sha(source),script_sha256=sha(__file__),manifest_sha256=sha(m),runs={},groups={})
entries={}
for kind in kinds:
 tag='dev_'+kind
 ev=R+'_'+tag
 d=W/'records'/ev
 db=d/('recording-'+ev+'.sqlite')
 assert sha(db)==a['recordings'][kind]['database_sha256']
 with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as c:
  assert c.execute('pragma quick_check').fetchone()[0]=='ok'
  errors={eid:dict(key=key,sid=sid,reason=reason,detail=msg.strip().splitlines()[-1],plans=n) for key,sid,eid,reason,msg,n in c.execute("SELECT task_name,sid,eid,failure_reason,failure_detail,steps FROM episode_results WHERE status='error'")}
  terms={eid:(key,sid) for eid,key,sid in c.execute("SELECT eid,task_name,sid FROM episode_results WHERE status in ('success','fail')")}
  owners=dict(c.execute("SELECT task_idx,shard_id FROM work_queue WHERE done=1"))
  assert set(owners)==set(range(200))
  assert set(c.execute("SELECT shard_id,num_shards,complete FROM eval_shards"))=={(i,5,1) for i in range(5)}
  for eid,r in errors.items():
   r['db_controls']=c.execute('SELECT count(*) FROM step_rows WHERE eid=?',(eid,)).fetchone()[0]
 assert len(terms)==200
 seen=set()
 incomplete=[]
 ledger=[]
 for folder in sorted((d/'episodes').iterdir()):
  if not folder.is_dir():continue
  events=lines(folder/'sim_events.jsonl')
  terminal=[x for x in events if x['event']=='native_terminal']
  eid=folder.name
  done=(folder/'result.json').exists()
  assert done==(eid in terms) and len(terminal)==int(done)
  if not (folder/'episode.json').exists():
   assert not done and not events and not (folder/'controls.jsonl').exists()
   continue
  e=read(folder/'episode.json')
  key=e['key']
  assert key in manifest and e['run_id']==R and e['eid']==eid and e['eval_id']==ev
  assert all(x['key']==key and x['run_id']==R for x in events)
  controls=lines(folder/'controls.jsonl')
  assert not any(x['done'] for x in (controls[:-1] if done else controls))
  seen.add(eid)
  if not done:
   record=dict(key=key,eid=eid,sid=e['sid'],folder=str(folder),shard=e['shard_id'],pid=e['env_pid'],controls=len(controls),
       requests=len(lines(folder/'requests.jsonl')),model_queries=len(lines(folder/'service_requests.jsonl')),
       last=events[-1]['event'] if events else None,registered=errors.get(eid),events=[x['event'] for x in events])
   if eid in errors:assert errors[eid]['key']==key and errors[eid]['sid']==e['sid']
   incomplete.append(record)
   continue
  assert terms[eid]==(key,e['sid']) and (key,kind) not in entries
  r=read(folder/'result.json')
  obs=read(folder/'initial_verified.json')
  assert obs['run_id']==R and obs['key']==key and obs['initial']==manifest[key]['initial']==r['initial']
  assert r['key']==key and r['eid']==eid and r['shard_id']==owners[rows.index(manifest[key])]
  assert r['steps']==len(controls) and controls[-1]['done']
  result=terminal[0]
  assert result['success']==r['success']==(result['termination']=='eval_success')
  assert result['success'] or result['steps']==manifest[key]['step_limit']
  budgets=[];routes=[];gates=[]
  for i in range((len(controls)+23)//24):
   p=read(folder/'plans'/f'{i:04d}'/'policy.json')
   assert p['run_id']==R and p['seed']==42 and p['prefills']==1 and p['steps']==2 and p['d']==[0.5,0.5] and p['action_loops']==4
   assert p['decision']['kind']==kind and p['decision']['force_budget'] is None
   actual=sum(len(s) for s in p['physical'])
   assert actual==p['calls']==p['decision']['budget'] and actual in (39,42,45)
   assert p['physical']==[[i if i<3 else (i-3)%6+3 if i<27 else i-18 for i in slots] for slots in p['slots']]
   budgets.append(actual);routes.append(p['route']);gates.append(int(p['decision']['gate']))
  assert kind!='Fixed42' or set(budgets)=={42}
  assert len(budgets)==result['plans']
  x=dict(key=key,policy=kind,eid=eid,sid=e['sid'],shard=r['shard_id'],termination=result['termination'],success=int(result['success']),steps=len(controls),
      plans=len(budgets),calls=sum(budgets),changes=sum(x!=y for x,y in zip(budgets,budgets[1:])),split_gate=sum(gates),route_changes=sum(x!=y for x,y in zip(routes,routes[1:])),
      B39=budgets.count(39),B42=budgets.count(42),B45=budgets.count(45),budgets=' '.join(map(str,budgets)),routes=' '.join(routes),directory=str(folder))
  entries[key,kind]=x
  ledger.append(r)
 assert set(errors)|set(terms)<=seen
 assert len(ledger)==200
 intervals=sorted([(x['start_ns'],1) for x in ledger]+[(x['end_ns'],-1) for x in ledger])
 import itertools
 peak=max(itertools.accumulate(inc for _,inc in intervals))
 assert peak<=5
 wall=(intervals[-1][0]-intervals[0][0])/1e9
 service_pids={x['service_pid'] for x in ledger}
 render_pids={x['env_pid'] for x in ledger}
 peaks=Counter()
 for j in lines('logs/telemetry.jsonl'):
  if not intervals[0][0]<=j['ts_ns']<=intervals[-1][0]:continue
  vals={p['pid']:p['used_mib'] for p in j['procs'] if p['pid'] in render_pids|service_pids}
  for k,v in [('env',render_pids),('service',service_pids)]:
   peaks[k]=max(peaks[k],max((m for p,m in vals.items() if p in v),default=0))
  peaks['combined']=max(peaks['combined'],sum(vals.values()))
 output['runs'][kind]=dict(database=sha(db),concurrent_active_episodes=peak,peak_sample_mib=dict(peaks),shards=dict(Counter(v['shard_id'] for v in ledger)),wall_s=wall,ep_per_hour=720000/wall,
    native_steps=sum(v['steps'] for v in ledger),registered_errors=len(errors),error_keys=len({e['key'] for e in errors.values()}),uncommitted=len(incomplete)-len(errors),
    missing_native_terminals=0,incidents=incomplete,pre_model_errors=sum(bool(x['registered']) and not (x['controls'] or x['requests'] or x['model_queries']) for x in incomplete))
for setting in ('clean','randomized','overall'):
 keys=[x['key'] for x in rows if setting=='overall' or x['setting']==setting]
 g=a['groups'][setting]
 scores=Counter(tuple(entries[key,kind]['success'] for kind in kinds) for key in keys)
 w=scores[0,1];l=scores[1,0];n=w+l
 from scipy.stats import binomtest
 p=binomtest(w,n,p=.5,alternative='two-sided').pvalue if n else 1.
 assert (w,l,w-l,scores[1,1],scores[0,0])==tuple(g[f] for f in ('W','L','net_wins','paired_wins_11','paired_losses_00'))
 assert abs(g['mcnemar_exact_two_sided']-p)<1e-12 and g['initial_exact']==len(keys)
 summary=dict(W=w,L=l,McNemar=p,paired_wins=scores[1,1],paired_losses=scores[0,0])
 for kind in kinds:
  z=[entries[k,kind] for k in keys]
  h=g[kind];assert h['exact_manifest_inputs']==h['n']==len(z)
  sums={f:sum(x[f] for x in z) for f in ['success','plans','steps','calls','changes','route_changes','split_gate','B39','B42','B45']}
  assert all(sums[f]==h[v] for f,v in [('success','successes'),('plans','requests'),('steps','control_steps'),('calls','calls_total'),('changes','budget_switches'),('route_changes','route_switches')])
  assert all(sums['B'+str(i)]==h['budget_counts'][str(i)] for i in [39,42,45])
  summary[kind]=sums
 output['groups'][setting]=summary
with out.with_suffix('.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(next(iter(entries.values()))));w.writeheader()
 for key in manifest:
  for kind in kinds:w.writerow(entries[key,kind])
output['episodes_csv_sha256']=sha(out.with_suffix('.csv'))
with out.open('x') as f:json.dump(output,f,ensure_ascii=False,indent=2)
print('Independent physical calls, exact inputs, native outcomes, McNemar, incident census checked for',len(entries),'episodes')
