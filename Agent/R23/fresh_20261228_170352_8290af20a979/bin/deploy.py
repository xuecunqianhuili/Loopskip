"""Validate full terminal records and produce a calibration request index."""
from pathlib import Path as P
import sys,os,argparse,time,json,fcntl,sqlite3,collections
sys.path.insert(0,str(P(__file__).resolve().parent))
from group import read,save,W,R,sign,sha,now,group
from resources import Guard,admit
def validate(output,manifest,label,policy):
 ev=R+'_'+label;cal=label=='cal_Adaptive'
 assert output['manifest_sha256']==sha(manifest) and output['run_id']==R and output['eval_id']==ev
 rows=read(manifest)['rows'];results=output['results'];assert len(rows)==len(results)
 root=W/'records'/ev;db=root/f'recording-{ev}.sqlite'
 conn=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
 try:
  terms=dict(conn.execute("select eid,status from episode_results where status in ('success','fail')"))
  errors=conn.execute("select count(*) from episode_results where status='error'").fetchone()[0]
  assert len(terms)==len(results)==conn.execute('select count(*) from work_queue where done=1').fetchone()[0]
 finally:conn.close()
 diffs=[];plans=[];queued=0.;predict=0.;stats=[]
 for row,z in zip(rows,results):
  assert z['run_id']==R and z['policy']==policy and ev==z['eval_id'] and all(row[k]==z[k] for k in ('task','setting','seed','instruction','key','step_limit'))
  assert terms.pop(z['eid'])==('success' if z['success'] else 'fail')
  assert z==read(root/'episodes'/z['eid']/'result.json')
  assert z['plans']>0 and z['plans']==(z['steps']+23)//24 and (z['success'] or z['step_limit']==z['steps'])
  if z['initial']!=row['initial']:diffs.append(dict(key=z['key'],reference=row['initial'],actual=z['initial']))
  for i,l in enumerate(open(z['plans_file'])):
   x=json.loads(l);queued+=x['queue_ms'];predict+=x['predict_ms']
   assert all(x[k]==z[k] for k in ('key','eid','policy','run_id','eval_id','shard_id')) and x['batch']==1
   assert x['plan_idx']==i and x['step_before']==24*i
   d=P(x['plan_dir']);assert d==P(z['record_dir'])/'plans'/f'{i:04}'
   if cal:
    meta=read(d/'policy.json');dec=meta['decision'];assert dec['force_budget'] is None and dec['budget']==meta['calls'] in (39,42,45)
    assert meta['run_id']==R
    stats.append(meta['calls'])
   plans.append(dict(run_id=R,split='cal' if cal else label,plan_dir=str(d),key=x['key'],eid=x['eid'],step=x['step_before'],policy_sha=sha(d/'policy.json')))
  assert i+1==z['plans']
 requests=len(plans);assert not terms and requests==sum(z['plans'] for z in results)==len(set(l['plan_dir'] for l in plans))
 wall=(max(r['end_ns'] for r in results)-min(r['start_ns'] for r in results))*1e-9
 rpt=dict(run_id=R,eval_id=ev,manifest=sha(manifest),complete=sha('runtime/'+label+'/complete.json'),n=len(rows),start_to_end_s=wall,
          ep_per_hour=len(rows)*3600/wall,errors=errors,initial_differences=diffs,requests=requests,queue_ms=queued/requests,
          service_ms=predict/requests,build_s=sum(z['build_s'] for z in results)/len(rows))
 if cal:
  body=''.join(json.dumps(l,ensure_ascii=False)+'\n' for l in plans)
  out=W/'calibration.jsonl'
  if out.exists():assert out.read_text()==body
  else:
   temp=out.with_suffix('.tmp');temp.write_text(body);temp.replace(out)
  rpt.update(index_sha256=sha(out),budget_histogram=dict(collections.Counter(stats)),mean_calls=sum(stats)/len(stats))
 save('checks/'+label+'.json',rpt)
 print('VALIDATED',label,now(),{k:v for k,v in rpt.items() if k!='initial_differences'},'initial_differences',len(diffs),flush=True)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('work',type=P);p.add_argument('run')
 p.add_argument('label',choices=['cal_Adaptive','dev_Fixed42','dev_Adaptive'])
 p.add_argument('--shards',type=int,required=True);p.add_argument('--replicas',type=int,required=True)
 p.add_argument('--allowed',nargs='+');p.add_argument('--resume',action='store_true')
 a=p.parse_args();os.nice(9)
 assert W==a.work==P.cwd() and R==a.run and a.shards>=a.replicas>0 and a.shards+a.replicas<=8
 assert read('runtime/state.json')['signature']==sign()
 guard=open('runtime/deploy.lock','w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 label=a.label;policy=label.split('_',1)[1];dev=label.startswith('dev_')
 split='dev' if dev else 'calibration'
 m=W/'scenes'/split/'manifest.json'
 assert sha(m)==m.with_suffix('.sha256').read_text().split()[0]
 data=read(m);rows=data['rows']
 assert data['run_id']==R and data['split']==split and data['work']==str(W)
 assert len(rows)==len({r['key'] for r in rows})==(200 if dev else 20)
 assert all(r['run_id']==R and r['split']==split and r['instruction_type']=='unseen' for r in rows)
 assert sha(data['attempts'])==data['attempts_sha256']
 model=(W/'router/frozen' if dev else W/'router')/(policy+'.pt')
 seal=read(model.with_suffix('.json'))
 assert seal['run_id']==R and seal['kind']==policy and seal['sha256']==sha(model)
 manifest_sources=[m,model,model.with_suffix('.json'),P(__file__),W/'bin/group.py',W/'src/router.py',W/'src/cohort.py',W/'src/confirmed.py',W/'bin/submit.py']
 if dev:
  v=W/'router/frozen/verified.json';manifest_sources.append(v)
  verified=read(v)
  assert verified['run_id']==R and verified['signature']==seal['signature'] and verified['probes'][policy]['weights']==sha(model)
  assert read('runtime/final_seal.json')['run_id']==R
  for path,digest in read('runtime/final_seal.json')['files'].items():assert sha(path)==digest,path
  cal=read(W/'scenes/calibration/manifest.json')['rows']
  assert not ({r['seed'] for r in rows}&{r['seed'] for r in cal})
 else:
  assert read('router/adaptive/done.json')['signature']==seal['signature']
  if not a.resume:assert not (W/'router/frozen/verified.json').exists()
 record=dict(run_id=R,label=label,shards=a.shards,replicas=a.replicas,signature={**sign(),**{str(f):sha(f) for f in manifest_sources}})
 spec=P('runtime',label+'_launch.json')
 if a.resume:assert record==read(spec)
 else:assert not spec.exists();save(spec,record)
 active=P('runtime')/label/'spec.json'
 assert not active.exists() or a.resume
 if (active.parent/'complete.json').exists():
  assert a.resume and active.exists()
  return validate(read(active.parent/'complete.json'),m,label,policy)
 env,servers=admit(label,a.shards,a.replicas,a.allowed)
 with Guard(label,env+servers):
  result=group(label,policy,m,env,servers,model,resume=active.exists())
 validate(result,m,label,policy)
if __name__=='__main__':main()

