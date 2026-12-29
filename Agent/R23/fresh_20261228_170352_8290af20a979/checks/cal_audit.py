"""Read-only cross-check of pre-freeze calibration traces and price-only projection."""
from pathlib import Path as P
import sys,collections,json,torch
sys.path.insert(0,str(P(__file__).resolve().parent))
from paired import AuditRoutes,database,frozen
from recheck import W,RID,read,rows,verify_episode,local,sha
from router import load_router,digest
if __name__=='__main__':
 assert sys.argv[1:3]==[str(W),RID] and P.cwd()==W and len(sys.argv)==4
 verified,models=frozen(W/'router/frozen/verified.json')
 cal=W/'scenes/calibration/manifest.json'
 assert digest(cal)==cal.with_suffix('.sha256').read_text().split()[0]
 m=read(cal);proof=read(W/'checks/cal_Adaptive.json')
 assert m['split']=='calibration' and m['run_id']==RID and proof['manifest']==digest(cal)
 old=load_router(W/'router/Adaptive.pt')
 res=read(W/'runtime/cal_Adaptive/complete.json')
 early=collections.Counter();late=collections.Counter();done=[]
 for row,r in zip(m['rows'],res['results'],strict=True):
  assert row['key']==r['key'] and row['initial']==r['initial']
  audit=AuditRoutes('Adaptive',old)
  d=local(r['record_dir'])
  report,_,_=verify_episode(d/'result.json',True,route_checker=audit)
  assert read(d/'initial_verified.json')['initial']==r['initial'] and r==report['result']
  frames=[]
  for req in audit.requests:
   b=req['budget'];early[b]+=1
   data=torch.load(local(req['metadata']).parent/'policy.pt',map_location='cpu',weights_only=True)
   new,dec=models['Adaptive'](data['feature'])
   assert dec['U']==req['U'] and dec['gate']==req['gate']
   late[dec['budget']]+=1
   frames.append(dict(actual=b,projected=dec['budget'],actual_route=req['route'],projected_route=new,path=req['metadata']))
  done.append(dict(key=row['key'],episode=r['eid'],steps=r['steps'],plans=r['plans'],total=report['calls'],requests=frames))
 assert len(done)==20 and sum(early.values())==sum(late.values())==verified['n']
 def avg(d):return sum(k*v for k,v in d.items())/sum(d.values())
 assert avg(early)==verified['initial_projected_mean']==proof['mean_calls'] and avg(late)==verified['final_projected_mean']
 out=dict(run_id=RID,source_sha256=digest(P(__file__).resolve()),frozen=verified['signature'],n=verified['n'],before=early,after=late,
     realized=avg(early),projected=avg(late),terminals=len(done),episodes=done)
 local(sys.argv[3]).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print('CAL_AUDIT',len(done),early,late,avg(early),avg(late))
