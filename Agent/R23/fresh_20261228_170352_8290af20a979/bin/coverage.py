"""No score access. Poll only R23 keys and infrastructure events."""
import time,sqlite3,datetime as dt,os,sys,json,fcntl,collections
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from master import W,R,read,sha,now,log
assert sys.argv[1:]==[str(W),R] and W==P.cwd()
lock=open('runtime/coverage.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
manifest=read('scenes/dev/manifest.json')
assert manifest['run_id']==R and read('runtime/dev_admission.json')['input']==sha('scenes/dev/manifest.json')
keys={x['key'] for x in manifest['rows']};assert len(keys)==200
def progress(kind):
 ev=R+'_dev_'+kind;base=W/'records'/ev
 file=base/f'recording-{ev}.sqlite'
 summary=dict(done=0,errors=[],pending=[],shards={})
 if not file.exists():return summary,set()
 con=sqlite3.connect(file.as_uri()+'?mode=ro',uri=True,timeout=10)
 try:
  con.execute('BEGIN')
  if con.execute("select count(*) from sqlite_master where type='table' and name='work_queue'").fetchone()[0]<1:return summary,set()
  terms=con.execute("select task_name,eid from episode_results where status in ('success','fail')").fetchall()
  got={k for k,e in terms}
  assert len(got)==len(terms) and got<=keys
  summary['done']=len(got)
  summary['errors']=[dict(key=k,eid=e,reason=s) for k,e,s in con.execute("select task_name,eid,failure_reason from episode_results where status='error'")]
  for i,j,done in con.execute("select item,shard_id,done from work_queue where shard_id is not null"):
   if done:summary['shards'][str(j)]=summary['shards'].get(str(j),0)+1
   else:summary['pending'].append((j,manifest['rows'][i]['key']))
  return summary,got
 finally:con.close()
while not (W/'runtime/receipt_final').exists():
 try:
  fx,a=progress('Fixed42');ad,b=progress('Adaptive')
  report=dict(run_id=R,ts=now(),Fixed42=fx,Adaptive=ad,pairs=len(a&b))
  tmp=W/'runtime/coverage.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False));tmp.replace(W/'runtime/coverage.json')
  log('logs/coverage.jsonl',report)
  if len(a&b)==200:break
 except Exception as e:print(now(),repr(e),flush=True)
 time.sleep(20)
