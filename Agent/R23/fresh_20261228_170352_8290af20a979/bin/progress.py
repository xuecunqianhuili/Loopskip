from pathlib import Path as P
import json,os,datetime as dt,time,fcntl
W=P(os.environ['WORK']);R=os.environ['RUN_ID']
tz=dt.timezone(dt.timedelta(hours=8))
assert W==P.cwd()
def read(p):return json.load(open(p))
def save(p,j):
 p=P(p);t=p.with_suffix('.pulse'); t.write_text(json.dumps(j,indent=2,ensure_ascii=False)+'\n');os.replace(t,p)
def alive(pid):
 try: os.kill(pid,0);return True
 except ProcessLookupError:return False
def update():
 s=read('STATUS.json');assert s['run_id']==R
 active=[x for x in s['active'] if not x.get('external') and alive(x['pid'])]
 ext={}
 if P('logs/stages.jsonl').exists():
  for l in open('logs/stages.jsonl'):
   j=json.loads(l);assert j['run_id']==R;ext[j['id']]=j
  for r in ext.values():
   if 'exit_code' not in r and alive(r['pid']):
    active.append(dict(pid=r['pid'],uuid=r['gpu'],job=r['tag'],mode=r['role'],log=r['log'],external=True))
 u=0
 for q in ['pilot_fit','fixed','adaptive']:
  p=P(f'router/{q}/progress.json')
  if p.exists(): u+=read(p)['updates']
 if P('router/pilot/done.json').exists() and not P('router/pilot_fit/progress.json').exists():u+=1
 s['training_updates']=u
 s.update(active=active,environments=sum(x['mode'] in ['scene','native','run'] for x in active),
          services=[x for x in active if x['mode']=='serve'],timestamp=dt.datetime.now(tz).isoformat(timespec='seconds'))
 prev=read('runtime/previous.json') if P('runtime/previous.json').exists() else dict(ts=dt.datetime.fromisoformat('2026-12-28T17:03:52+08:00').timestamp())
 t=time.time(); keys=['native','harness','training_updates','dev_pairs']
 s.update(delta_seconds=round(t-prev['ts']),delta={k:s[k]-prev.get(k,0) for k in keys})
 if t-prev['ts']>1100:
  save('runtime/previous.json',dict(ts=t,**{k:s[k] for k in keys}))
 if s['stage'] in ('engineering_audit','build') and active:s['bottleneck']='Running '+', '.join(x['job'] for x in active)
 if read('STATUS.json')['stage']==s['stage']:
  save('STATUS.json',s)
  with open('logs/progress.jsonl','a') as f:print(json.dumps(s,ensure_ascii=False),file=f)
if __name__=='__main__':
 f=open('runtime/progress.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:update()
  except Exception as e:print(time.time(),repr(e),flush=True)
  time.sleep(40)
