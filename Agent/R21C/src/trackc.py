from pathlib import Path
import time,os,json,hashlib
from collections import Counter
D=Path.cwd()
def get(p):return json.loads(Path(p).read_bytes())
def write(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name('.'+p.name+'.'+str(os.getpid()))
 raw=x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n'
 with t.open('w') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 os.replace(t,p);assert p.read_text()==raw
def log(p,x):
 with Path(p).open('a') as f:f.write(json.dumps({'ts':time.time(),**x},ensure_ascii=False,allow_nan=False)+'\n')
def scope(native):return D/'native_e' if native else D
def casepath(stage,case,w,n=False):return scope(n)/f'results/{stage}/{case}/wave_{w:03d}.json'
def count(stage,case,n=False):
 return sum(1 for p in (scope(n)/f'results/{stage}/{case}').glob('wave_???.json'))
def number():return len(list((D/'shards/demo').glob('???.sha256')))
def stat(active,view,phase,err):
 root=get('STATUS.json')
 native=get('native_e/STATUS.json')
 ts=time.time()
 goals={'Adaptive':count('formal','Adaptive')*4,'Fixed42':count('formal','Fixed42')*4,'Native-Transfer':count('formal','Native-Transfer',True)*4}
 n=number()
 train=count('train','pi0')
 fired=list(Path('checks').glob('train_*.json'))
 confirm=[{p.name for p in (D/'results/confirm'/k).glob('wave_???.json')} for k in ['pi0','final']]
 stats=dict(ts=ts,utc=time.strftime('%F %T UTC',time.gmtime(ts)),controller=os.getpid(),phase=phase,errors=err,
     windows=n*32,demo_shards=n,updates=sorted(p.stem for p in fired),train_roots=train*4,train_waves=train,
     paired_dev=len(confirm[0]&confirm[1])*4,price={k:count('price',k)*4 for k in ('pi0a','finala')},formal=goals,
     active=active,capacity=view,signature=get('plans/protocol.json')['signature'],started=root['started'])
 stats['branches']=sum(x.get('n',0) for x in [get('run/branches.json')] if x) if Path('run/branches.json').is_file() else 0
 for dest,v in [(D,stats),(D/'native_e',dict(stats,signature=get('native_e/plans/protocol.json')['signature'],started=native['started'],formal={'Native-Transfer':goals['Native-Transfer']},active={k:z for k,z in active.items() if z['native']},engineering=count('engineering','Mask41',True)*4,router_smoke=count('engineering','Native-Transfer',True)*4))]:
  if dest!=D:
   for k in ('windows','demo_shards','updates','train_roots','branches','train_waves','price','paired_dev'):v.pop(k)
  write(dest/'STATUS.json',v);log(dest/'logs/heartbeat.jsonl',v)
  old=dest/'run/last.json'
  prior=get(old) if old.exists() else {}
  if ts-prior.get('ts',0)>=1200:
   fields={k:v[k] for k in ('windows','updates','train_roots','branches','paired_dev','formal') if k in v};fields['ts']=ts
   dif={k:fields[k]-prior.get(k,0) for k in ('windows','train_roots','branches','paired_dev') if k in v}
   dif['formal']={k:val-prior.get('formal',{}).get(k,0) for k,val in v['formal'].items()};dif['updates']=sorted(set(v.get('updates',[]))-set(prior.get('updates',[])))
   log(dest/'logs/progress20.jsonl',dict(snapshot=v,delta=dif));write(old,fields)
