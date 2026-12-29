"""Admission and preemption using live aggregate metrics and this run's PID ledger."""
import os,sys,subprocess as sp,time,signal,threading,json,math
from pathlib import Path as P
from master import W,R,read,log,now
def sample():
 def smi(*args):return sp.check_output(['nvidia-smi',*args],text=True,timeout=15).splitlines()
 g={}
 for raw in smi('--query-gpu=index,uuid,memory.free,utilization.memory,power.draw,power.limit,temperature.gpu','--format=csv,noheader,nounits'):
  i,u,m,b,w,lim,temp=raw.split(', ')
  g[i]=dict(uuid=u,index=int(i),free=int(m),bw=int(b),power=float(w),power_cap=float(lim),temp=int(temp),reservation={},activity={})
 for line in smi('--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'):
  if not line.strip():continue
  u,p,m=line.split(', ')
  for dev in g.values():
   if dev['uuid']==u:dev['reservation'][p]=int(m)
 def cpu():
  allowed={'cpu'+str(ct) for ct in os.sched_getaffinity(0)}
  ticks=[list(map(int,l.split()[1:9])) for l in open('/proc/stat') if l.split()[0] in allowed]
  return sum(map(sum,ticks)),sum(t[3] for t in ticks),len(ticks)
 t0,i0,c=cpu()
 for row in smi('pmon','-s','u','-c','1'):
  fields=row.split()
  if len(fields)<5 or fields[0] not in g or fields[1]=='-':continue
  sm,mem=[int(v) if v.isdigit() else 0 for v in fields[3:5]]
  if sm or mem:g[fields[0]]['activity'][fields[1]]=[sm,mem]
 t1,i1,c=cpu()
 psi=float(open('/proc/pressure/cpu').readline().split()[1][6:])
 ram=next(int(x.split()[1])/2**20 for x in open('/proc/meminfo') if x.startswith('MemAvailable:'))
 jobs={}
 for line in open('logs/stages.jsonl'):
  try:
   j=json.loads(line)
   assert j['run_id']==R
   jobs[j['id']]=j
  except json.JSONDecodeError:continue
 live=[j for j in jobs.values() if 'exit_code' not in j and P('/proc',str(j['pid'])).exists()]
 for dev in g.values():
  own=[j for j in live if j['gpu']==dev['uuid']]
  dev['jobs']={str(j['pid']):j['tag'] for j in own}
  dev['external_bw']=sum(a[1] for p,a in dev['activity'].items() if p not in dev['jobs'])
 return dict(ts=now(),devices={d['uuid']:d for d in g.values()},cpu_psi=psi,free_cores=round(c*(i1-i0)/max(1,t1-t0),2),ram_gib=round(ram,1),load=os.getloadavg())
def admit(label,n_env,n_server,allowed=None):
 assert n_env+n_server>0
 while True:
  try:x=sample()
  except (sp.SubprocessError,OSError,ValueError) as e:
   log('logs/admission.jsonl',dict(label=label,admitted=False,monitor_error=repr(e)))
   time.sleep(15);continue
  eligible=[v for u,v in x['devices'].items() if (allowed is None or u in allowed) and not v['jobs'] and v['temp']<76 and v['bw']<60 and v['external_bw']<55 and v['power']<.78*v['power_cap']]
  eligible.sort(key=lambda v:v['free']-70*v['external_bw']-7*v['power'],reverse=True)
  threshold=11776 if label.startswith('dev_') else 9050
  env=[v['uuid'] for v in eligible if v['free']>=threshold][:n_env]
  server=[v['uuid'] for v in eligible if v['free']>=7900 and v['uuid'] not in env][:n_server]
  good=len(env)==n_env and len(server)==n_server and x['cpu_psi']<52 and x['ram_gib']>=16*(n_env+n_server) and x['free_cores']>=max(.55,.48*n_env)
  log('logs/admission.jsonl',dict(**x,label=label,env=env,server=server,admitted=good))
  if good:
   print('ADMITTED',label,now(),env,server,flush=True)
   return env,server
  time.sleep(24)
class Guard:
 def __init__(self,label,uuids):
  self.label=label;self.uuids=uuids;self.halt=threading.Event();self.th=threading.Thread(target=self.watch,daemon=True)
 def __enter__(self):self.th.start();return self
 def __exit__(self,*args):self.halt.set();self.th.join(timeout=20)
 def watch(self):
  counts={u:0 for u in self.uuids}
  measured=time.monotonic()
  while not self.halt.wait(23):
   try:
    x=sample();measured=time.monotonic();bad=[]
    for u in list(counts):
     d=x['devices'][u]
     high=d['external_bw']>=58 or d['bw']>=82 or d['power']>.9*d['power_cap'] or x['cpu_psi']>76
     counts[u]=counts[u]+1 if high else 0
     if d['free']<1700 or d['temp']>=81 or counts[u]>=3 or x['ram_gib']<28:bad.append(u)
    log('logs/admission.jsonl',dict(**x,label=self.label,monitor=True,pressure=bad))
    if bad and not self.halt.is_set() and self.label in ('dev_Fixed42','dev_Adaptive'):
     for uid in list(bad):
      owned=x['devices'][uid]['jobs']
      matching=[int(k) for k,v in owned.items() if v.startswith(self.label+'_run_')]
      if len(matching)!=1:continue
      pid=matching[0]
      try:
       fd=os.pidfd_open(pid)
       try:
        args=(P('/proc')/str(pid)/'cmdline').read_bytes().decode().split(chr(0))
        assert 'src/confirmed.py' in args and args[args.index('--work')+1]==str(W) and args[args.index('--run-id')+1]==R and args[args.index('--role')+1]=='run'
        job=P(args[args.index('--job')+1])
        assert read(job)['eval_id']==R+'_'+self.label
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        log('logs/admission.jsonl',dict(retire_environment=pid,label=self.label,uuid=uid,job=str(job)))
        print('YIELD ONE ENV',now(),uid,pid,flush=True)
       finally:os.close(fd)
      except ProcessLookupError:pass
      bad.remove(uid);counts.pop(uid)
    if bad and not self.halt.is_set():
     print('YIELD',now(),bad,flush=True)
     os.kill(os.getpid(),signal.SIGINT);return
   except Exception as e:
    log('logs/admission.jsonl',dict(label=self.label,monitor_error=str(e)))
    if time.monotonic()-measured>100 and not self.halt.is_set():os.kill(os.getpid(),signal.SIGINT);return
