"""R21C persistent single-owner dispatcher. Never signals jobs, including on pressure."""
import sys,time,os,subprocess,json,traceback,math,fcntl,contextlib
from multiprocessing import Pipe
from collections import Counter,deque
from trackc import *
import leasec as L
from evalproto import env_for,canonical,digest
procs={};cool={};recent={};failures=Counter();backoff={};retired=[];errors=deque(maxlen=6)
POLL=15
start=time.time()
caps={'demo':6800,'check':8100,'model':7200,'native':8000,'env':1900,'fit':3400,'time':9100}
def error(e):
 print(time.ctime(),e,flush=True);errors.append(dict(ts=time.time(),event=str(e)));log('logs/errors.jsonl',dict(event=str(e)))
def choose(view,kind,render,native,device):
 cost=caps[kind]
 if native:cost=max(cost,caps['native'])
 gl=caps['env']
 order=sorted(view,key=lambda g:(sum(p.ticket.card==g for p in procs.values()),-view[g]['available']))
 for g in order:
  if time.time()-recent.get(g,0)<15 or time.time()<cool.get(g,0) or (device!=None and g!=device):continue
  if view[g]['available']<cost or view[g]['temp']>80:continue
  slots=[]
  if render:
   for i in [g]+[i for i in order if i!=g]:
    if time.time()<cool.get(i,0) or view[i]['temp']>80:continue
    room=(view[i]['available']-(cost if i==g else 0))//gl
    slots.extend([i]*max(0,min(room,4-len(slots))))
    if len(slots)==4:break
   if len(slots)!=4:continue
  t=L.Lease(g,slots);t.need=Counter({g:cost})
  for i in slots:t.need[i]+=gl
  if t.claim(view):return t
def launch(t,job):
 g=t.card;name=job['name'];n=job['native'];e=env_for([g])
 e.update(R21C_EGL_GPUS=','.join(map(str,t.gl)),R21B_EGL_GPUS=','.join(map(str,t.gl)),R21C_SIGNATURE=get(scope(n)/'plans/protocol.json')['signature'])
 if n:
  e.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',WAM_HARNESS_RECORDINGS=str(scope(n)/'recordings'))
  for k in ('XDG_CACHE_HOME','TMPDIR','MPLCONFIGDIR','NUMBA_CACHE_DIR','XDG_CONFIG_HOME','CUDA_CACHE_PATH','TORCH_HOME','TRITON_CACHE_DIR','HF_HOME'):
   f=scope(n)/'runtime'/k;f.mkdir(parents=True,exist_ok=True);e[k]=str(f)
 cmd=[sys.executable,'-u']+job['args'];fd=()
 pipe=child=None
 if t.gl:
  pipe,child=Pipe();fd=(child.fileno(),);cmd+=['--fd',str(child.fileno())]
 file=scope(n)/'logs'/f'{name}_{g}_{time.time_ns()}.log'
 with file.open('xb') as stream:
  p=subprocess.Popen(cmd,env=e,pass_fds=fd,start_new_session=True,stdout=stream,stderr=subprocess.STDOUT)
 if child:child.close()
 t.pid=p.pid;p.ticket=t;p.job=job;p.name=name;p.file=file;p.pipe=pipe;p.ready=p.exit=False;p.busy=None;p.t0=time.time();p.last=p.t0;p.high=Counter();p.n=0
 procs[p.pid]=p;recent[g]=time.time();t.refresh(L.sample())
 log(scope(n)/'logs/dispatch.jsonl',dict(pid=p.pid,g=g,render=t.gl,uuid=t.u,cap=dict(t.need),lease=t.id,cmd=cmd,log=str(file),signature=e['R21C_SIGNATURE']))
 print(time.ctime(),'start',p.pid,g,name,file.name,flush=True)
def accept(p,w):
 path=casepath(*p.job['wave'],w,p.job['native'])
 x=get(path);assert x['sha256']==canonical(x['rows']) and len(x['rows'])==4
 assert all(r['wave']==w and r['slot']==i for i,r in enumerate(x['rows']))
 log(scope(p.job['native'])/'logs/commits.jsonl',dict(name=p.name,w=w,pid=p.pid,path=str(path),sha=digest(path),gpu=p.ticket.card,seconds=x['wave_s']))
def process():
 changed=False
 for pid,p in list(procs.items()):
  if p.pipe:
   while p.pipe.poll():
    try:x=p.pipe.recv()
    except (EOFError,OSError):break
    p.last=time.time()
    if x==-2:p.ready=True
    else:
     assert x==p.busy,(pid,x,p.busy)
     accept(p,x);p.n+=1;p.busy=None
  rc=p.poll()
  if rc is None:continue
  if p.pipe:p.pipe.close()
  del procs[pid];retired.append(p.ticket);changed=True
  info=dict(pid=pid,name=p.name,returncode=rc,log=str(p.file),busy=p.busy,waves=p.n,peak=dict(p.high),duration=time.time()-p.t0)
  log(scope(p.job['native'])/'logs/exit.jsonl',info)
  print(time.ctime(),'exit',info,flush=True)
  if rc:
   failures[p.name]+=1;cool[p.ticket.card]=time.time()+45
   backoff[p.name]=time.time()+min(240,10*2**min(failures[p.name],5))
   error(info)
  else:
   failures[p.name]=0
   if p.job.get('mark'):write(p.job['mark'],info)
 return changed
def tick():
 raw=L.sample()
 for t in list(retired):
  if t.release():retired.remove(t)
 for p in procs.values():
  t=p.ticket;t.refresh(raw)
  kids={p.pid}|L.children(p.pid)
  for g in t.need:
   m=sum(raw[g]['mem'].get(pid,0) for pid in kids)
   p.high[g]=max(p.high[g],m)
 return L.measure(raw)
def queue():
 from runpy import run_path
 return run_path('src/flowc.py')['queue']()
def dispatch(q,view):
 now=time.time()
 for j in q:
  if not j.get('wave'):continue
  workers=[p for p in procs.values() if p.name==j['name']]
  busy={p.busy for p in workers}
  todo=[w for w in j['todo'] if w not in busy and not casepath(*j['wave'],w,j['native']).exists()]
  for p in workers:
   if p.ready and p.busy is None and not p.exit:
    if not todo:p.exit=True;p.pipe.send(-1);continue
    p.busy=todo.pop(0);p.pipe.send(p.busy);p.last=now
  j['slots']=max(0,len(todo)-sum(not p.ready for p in workers))
 live={j['name'] for j in q}
 for p in procs.values():
  if p.pipe and p.name not in live and p.ready and p.busy is None and not p.exit:
   p.exit=True;p.pipe.send(-1)
 if view is None:return
 cpu=os.cpu_count();allowed=len(os.sched_getaffinity(0))
 mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))/2**20
 psi=float(Path('/proc/pressure/cpu').read_text().split('avg10=')[1].split()[0])
 counts=Counter(p.name for p in procs.values())
 launched=set()
 while True:
  before=len(launched)
  for j in q:
   name=j['name']
   if now<backoff.get(name,0) or Path('run/pause_'+name).exists():continue
   if 'wave' in j and j['slots']<=0:continue
   if 'wave' not in j and counts[name]>=j.get('parallel',1):continue
   if j.get('barrier') and any(p.name in j['barrier'] for p in procs.values()):continue
   if mem<24 or (psi>45 and len(procs)>0):continue
   if j.get('wave') and sum(bool(p.pipe) for p in procs.values())>=max(1,allowed//(5 if psi>18 else 3)):continue
   if j['kind']=='demo' and counts[name]>=max(1,allowed//(4 if psi>12 else 2)):continue
   t=choose(view,j['kind'],bool(j.get('wave')),j['native'],j.get('device'))
   if not t:continue
   try:launch(t,j)
   except BaseException:
    if t.pid is None:retired.append(t)
    raise
   counts[name]+=1;launched.add(t.card)
   if 'wave' in j:j['slots']-=1
   view=tick()
  if len(launched)==before:break
def main():
 for n in [False,True]:
  f=get(scope(n)/'plans/protocol.json');assert f['signature']==canonical(f['spec'])
 print(time.ctime(),'owner',os.getpid())
 scan=pulse=0;view={};q=[]
 while not Path('DONE').is_file() or procs:
  try:
   changed=process();ts=time.time()
   if ts>=scan or changed:
    view=tick();scan=ts+POLL
    log('logs/resources.jsonl',dict(view=view,pids=list(procs),cpu=os.getloadavg()))
    q=queue()
    dispatch(q,view)
    if changed:pulse=0
   else:
    dispatch(q,None)
   if ts>=pulse:
    active={str(p.pid):dict(name=p.name,native=p.job['native'],gpu=p.ticket.card,render=p.ticket.gl,start=p.t0,age=ts-p.last,log=str(p.file),wave=p.busy,peak=dict(p.high)) for p in procs.values()}
    stat(active,view,[j['name'] for j in q] or ['preparing'],list(errors))
    pulse=ts+40
   if not procs and Path('run/reload').exists():
    Path('run/reload').unlink();os.execv(sys.executable,[sys.executable,'-u',__file__])
  except Exception:
   error(traceback.format_exc());time.sleep(4);scan=0
  time.sleep(.4 if procs else 2)
 for t in retired:t.release()
if __name__=='__main__':main()
