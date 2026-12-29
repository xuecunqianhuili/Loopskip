"""UUID scoped, incremental live memory leases. No other project files are read."""
from pathlib import Path
from collections import deque,Counter
import socket,os,fcntl,time,json,uuid,contextlib
from nvstatb import sample
D=Path.cwd()
SHARE=D.parent/'.gpu_dispatch'/socket.gethostname()
SHARE.mkdir(parents=True,exist_ok=True)
MODEL=6300; GL=1350; PAD=1920
peaks=deque()
def live(pid):
    if not pid:return False
    try:
        return (Path('/proc',str(int(pid)),'stat').read_text().rsplit(')',1)[1].strip().split()[0] not in ('Z','X'))
    except (OSError,ValueError):return False
def children(pid):
    try:return set(map(int,Path(f'/proc/{pid}/task/{pid}/children').read_bytes().split()))
    except (ValueError,OSError):return set()
def path(u,l):return SHARE/f'{u}.{l}.json'
def write(p,v):
    q=p.with_name('.'+p.name+'.'+str(os.getpid()))
    q.write_text(json.dumps(v,separators=(',',':'))+'\n');os.replace(q,p)
@contextlib.contextmanager
def locks(us):
    files=[]
    with contextlib.ExitStack() as stack:
        for u in sorted(set(us)):
            f=stack.enter_context((SHARE/(u+'.lock')).open('a+'))
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                yield False;return
            files.append(f)
        yield True
def list_reservations(u):
    total=0;covered=set()
    for p in SHARE.glob(u+'.*.json'):
        try:z=json.loads(p.read_bytes())
        except FileNotFoundError:continue
        except ValueError:return 999999,set()
        owner=z.get('owner_pid');worker=z.get('worker_pid')
        if not live(owner) and not live(worker):
            if time.time()-float(z.get('updated_at',0))>40:continue
        if worker:covered.add(int(worker));covered.update(children(worker))
        total+=max(0,int(z['pending_mib']))
    return total,covered
def measure(raw=None):
    if raw is None:raw=sample()
    now=time.time();peaks.append((now,raw))
    while peaks and now-peaks[0][0]>120:peaks.popleft()
    out={}
    for i,d in raw.items():
        p,c=list_reservations(d['uuid'])
        m=d['mem'];past={}
        for _,a in peaks:
            for pid,v in a[i]['mem'].items():
                if pid not in c:past[pid]=max(v,past.get(pid,0))
        risk=sum(v-m.get(pid,0) for pid,v in past.items() if v>m.get(pid,0) and live(pid))
        # Repeated 6 GiB phase swings include PID handoffs. Reserve only
        # the part of recent gross volatility not already charged live.
        high=max((a[i]['free'] for _,a in peaks),default=d['free'])
        low=min((a[i]['free'] for t,a in peaks if now-t<65),default=d['free'])
        delta=max(0,d['free']-low)
        pad=PAD+min(6000,max(0,delta-risk))
        r=dict(uuid=d['uuid'],free=d['free'],util=d['util'],temp=d['temp'],safety=pad,leases=p,fluctuation=risk,
               pending=p+risk,available=d['free']-pad-p-risk)
        out[i]=r
    return out
class Lease:
    def __init__(self,card,gl,pid=None):
        self.card=card;self.gl=gl;self.pid=pid;self.id='R21C_'+str(os.getpid())+'_'+uuid.uuid4().hex[:12]
        self.u={};self.need=Counter({card:MODEL})
        for g in gl:self.need[g]+=GL
        self.began=time.time()
    def emit(self,raw):
        procs=({self.pid}|children(self.pid)) if self.pid else set()
        for g,cap in self.need.items():
            u=self.u[g]
            used=sum(n for p,n in raw[g]['mem'].items() if p in procs)
            write(path(u,self.id),dict(owner_pid=os.getpid(),worker_pid=self.pid,pending_mib=max(0,cap-used),updated_at=time.time(),
                                       peak_mib=cap,observed_mib=used,started_at=self.began))
    def claim(self,view):
        self.u={g:view[g]['uuid'] for g in self.need}
        with locks(self.u.values()) as ok:
            if not ok:return False
            raw=sample();new=measure(raw)
            if any(new[g]['uuid']!=u for g,u in self.u.items()):return False
            if self.pid is None:
                if any(new[g]['available']<cost for g,cost in self.need.items()):return False
                if new[self.card]['free']<self.need[self.card]+PAD:return False
            self.emit(raw);return True
    def refresh(self,raw):
        with locks(self.u.values()) as ok:
            if not ok:return False
            self.emit(raw);return True
    def release(self):
        with locks(self.u.values()) as ok:
            if not ok:return False
            for u in self.u.values():path(u,self.id).unlink(missing_ok=True)
            return True
def choose(view,avoid,cool):
    order=sorted(view,key=lambda i:(view[i]['available']<MODEL+4*GL,-view[i]['available']))
    for g in order:
        if g in avoid or cool.get(g,0)>time.time():continue
        d=view[g]
        if d['available']<MODEL:continue
        slots=[]
        for j in [g]+[i for i in order if i!=g]:
            if cool.get(j,0)>time.time():continue
            avail=view[j]['available']-(MODEL if j==g else 0)
            count=max(0,min(4-len(slots),avail//GL))
            slots.extend([j]*count)
            if len(slots)==4:break
        if len(slots)==4:
            ticket=Lease(g,slots)
            if ticket.claim(view):return ticket
    return None
