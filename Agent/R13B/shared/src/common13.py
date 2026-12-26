from pathlib import Path
import sys,os,time,hashlib,json,fcntl,datetime,subprocess,shutil,contextlib
OUT=Path(__file__).resolve().parents[2]
REPO=OUT.parents[1]
A=OUT.parent/'R13A'
OFF=REPO/'third_git/LoopedWAM'
WAN=REPO/'checkpoints/Wan2.1-T2V-1.3B'
BENCH=os.environ.get('BENCH','shared')
D=OUT/BENCH
P=D/'plans'
C=D/'checks'
R=D/'run'
CK=D/'checkpoints'
S=OUT/'shared/src'
TWIN=BENCH=='robotwin'
E,DIM,V=(24,14,3) if TWIN else (12,29,1)
WEIGHTS=A/'weights'/('robotwin50' if TWIN else 'robocasa_gr1')/'LoopedWAM-E'
DOMAINS=('robocasa_gr1','robotwin')
GB=128
END=10850
MILESTONES={100,2170,4340,6510,8680,10850}
def require(cond,msg):
    if not cond: raise ValueError(str(msg))
def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(2**23),b''): h.update(a)
    return h.hexdigest()
def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def sig(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()
def read(p):
    return json.loads(Path(p).read_bytes())
def maybe(p,default=None):
    return read(p) if Path(p).exists() else default
@contextlib.contextmanager
def locked(p,block=True):
    with Path(p).open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if block else fcntl.LOCK_NB))
        yield f
def flushdir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally:os.close(fd)
def write(p,obj,immutable=False):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if immutable and p.exists():
        require(sig(read(p))==sig(obj),f'signature changed: {p}');return
    temp=p.with_name('.'+p.name+f'.{os.getpid()}.{time.time_ns()}')
    with temp.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1)
        f.flush();os.fsync(f.fileno())
    os.replace(temp,p);flushdir(p.parent)
def event(stage=None,**fields):
    with locked(R/'event.lock'):
        x=maybe(R/'stage.json',{})
        if stage: x['stage']=stage
        x.update(fields,beijing=stamp())
        write(R/'stage.json',x)
        with (D/'logs/events.jsonl').open('a') as f:print(canonical(x),file=f)
        write(D/'STATUS.json',x)
    if fields.get('step') in [1,100] or stage: print('event',canonical(x)[:1600],flush=True)
def cuda_query():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    dev=[dict(id=int(i),uuid=u,free_mib=int(m),util=int(v),jobs=[],r14c=False) for (i,u,m,v) in (s.split(', ') for s in rows.splitlines())]
    pidmap={r['uuid']:r for r in dev}
    r14=maybe(OUT.parent/'R14C/STATUS.json',{})
    live=time.time()<datetime.datetime.fromisoformat(r14.get('deadline','1970-01-01T00:00:00+00:00')).timestamp() and not r14.get('accepted',False)
    if live and (r14.get('remaining',0)>0 or r14.get('controller',False)):
        for i in r14.get('owners',{}):dev[int(i)]['r14c']=True
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
    for line in procs.splitlines():
        uid,pid,m=line.split(', ')
        if uid not in pidmap:continue
        g=pidmap[uid]
        try:cwd=os.readlink('/proc/'+pid+'/cwd')
        except OSError:cwd=''
        if live and '/R14C' in cwd:g['r14c']=True
        g['jobs'].append([int(pid),m,'R14C' if '/R14C' in cwd else 'R13B' if '/R13B' in cwd else 'shared'])
    return dev
