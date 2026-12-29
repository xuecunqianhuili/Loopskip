from pathlib import Path
import sys,time,os,json,tempfile,hashlib,fcntl,contextlib,subprocess,itertools
from base19 import read,sig,sha,check,model,now,canon,signed
D=Path(__file__).resolve().parents[1]
F=D.parent/'R19A/v2/gr1_fresh'
A=D.parent/'R13A'
G='robocasa_gr1'
E=model(G)
WAN=D.parents[1]/'checkpoints/Wan2.1-T2V-1.3B'
DEV=read(A/'checks/devices.json')
PATHS=[()]+list(itertools.combinations(range(1,7),3))
def get(f):
    return read(f) if Path(f).exists() else {}
def log(f,record):
    with Path(f).open('a') as out:out.write(canon(record)+'\n')
def put(path,data,seal=False):
    path=Path(path).resolve()
    check(path.is_relative_to(D),path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        if callable(data):data(f)
        else:f.write(data if isinstance(data,bytes) else (data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+'\n').encode())
        f.flush();os.fsync(f.fileno())
    try:
        if seal:
            try:os.link(f.name,path)
            except FileExistsError:check(sha(path)==sha(f.name),'incompatible '+str(path))
        else:os.replace(f.name,path)
    finally:Path(f.name).unlink(missing_ok=True)
@contextlib.contextmanager
def lock(name,wait=False):
    with open(D/'state'/(name+'.lock'),'a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:yield False;return
        yield True
def verify():
    check(E['checkpoint_sha256']=='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932','E')
    for t in ('checkpoint','stats'):check(sha(E[t])==E[t+'_sha256'],t)
    for line in (A/'review/wan.sha256').read_text().splitlines():
        h,f=line.split();check(sha(WAN/f)==h,f)
    w=read(F/'signatures/weights.json')
    for f,h in w['code'].items():
        if 'LoopedWAM/src/loopedwam/' in f:check(sha(f)==h,f)
    paths=[F/'src'/(n+'19.py') for n in ('paths','service','request','engine','textserver','graphtext','simfast','episodes','devices')]
    paths+=[A/'src/policy13.py',A/'review/wan.sha256']
    doc=dict(domain=G,scope='tabletop',seed=42,noise='reset cpu float32 [1,32,29]',H=32,execute=12,steps=2,d=.5,vision=30,precision='BF16',normalizer='min/max',paths=PATHS,weight=E,code_revision=w['code_revision'],revision=w['revision'],sources={str(p):sha(p) for p in paths},taps=[20,26],x_dim=7197,train=1275,dev=140,tasks=24,train_roots=48,dev_roots=16,anchors=3,lambda_grid=[.01,.1,1.],threshold=0,formal_seed=0,formal_n=1200,steps_per_episode=720)
    put('plans/protocol.json',doc,True)
    print('verified',sig(doc))
if __name__=='__main__':verify()
