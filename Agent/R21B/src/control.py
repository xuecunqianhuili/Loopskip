import json,os,sys,time,subprocess as sp,signal
from datetime import datetime,timezone,timedelta
from pathlib import Path
if __name__=='__main__':
 os.execvp('bash',['bash',str(Path(__file__).resolve().parents[1]/'launch.sh')])
from evalproto import *
from pipeline import spawn,finish,terminate,procs
import pipeline as c
import threading
halt=threading.Event()
c.sup=sys.modules[__name__]
os.set_inheritable(9,False)
CN=timezone(timedelta(hours=8))
deadline=datetime(2026,12,29,9,tzinfo=CN).timestamp()
def bj(t=None):return datetime.fromtimestamp(t or time.time(),CN).isoformat(timespec='seconds')
def replace(p,v):
 p=Path(p);q=p.with_name('.'+p.name+'.'+str(os.getpid()))
 q.write_text(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 q.replace(p)
def log(path,r):
 with open(path,'a') as f:print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
S={'project':'R21B','deadline':bj(deadline),'pid':os.getpid(),'started':bj(),'stage':'qualification','port':47219}
def update(**kwargs):S.update(kwargs)
def pulse():
 update(time=bj(),ts=time.time(),active={p.pid:dict(gpu=p.card,stage=p.job,log=str(p.path),job=p.unit) for p in list(procs.values())},remaining_hours=round((deadline-time.time())/3600,3))
 replace('STATUS.json',S)
 log('logs/heartbeat.jsonl',S)
def capacity():
 from fairlease import measure
 return measure()
