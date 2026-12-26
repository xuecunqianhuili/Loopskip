import os,json,time,datetime,subprocess
from pathlib import Path
D=Path(__file__).resolve().parents[1]
BJT=datetime.timezone(datetime.timedelta(hours=8))
def bj(t=None):return datetime.datetime.fromtimestamp(time.time() if t is None else t,BJT).isoformat(timespec='seconds')
def write(path,v):
    path=Path(path)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        f.write(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
def status(stage,group,waves=0,devices=(),net_s=0,wait_s=0,goal=500,**kw):
    write(D/'runtime'/f'status_{group}.json',dict(beijing=bj(),stage=stage,group=group,waves=waves,goal=goal,devices=list(devices),net_s=net_s,wait_s=wait_s,pid=os.getpid(),**kw))
