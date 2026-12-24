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
    path=D/'STATUS.json'
    old=json.loads(path.read_text())
    first=old['start']
    spd=waves*3600/net_s if waves and net_s else None
    eta=bj(time.time()+(goal-waves)*3600/spd) if spd and waves>=3 else None
    data=dict(start=first,beijing=bj(),stage=stage,group=group,waves=waves,goal=goal,gpus=len(devices),devices=list(devices),
              throughput_waves_h=spd,throughput_episodes_h=4*spd if spd else None,net_s=net_s,wait_s=wait_s,eta=eta,
              elapsed_s=time.time()-first,resume='bash reproduce_commands.sh resume',pid=os.getpid(),
              committed={q.name:len(list(q.glob('wave_*.json'))) for q in (D/'recordings').glob('*') if q.is_dir()},
              offline_batches=len(list((D/'results/off/core').glob('*.npz'))),
              locked=[f.stem for f in (D/'plans').glob('locked_N*.json')],**kw)
    write(path,data)
    with (D/'logs/status.jsonl').open('a') as f:print(json.dumps(data,ensure_ascii=False),file=f)
if __name__=='__main__':status('replay/step0/offline pilot','F150',len({q.name for q in (D/'checks/transfer').glob('*/wave*.json')}),[3,4,7,2,5],time.time()-1798028239,goal=8)
