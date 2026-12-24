"""Block on close/rename events only. The scheduler independently owns all timers."""
import ctypes as c,os,struct,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
lib=c.CDLL(None,use_errno=True)
fd=lib.inotify_init()
assert fd>=0
logs=lib.inotify_add_watch(fd,b'logs',8)
raw=lib.inotify_add_watch(fd,b'raw',128)
assert 0<=logs!=raw and raw>=0
def send(rec): print(json.dumps(rec,ensure_ascii=False),flush=True)
while True:
    events=os.read(fd,65536)
    while events:
        wd,mask,cookie,n=struct.unpack('iIII',events[:16])
        name=events[16:16+n].rstrip(b'\0').decode()
        events=events[16+n:]
        if wd==logs and name=='health.jsonl':
            send(json.loads(Path('logs/health.jsonl').read_text().splitlines()[-1]))
        elif wd==logs and name=='supervisor.rc':
            send(dict(pipeline_exit=Path('logs/supervisor.rc').read_text().splitlines()[-1]))
            raise SystemExit
        elif wd==raw and name.startswith('run_') and name.endswith('.json'):
            data=json.loads(Path('raw',name).read_text())
            send({k:data.get(k) for k in ('name','run','started','elapsed_s','exit_code','physical')})
