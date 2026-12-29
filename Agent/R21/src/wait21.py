"""Wake on progress deadline, transition, infrastructure error or stale heartbeat."""
import json,sys,time,os,datetime,subprocess
from pathlib import Path
def state():return json.loads(Path('STATUS.json').read_bytes())
def fail_count():
    f=Path('logs/failures.jsonl')
    return f.stat().st_size if f.exists() else 0
def watch(seconds):
    start=time.monotonic();a=state();fail=fail_count()
    while time.monotonic()-start<seconds:
        b=state()
        age=time.time()-datetime.datetime.fromisoformat(b['heartbeat']).timestamp()
        last=time.time()-datetime.datetime.fromisoformat(b.get('progress_at') or b['started']).timestamp()
        if b['stage']!=a['stage'] or b['stage'] in ('DONE','INTERRUPTED') or b['error'] or not Path('/proc',str(b['pid'])).is_dir():break
        if fail_count()!=fail or age>100 or b['retries']!=a['retries'] or (b['stage'] in ('production','formal') and last>360):break
        if a['timing']=='RUNNING' and b['timing']!='RUNNING':break
        time.sleep(min(10,seconds-(time.monotonic()-start)))
    subprocess.run([sys.executable,'src/inspect21.py'],check=True)
    print('\n'.join(Path('logs/supervisor.log').read_text().splitlines()[-5:])[-1600:])
    if fail_count()!=fail:print(Path('logs/failures.jsonl').read_text()[-1200:])
if __name__=='__main__':watch(int(sys.argv[1]))
