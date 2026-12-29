"""Apply a scheduler-only update after the previous controller has no live workers."""
import os,time,subprocess,fcntl
from pathlib import Path
from evalproto import read,now
def apply():
    src=Path('run')
    owner=read('STATUS.json')['pid']
    def state():
        v=read('STATUS.json')
        if v['pid']!=owner or v['stage']!='formal' or time.time()>1798505100 or not Path(f'/proc/{owner}').is_dir():raise SystemExit(0)
        return v
    while True:
        s=state()
        if not s['active'] and time.time()-s['ts']<15:
            (src/'no_admit').touch()
            try:
                time.sleep(6)
                s=state()
                if s['active']:continue
                if Path('run/drain').exists():return
                if Path(f'/proc/{owner}/task/{owner}/children').read_bytes().strip():continue
                print(now(),'No child processes, update dormant scheduler',owner,flush=True)
                (src/'drain').touch()
                with (src/'control.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX)
                (src/'drain').unlink()
                (src/'no_admit').unlink(missing_ok=True)
                subprocess.run(['bash','launch.sh'],check=True)
                time.sleep(10)
                subprocess.run(['bash','launch.sh'],check=True)
                return
            finally:(src/'no_admit').unlink(missing_ok=True)
        time.sleep(4)
if __name__=='__main__':apply()
