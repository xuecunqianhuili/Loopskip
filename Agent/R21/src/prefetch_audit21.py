"""Process the preset control-level suffix audits during GPU collection. Reuse sealed receipts."""
from control_audit21 import Audit,CACHE,Path,read,time
import fcntl
with open('run/control_audit.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a=Audit(False)
    cache=set()
    try:
        while True:
            status=read('STATUS.json')
            if status['stage']!='production' or status['branches']>15000:break
            ready={}
            for (w,j),slots in sorted(a.v.selected.items()):
                if (w,j) in cache:continue
                if Path(f'collection/suffix/branch/{w:04d}_{j}_null.json').is_file():
                    ready.setdefault(w,[]).append((j,'null','suffix',slots))
            for w,cases in ready.items():
                a.wave(w,cases)
                for j,*_ in cases:cache.add((w,j))
            if len(cache)==len(a.v.selected):break
            time.sleep(45)
    finally:
        if a.sim:a.sim.close()
    print('Sealed suffix receipts',len(a.files),flush=True)
