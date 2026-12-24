from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,select,time,subprocess
R=Path(__file__).resolve().parent
def finish(g_pid):
    g,pid=g_pid
    import ctypes
    try:fd=ctypes.CDLL(None).syscall(434,pid,0)
    except OSError:fd=-1
    try:assert fd>=0
    except AssertionError:pass
    else:
        select.select([fd],[],[])
        os.close(fd)
    if (R/f'raw/smoke_{g}.json').is_file():return
    with (R/f'logs/egl_{g}.log').open('w') as f:
        code=subprocess.call(['bash','supplement.sh',str(g)],cwd=R,stdout=f,stderr=subprocess.STDOUT)
    (R/f'logs/egl_{g}.rc').write_text(str(code)+'\n')
    print(g,code)
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(finish,zip((0,1,2,4,5,6),(3127058,3127122,3127251,3127335,3127370,3127417))))
