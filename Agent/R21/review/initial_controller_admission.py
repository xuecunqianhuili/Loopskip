"""Temporary admission for extra R21 collectors from the original resident supervisor only.

The original parent admitted from a single free-memory reading. During an EGL task
change the old contexts can already be gone while new ones are still opening.
Wait before loading CUDA until five scans grant capacity. All subsequent R21
controllers do this themselves in admission21. No changes to any inference path.
"""
import os,sys

def reserve21():
    from collections import deque
    import json,select,time
    g=os.environ['R08_GPU']
    fd=int(sys.argv[2])
    start=last=time.time()
    while True:
        with open('logs/capacity.jsonl','rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-32000))
            scans=[json.loads(line)['devices'][g]['free'] for line in deque(f,maxlen=5)]
        if len(scans)==5 and min(scans)>=12900:
            print('R21 admission ready',g,scans,'unix',time.time(),flush=True)
            return
        if last==start or time.time()-last>60:
            last=time.time()
            print('R21 waiting without CUDA, free MiB',g,scans,flush=True)
        if select.select([fd],[],[],10)[0] or os.getppid()!=3001974:
            os._exit(0)
if (os.getppid()==3001974 and sys.argv[:2]==['src/collect21.py','3001974']
    and len(sys.argv)==3 and os.getcwd()=='/home/jmguo/code/LooSkip/Agent/R21'
    and os.environ.get('R21')==os.getcwd()):
    reserve21()
