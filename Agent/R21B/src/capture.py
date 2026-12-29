import os,time,sys,threading
from pathlib import Path
import pipeline as c
from evalproto import *
c.sup=sys.modules[__name__]
halt=threading.Event()
def update(**kw):pass
def log(path,x):
 with open(path,'a') as f: print(json.dumps(x),file=f,flush=True)
while time.time()<1798506000:
 if len(list(Path('dev/b1_inputs').glob('*.npz')))==120: break
 s=read('../R22/STATUS.json')
 if s['gpus']['2']['reserved'] or occupancy(2)['available_mib'] < max(15800,s['gpus']['2']['peer_extra']+9900):
  time.sleep(20);continue
 p=c.spawn('capture',['src/timeb.py','--capture-dev'],2)
 c.finish(p)
 break
