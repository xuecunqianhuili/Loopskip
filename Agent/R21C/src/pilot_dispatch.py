import os,sys,time,subprocess,json
from leasec import Lease,sample,measure
from evalproto import env_for
v=measure()
for i in sorted(v,key=lambda i:-v[i]['available']):
 t=Lease(i,[])
 t.need[i]=8400
 if t.claim(v):break
else:raise SystemExit(75)
try:
 e=env_for([i]);args=sys.argv[1:] or ['src/checkc.py','--pilot']
 if '--native' in args:e['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
 p=subprocess.Popen([sys.executable,'-u',*args],env=e,start_new_session=True)
 t.pid=p.pid; print(time.time(),p.pid,i,t.u,t.id,v[i],flush=True)
 peak=0
 while p.poll() is None:
  raw=sample();t.refresh(raw)
  peak=max(peak,raw[i]['mem'].get(p.pid,0))
  time.sleep(0.45)
 print(time.time(),p.returncode,peak,flush=True)
 sys.exit(p.returncode)
finally:
 while not t.release():time.sleep(0.05)
