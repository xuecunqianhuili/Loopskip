import time,os,json,subprocess as sp,fcntl
from pathlib import Path as P
W=P(os.environ['WORK']);R=os.environ['RUN_ID'];assert W==P.cwd()
f=open('runtime/telemetry.lock','w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
 try:
  s=json.load(open('STATUS.json')); assert s['run_id']==R
  pids={int(p['pid']) for p in s.get('active',[])}
  parents=set(pids)
  for pid in parents:
   try:pids.update(map(int,(P('/proc')/str(pid)/'task'/str(pid)/'children').read_text().split()))
   except OSError:pass
  if pids:
   vals=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
   own=[dict(gpu=g,pid=int(p),used_mib=int(m)) for g,p,m in (row.split(', ') for row in vals.splitlines()) if int(p) in pids and m.isdigit()]
   with open('logs/telemetry.jsonl','a') as log: print(json.dumps(dict(ts_ns=time.time_ns(),run_id=R,stage=s['stage'],load=os.getloadavg(),procs=own)),file=log)
 except Exception as e:print(time.time(),repr(e),flush=True)
 time.sleep(5)
