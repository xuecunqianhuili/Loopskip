"""One process per assigned device; exec preserves the PID, job, descriptors and process group."""
import sys,os,time
from guard import read,atomic,now,log
from paths import need
from runner import permit
job=read(sys.argv[1])
w=job['worker']
d=read('plans/topology.json')[w]
idx=d['index']
need(0<idx<=7 and d['uuid']==os.environ['CUDA_VISIBLE_DEVICES'] and str(idx)==os.environ['MUJOCO_EGL_DEVICE_ID'],'worker topology')
started=time.monotonic()
prior=None
tick=0.
while True:
    lease=permit()
    free=lease['devices'].get(str(idx),{}).get('free',0)
    # Existing policy.setup requires >14 GiB after CUDA context creation.
    state='launch' if free>=15*1024 else 'waiting'
    if state!=prior or time.monotonic()-tick>=60:
        row=dict(pid=os.getpid(),index=idx,worker=w,uuid=d['uuid'],job=sys.argv[1],stage=job['stage'],id=job['id'],state=state,free_MiB=free,waiting_s=round(time.monotonic()-started,2))
        log('admission',row)
        atomic(f'runtime/admission-{idx}.json',dict(updated=now(),**row))
        print(now(),row,flush=True)
        prior=state;tick=time.monotonic()
    if state=='launch':
        os.execv(sys.executable,[sys.executable,'-Bu','src/worker.py',*sys.argv[1:]])
    time.sleep(3)
