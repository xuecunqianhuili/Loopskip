if __name__=='__main__' and __import__('pathlib').Path(__file__).resolve().parents[1].joinpath('v2/control/scope.json').exists():
    raise SystemExit('R19A v1 retired. Use v2/reproduce_commands.sh resume')
from base19 import *
import fcntl,sys,traceback
from resources19 import snapshot
lock=(A/'control/supervisor.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:print('R19A supervisor already active');sys.exit(0)
pid=os.getpid()
write(A/'control/supervisor.pid',str(pid)+'\n')
write(A/'control/first.json',dict(pid=pid,start=now()) if not (A/'control/first.json').exists() else read(A/'control/first.json'),seal=True)
while True:
    start=time.monotonic()
    try:
        g=snapshot()
        snap=dict(time=now(),supervisor=pid,devices=g)
        write(A/'control/resources.json',snap)
        log(A/'logs/resources.jsonl',snap)
        if (A/'control/enabled').exists():
            rc=subprocess.run([sys.executable,'-Bu','src/tick.py',str(pid)]).returncode
            if rc:print(now(),'tick exit',rc)
            elif (A/'DONE.json').exists():break
        else:
            hist={k:maybe(v/'STATUS.json') for k,v in OLD.items()}
            status=dict(pid=pid,heartbeat=now(),phase='PREPARING',devices=g,gpu_uuids=[],borrowed=[],demand=2,preferred=[7,6],idle=[d['id'] for d in g if d['idle']],
                        progress={d:{c:0 for c in CASES} for d in TOTAL},expected=TOTAL,throughput=None,eta=None,
                        dependencies={k:{f:h.get(f) for f in ['stage','controller','verified','expected','episodes_per_hour','eta_s','time','sid','sig']} for k,h in hist.items()})
            write(A/'STATUS.json',status)
        print(now(),'checked',pid,'idle',[d['id'] for d in g if d['idle']])
    except Exception:traceback.print_exc()
    for _ in range(max(1,75-int(time.monotonic()-start))):
        if (A/'control/wake').exists():
            (A/'control/wake').unlink(missing_ok=True);break
        time.sleep(1)
