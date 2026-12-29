from base19 import *
import sys,fcntl,traceback
ctrl=A/'control'
lock=(ctrl/'supervisor.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:print('A v2 supervisor already active');sys.exit(0)
check(not (V1/'control/supervisor.pid').read_text().strip() in [x.split()[0] for x in subprocess.check_output(['lslocks','-n','--notruncate','-o','PID,PATH'],text=True).splitlines() if x.endswith(str(V1/'control/supervisor.lock'))],'v1 active')
check(read(ctrl/'GR1_ONLY.json')['active']==['robocasa_gr1'] and TOTAL['robocasa_gr1']*len(CASES)==4800,'scope')
pid=os.getpid()
write(ctrl/'supervisor.pid',str(pid)+'\n')
log(A/'logs/supervisors.jsonl',dict(pid=pid,time=now(),argv=sys.argv))
while not (A/'DONE.json').exists():
    start=time.monotonic()
    try:
        (ctrl/'wake').unlink(missing_ok=True)
        rc=subprocess.run([sys.executable,'-Bu','src/tick.py',str(pid)]).returncode
        print(now(),pid,'cycle',rc,flush=True)
    except Exception:traceback.print_exc()
    while time.monotonic()-start<45 and not (A/'DONE.json').is_file():
        if (ctrl/'wake').exists():break
        time.sleep(1)
