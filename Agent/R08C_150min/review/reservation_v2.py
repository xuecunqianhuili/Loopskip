"""Supplementary alarm for the declared early-evaluation memory reserve. Does not schedule work."""
import os,time,signal,select,fcntl
from guard import P,ROOT,R,read,atomic,now,log
from paths import need
from runner import D,elapsed
lock=open('runtime/reservation.lock','a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
holder=read('runtime/supervisor.json');pid=holder['pid']
fd=os.pidfd_open(pid)
proc=P('/proc')/str(pid)
def ours():
    return (proc/'cwd').resolve()==ROOT and (proc/'stat').read_text().split()[21]==holder['start_ticks'] and holder['boot']==D['boot_id'] and holder['run_id']==D['run_id'] and b'src/supervise.py' in (proc/'cmdline').read_bytes().split(b'\0')
need(ours(),'owner')
atomic('runtime/reservation.json',dict(start=now(),pid=os.getpid(),supervisor=holder,threshold=15360))
prev=0;low=None
while elapsed()<8675 and not select.select([fd],[],[],2)[0]:
    c=read('runtime/permit.json')
    if not c:continue
    f=R/'logs/early_queue.json'
    if not f.exists():continue
    try:stage=read(f)['stage']
    except (OSError,ValueError):continue
    if stage=='done':break
    mem=min(x['free'] for x in c['devices'].values())
    low=(low if low is not None else elapsed()) if mem<15360 else None
    alarm=(stage=='waiting_for_gpu_memory' or (low is not None and elapsed()-low>=12))
    if alarm or low is not None or elapsed()-prev>60:
        log('reservation',dict(min_free_mib=mem,stage=stage,priority='R08',alarm=alarm))
        prev=elapsed()
    if alarm:
        need(ours(),'reused pid')
        atomic('runtime/reservation_alarm.json',dict(utc=now(),stage=stage,mem=mem))
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        break
print(now(),'reservation alarm exited')
