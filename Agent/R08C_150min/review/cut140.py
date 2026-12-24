"""One-shot 140-minute budget check using the current run's measured throughput."""
import os,signal,time,select,datetime
from guard import P,ROOT,read,atomic,log,now
from runner import D,elapsed
from paths import need
m=read('runtime/supervisor.json')
pid=m['pid'];p=P('/proc')/str(pid)
def ours():
    return (p/'cwd').resolve()==ROOT and m==read('runtime/supervisor.json') and m['run_id']==D['run_id'] and m['boot']==D['boot_id'] and (p/'stat').read_text().split()[21]==m['start_ticks'] and b'src/supervise.py' in (p/'cmdline').read_bytes().split(b'\0')
fd=os.pidfd_open(pid)
need(ours(),'supervisor')
atomic('runtime/cut140.json',dict(utc=now(),target=D['no_new_utc'],supervisor=m,alarm_pid=os.getpid()))
while elapsed()<8400:
    if select.select([fd],[],[],min(30,max(.01,8400-elapsed())))[0]:raise SystemExit()
phase=read('runtime/progress.json')
s=read('STATUS.json')
current=phase['current']
if phase['phase']=='finished' or s['state']!='RUN':raise SystemExit()
count=4*len(list(P('checkpoints',current).glob('wave-*.json')))
n=count-phase.get('prior',0)
per=(time.monotonic()-phase.get('formal_start',time.monotonic()))/max(1,n) if phase['phase']=='formal' and n>0 else None
eta=per*(2000-count) if per else None
decision=bool(eta is None or elapsed()+eta>=8700)
log('time_gate',dict(utc=now(),elapsed=elapsed(),group=current,committed=count,phase=phase['phase'],estimated_remaining_s=eta,remaining_until_145_s=8700-elapsed(),halt=decision))
if decision and ours() and read('runtime/permit.json').get('group') and read('STATUS.json')['state']=='RUN':
    signal.pidfd_send_signal(fd,signal.SIGTERM)
