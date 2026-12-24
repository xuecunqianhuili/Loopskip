"""One-time transfer of the idle L30 card wait, with no running evaluations."""
import os, signal, time
from pathlib import Path
from common import OUT,save,read
from devices import snapshot,now
from controller import CHECK, record
from resume_eval import check_inputs,locked
from watch import held
assert os.environ.get('TMUX')
cases = check_inputs()
assert all(not (OUT/f'plans/{c}.json').exists() for c in cases)
assert read(OUT/'results/B0_N5/summary.json')['sqlite_checked']==40
cur=snapshot()
assert cur['eligible']==list(range(8)) and cur['required_free_mib']==20480
prev = read(OUT/'logs/baseline/prior_stage.json')
assert prev['label']=='WAIT_FOR_RESERVED_UUIDS' and prev==read(CHECK/'stage.json')
parent, idle = 3171941, 52777
def proc(pid,what):
    return Path('/proc')/str(pid)/what
for pid,script in [(parent,'checks/change_scheduler.py'),(idle,'src/post_train.py')]:
    assert proc(pid,'cwd').resolve()==OUT and proc(pid,'stat').stat().st_uid==os.getuid()
    assert proc(pid,'cmdline').read_bytes().split(b'\0')[1:]==[script.encode(),b'']
assert proc(idle,'stat').read_text().split()[3]==str(parent)
assert proc(parent,'task/%d/children'%parent).read_text().split()==[str(idle)]
assert held() and proc(parent,'wchan').read_text().strip()=='do_wait'
assert proc(idle,'wchan').read_text().strip()=='do_select'
assert not proc(idle,'task/%d/children'%idle).read_text().strip()
assert time.time()-os.stat(CHECK/'stage.json').st_mtime < 1200
info=dict(utc=now(),old_parent=parent,old_idle_child=idle,new_pid=os.getpid(),
          prior=prev,reason='Retire only the idle 32 GiB scheduling wait after B0_N5. No active workers.',
          required_free_mib=cur['required_free_mib'], measured_peak_gib=cur['measured_peak_gib'])
save(CHECK/'evaluation_handoff.json',info)
record('retire_idle_wait',**{k:v for k,v in info.items() if k!='utc'})
# The old controller exits its own wait handler and releases the controller lock.
os.kill(idle,signal.SIGTERM)
for i in range(3000):
    if not proc(parent,'stat').exists() and not held():
        break
    time.sleep(.02)
assert not held() and read(CHECK/'stage.json')['label']=='STOPPED'
locked(cases)
