"""One-time handover before the first formal update. Never touches prior rounds."""
import subprocess,signal,time
from common import *
from devices import now
from progress08 import update
from dispatch08 import gate
d=read(LOG/'gc_switch.json')
pid=d['paused_controller']
def owned():
    p=Path('/proc')/str(pid)
    assert p.joinpath('cwd').resolve()==OUT and b'src/pipeline08.py' in p.joinpath('cmdline').read_bytes()
    assert p.stat().st_uid==os.getuid()
    return p
p=owned()
child=p/'task'/str(pid)/'children'
def busy():
    for child_id in child.read_text().split():
        f=Path('/proc')/child_id/'stat'
        if f.exists() and f.read_text().split()[2] not in ('Z','X'): return True
    return False
while busy(): time.sleep(5)
d['ruler_end']=now()
assert read(C/'deterministic_ruler.json')['status']=='PASS'
assert not (OUT/'train_metrics.csv').exists()
save(LOG/'pipeline.json',dict(stage='gate1_gradient_checkpointing',utc=now(),controller=pid))
update()
print('starting new gate',now(),flush=True)
gate()
before=read(C/'no_recompute/checkpoint_gate.json')['dry']
after=read(C/'checkpoint_gate.json')['dry']
d['new_gate_end']=now()
d['peak_reduction_gib']=before['peak_alloc_gib']-after['peak_alloc_gib']
d['change_step_seconds']=after['sec_step']-before['sec_step']
assert after['config']['use_gradient_checkpointing']
save(LOG/'gc_switch.json',d)
update()
owned()
os.kill(pid,signal.SIGCONT)
print('formal controller released',d)
