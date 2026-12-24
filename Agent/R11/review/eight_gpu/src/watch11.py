"""Read-only monitor. Wake on milestones and on stalled or failed workers."""
from common import *
import time,datetime,fcntl
def read_optional(p):
    return read(p) if p.is_file() else {}
def observe():
    live=read_optional(LOG/'eval_live.json')
    status=read_optional(OUT/'STATUS.json')
    tr=read_optional(LOG/'train_live.json')
    label=[status.get('stage'),live.get('case'),live.get('stage'),live.get('waiting_gpus'),live.get('completed_waves',0)//100]
    if 'TRAIN' in str(label[0]):label.extend([tr.get('mode'),tr.get('step',0)//500])
    return label,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),beijing=status.get('beijing'),stage=status.get('stage'),case=live.get('case'),phase=live.get('stage'),waiting=live.get('waiting_gpus'),waves=live.get('completed_waves'),steps=live.get('valid_steps'),eta=None if live.get('waiting_gpus') else live.get('eta_s'),training=tr.get('step'),checkpoint=tr.get('checkpoint'),group_counts=status.get('completed_groups'))
def busy():
    with (OUT/'runtime/master.lock').open() as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
label,record=observe()
for i in range(int(sys.argv[1])):
    if not busy() or label[0] in ('NEEDS_REVIEW','COMPLETE') or time.time()-(OUT/'STATUS.json').stat().st_mtime>1220:break
    time.sleep(10)
    current,record=observe()
    if current!=label:break
print(json.dumps(record),flush=True)
