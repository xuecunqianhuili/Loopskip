"""Read-only monitor. Wake on milestones and on stalled or failed workers."""
from common import *
import time,datetime,fcntl
def read_optional(p):
    return read(p) if p.is_file() else {}
def observe():
    live=read_optional(LOG/'eval_live.json')
    status=read_optional(OUT/'STATUS.json')
    tr=read_optional(LOG/'train_live.json')
    label=[status.get('stage'),live.get('case'),live.get('stage'),live.get('waiting_gpus'),live.get('completed_waves',0)//250]
    if 'TRAIN' in str(label[0]):label.extend([tr.get('mode'),tr.get('step',0)//500])
    faults=[]
    if live.get('case') and live.get('stage')=='formal':
        for file in sorted((LOG/'eval'/live['case']/'formal').glob('*/execution.json')):
            r=read(file)
            for g,rc in r.get('exit_codes',{}).items():
                if rc not in (0,None):faults.append([r['attempt'],g,rc])
    extra=read_optional(LOG/'released_live.json') if live.get('case')=='C3_A42' else {}
    if extra:
        label.append((extra['waiting_workers'],extra['completed_waves']//220,extra['completed_waves']==437))
        for file in sorted((LOG/'eval/C3_B42/formal').glob('*/execution.json')):
            rec=read(file)
            faults.extend([[rec['attempt'],g,rc] for g,rc in rec.get('exit_codes',{}).items() if rc not in (0,None)])
    label.append(faults)
    return label,dict(faults=faults,overlap=extra,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),beijing=status.get('beijing'),stage=status.get('stage'),case=live.get('case'),phase=live.get('stage'),waiting=live.get('waiting_gpus'),waves=live.get('completed_waves'),steps=live.get('valid_steps'),eta=None if live.get('waiting_gpus') else live.get('eta_s'),training=tr.get('step'),checkpoint=tr.get('checkpoint'),group_counts=status.get('completed_groups'))
def busy():
    with (OUT/'runtime/master.lock').open() as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
label,record=observe()
def unseen(data):
    if not data['faults']:return False
    p=OUT/'runtime'/('alarm_'+data['case']+'.json')
    if p.exists() and read(p)==data['faults']:return False
    save(p,data['faults'])
    return True
alarm=unseen(record)
for i in range(int(sys.argv[1])):
    if alarm or not busy() or label[0] in ('NEEDS_REVIEW','COMPLETE') or time.time()-(OUT/'STATUS.json').stat().st_mtime>1220:break
    time.sleep(10)
    current,record=observe()
    if unseen(record) or current!=label:break
if record.get('phase')=='formal':
    from forecast11 import estimate
    eta=estimate()
    record['projected_finish']=eta.get('forecast_bjt')
    record['workers']=[w['done'] for w in eta.get('details',[])]
print(json.dumps(record),flush=True)
