"""Read-only incremental unique-key review. Logs stay under the R22 root."""
from common22 import *
import statistics
from collections import Counter
from report22 import utc

def inspect():
    import journal22
    snapshot=read('STATUS.json')
    queue=journal22.index()
    now=time.time()
    last=get('state/last_review.json')
    prior=last.get('keys',{})
    records={}
    for mode in ('F','S'):
        for p in (D/'collection'/mode).glob('*.json'):
            state=p.stat()
            stamp=[state.st_ino,state.st_size,state.st_mtime_ns]
            k=mode+'/'+p.stem
            if k in prior:check(prior[k]==stamp,'replaced receipt '+k)
            else:journal22.validate(queue[p.stem],mode)
            records[k]=stamp
    check(set(prior)<=set(records) and len(records)<=snapshot['real_target'],'lost key')
    new=sorted(set(records)-set(prior))
    elapsed=now-last.get('time',now-1200)
    rate=3600*len(new)/elapsed
    estimate=utc(now+(snapshot['real_target']-len(records))*3600/rate) if rate>0 else None
    timing=[]
    for v in snapshot['jobs'].values():
        if v['kind']!='text':continue
        with open(v['log'],'rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-65536))
            for line in f:
                if line.startswith(b'T5 ') and len(line.split())>=7:timing.append(int(line.split()[4])*1.e-9)
    median=statistics.median(timing[-120:]) if timing else None
    why=snapshot['message']
    if median and median>.4:why+=' 分层 T5 编码耗时较长。'
    if snapshot['idle_cores']<1:why+=' CPU 可用核心不足。'
    if max(snapshot['headroom'].values())<2600:why+=' 当前预留后不足新增一个环境。'
    rec=dict(time_utc=utc(),stage=snapshot['stage'],collection=ident(),verified=len(records),delta=len(new),
             new_counts=dict(Counter(k.split('/')[0] for k in new)),unique_key_digest=sig(sorted(records)),
             per_hour=rate,interval_s=elapsed,bottleneck=why,eta_utc=estimate,
             recent_text_median_s=median,control=snapshot['control'],jobs=snapshot['jobs'],
             active_lanes=snapshot['active_lanes'],admitted=snapshot['render_devices'])
    log('logs/independent_reviews.jsonl',review=rec)
    put('state/last_review.json',dict(keys=records,time=now))
    print(canon(rec),flush=True)
    return snapshot['ready_for_eval'] or snapshot['stage']=='paused' or snapshot['formal']

if __name__=='__main__':
    with lock('review') as ok:
        if not ok:sys.exit()
        while True:
            if sys.argv[1:]!=['--follow']:
                inspect()
                break
            deadline=get('state/last_review.json').get('time',1798429896)+1200
            time.sleep(max(0,deadline-time.time()))
            if inspect():break
