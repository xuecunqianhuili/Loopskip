"""Independent watchdog. Frequent startup observations, half-hourly summaries, 10s process liveness."""
from common import *
import time,csv,math,statistics,datetime,traceback,fcntl
from devices import snapshot,now
from evaluate import rows,db_path

def summarize(s):
    record=dict(utc=now(),stage=s['stage'],elapsed=time.time()-s['time'],alerts=[])
    if s['stage'] in ('DRY','TRAIN'):
        stage=s['model']; record['model']=stage
        if s['stage']=='TRAIN':
            p=OUT/f'train_metrics_{stage.lower()}.csv'
        else:
            p=sorted((OUT/'training').glob('dry_'+stage+'*/metrics.csv'))
            p=p[-1] if p else None
        if p and p.exists():
            values=list(csv.DictReader(p.open()))
            if values:
                q=values[-1]
                key='loss_fm' if stage=='P1' else 'loss_k2'
                age=time.time()-p.stat().st_mtime
                t=values[max(0,len(values)-31)]
                window=values[-30:]
                if len(values)<=31: t=values[0]
                speed=float(q['sec_step'])
                if int(q['step'])>int(t['step']): speed=(float(q['seconds'])-float(t['seconds']))/(int(q['step'])-int(t['step']))
                metrics={k:float(q[k]) for k in [key,'lr','grad_norm','peak_alloc_gib','min_free_gib','delta2_batch','beta2_mean','beta2_std','norm_loop_lora','norm_B_re','norm_e2'] if k in q}
                losses=[float(x[key]) for x in window]
                assert all(math.isfinite(v) for v in losses+list(metrics.values()))
                eta=speed*(STEPS-int(q['step']))
                record.update(step=int(q['step']),age_s=age,metrics=metrics,sec_step=speed,eta_s=eta,
                    eta_BJT=datetime.datetime.fromtimestamp(time.time()+eta,datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                    loss_min=min(losses),loss_max=max(losses),loss_mean=statistics.mean(losses),
                    prev_mean=statistics.mean(float(x[key]) for x in values[-60:-30]) if len(values)>30 else None)
                if stage=='P1':
                    probe=next((x for x in reversed(values) if x['divergence']),None)
                    if probe: record['divergence']=json.loads(probe['divergence'])
                if age>240: record['alerts'].append('stale metrics')
                if record.get('prev_mean') and record['loss_mean']>3*record['prev_mean']: record['alerts'].append('loss increase')
    if s['stage']=='EVAL':
        case=s['case']
        plan=OUT/f'plans/{case}.json'
        if plan.exists():
            n=w=fail=0
            for j in read(plan)['jobs']:
                done,err=rows(db_path(case,j))
                n+=len(done)
                w+=sum(v['status']=='success' for v in done.values())
                fail+=len(err)
            record.update(case=case,finished=n,successes=w,errors=fail)
            if fail: record['alerts'].append('infrastructure errors')
    cards=snapshot()['devices']
    record['gpu']=[{k:r.get(k) for k in ['id','available_mib','util_percent','pids','error']} for r in cards]
    if any(c.get('available_mib',0)<4096 for c in cards): record['alerts'].append('GPU free < 4GiB or NVML error')
    return record

def watch():
    last=None; start=None; due=0
    while True:
        if not (LOG/'state.json').exists(): time.sleep(3);continue
        s=read(LOG/'state.json')
        if last!=s['time']:
            last=s['time']; due=0;start=None
        alive=Path(f"/proc/{s['pid']}").exists()
        if time.time()>=due or not alive:
            record=summarize(s)
            if not alive and s['stage']!='COMPLETE':record['alerts'].append('controller exited')
            if record.get('step') and start is None: start=time.time()
            with (LOG/'health.jsonl').open('a') as f:print(json.dumps(record),file=f)
            save(LOG/'last_health.json',record)
            print(now(),s['stage'],record.get('step'),record.get('eta_BJT'),record['alerts'],flush=True)
            if s['stage'] in ('BLOCKED','COMPLETE') or not alive: break
            delay=1800
            if s['stage']=='TRAIN' and (not start or time.time()-start<1800): delay=60 if start else 15
            if s['stage'] in ('DRY','EVAL') or record['alerts']:delay=60
            due=time.time()+delay
        time.sleep(min(10,max(0.1,due-time.time())))
if __name__=='__main__':
    with (LOG/'watch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                watch()
                break
            except Exception:
                traceback.print_exc()
                time.sleep(15)

