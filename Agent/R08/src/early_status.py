"""Read-only queue progress. Project wall time via the longest of 32 fixed slots."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import time
from common import LOG, OUT, SUITES, read
from evaluate import rows, db_path, result_path, directory

def prior_lengths(case, jobs):
    # Only used for timing. Once available, prefer R08 ep10 over historical R06.
    hist = defaultdict(list)
    if case != 'H8_ep10_N5':
        for j in jobs:
            p = result_path('H8_ep10_N5', j)
            if p.exists():
                hist[j['suite'], j['task']] = [(x['steps']+7)//8 for x in read(p)['episodes']]
    old = OUT.parent / 'R06/per_episode_pairing.csv'
    if not hist and old.exists():
        with old.open() as f:
            for r in csv.DictReader(f):
                hist[r['suite'], int(r['task_id'])].append((int(r['B0_N5_steps'])+7)//8)
    return {k:sum(v)/len(v) for k,v in hist.items() if v}

def projection(case, jobs):
    prior = prior_lengths(case, jobs)
    completed, errors, seconds, plans = Counter(), Counter(), Counter(), Counter()
    speeds = defaultdict(list)
    pending = Counter()
    for j in jobs:
        suite, task, gpu, slot = j['suite'], j['task'], j['gpu'], j['slot']
        done, err = rows(db_path(case,j))
        completed[suite] += len(done)
        errors[suite] += len(err)
        nplans = 0
        for i,r in done.items():
            n = (r['steps']+7)//8
            nplans += n
            if i:  # Exclude simulator startup from projected seconds per planning request.
                seconds[gpu] += r['elapsed_sec']
                plans[gpu] += n
                speeds[gpu,slot].append((r['elapsed_sec'],n))
        if len(done) == j['count']:
            continue
        # Account for the partial episode without counting it as a completed trial.
        candidates = list((directory(case,j)/'traces').glob('*.jsonl'))
        partial = 0
        if candidates:
            last = max(candidates,key=lambda p:p.stat().st_mtime_ns)
            if last.stem not in {r['eid'] for r in done.values()}:
                partial = last.read_bytes().count(b'\n')
        weight = 8 if (suite,task) in prior else 0
        mean = (nplans + weight*prior.get((suite,task),0))/max(len(done)+weight,1)
        pending[gpu,slot] += max(0, (j['count']-len(done))*mean-partial)
    print('已完成',sum(completed.values()),'/ 2000', '执行错误',sum(errors.values()))
    print('  '.join(f'{s} {completed[s]}/500' for s in SUITES))
    if len(plans) != 8 or not pending:
        return
    def remaining(key):
        gpu,slot = key
        recent = speeds[key][-6:]
        sec = sum(s for s,n in recent)
        count = sum(n for s,n in recent)
        rate = (sec+60*seconds[gpu]/plans[gpu])/(count+60)
        return pending[key]*rate
    key = max(pending,key=remaining)
    eta = remaining(key)
    if eta > 0:
        target = datetime.fromtimestamp(time.time()+eta,timezone(timedelta(hours=8)))
        print(f'按最慢槽位 GPU {key[0]} 槽 {key[1]} 估计，剩余约 {eta/60:.0f} 分钟，'
              f'本轮预计北京时间 {target:%H:%M} 结束。局长和共享负载可能改变估计。')

def status():
    path = LOG/'early_queue.json'
    if not path.exists():
        print('尚无提前评测记录')
        return
    q = read(path)
    print(q['stage'], ' → '.join(q['order']))
    if q.get('error'):
        print(q['error'])
    for name,row in q['completed'].items():
        print(f"{name} {row['successes']}/2000  {row['successes']/2000:.2%}  {row['wall_s']/60:.1f} 分钟",row['by_suite'])
    case = q.get('current')
    if case and (LOG/f'eval_{case}_times.json').exists():
        timing = read(LOG/f'eval_{case}_times.json')
        elapsed = timing.get('ended',time.time())-timing['started']
        print(case, f'用时 {elapsed/60:.1f} 分钟')
        projection(case, read(OUT/f'plans/{case}.json')['jobs'])

if __name__ == '__main__':
    status()
