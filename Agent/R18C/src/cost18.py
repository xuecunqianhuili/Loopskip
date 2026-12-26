"""Report active worker times from scheduler records, apart from per-episode timings."""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys,math
from evalproto import digest,atomic,read,make
def log(p):return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
def compute():
    job=log('logs/jobs.jsonl'); phases=log('logs/stages.jsonl')
    starts={};intervals=defaultdict(list);events=[]
    for row in job:
        if row.get('gpu') is None:continue
        k=(row['pid'],row['log'])
        if 'argv' in row:
            starts[k]=row;continue
        a=starts.pop(k);name=row['job'].split('_gpu')[0];b=row['unix']
        assert row['gpu']==a['gpu'] and a['unix']<b
        intervals[name].append((a['unix'],b,a['gpu']))
        events.append(dict(job=name,log=row['log'],pid=row['pid'],gpu=row['gpu'],uuid=a['uuid'],rc=row['rc'],start=a['unix'],end=b))
    # An unexpected supervisor-level stop can leave a start without a closing receipt.
    # Never charge downtime or invent a worker end time.
    stages={}
    for stage in ('step0','repeatA','repeatB','formal','latency'):
        sessions=[]
        if stage in ('repeatA','repeatB','formal'):
            for p in sorted(Path('logs/R18C',stage).glob('*/session.json')):
                rec=read(p);assert rec['signature']==make()
                sessions.append(dict(start=rec['start'],last=rec['last'],net_s=rec['net_s'],wait_s=rec['wait_s'],ref=str(p),sha256=digest(p)))
        seq=intervals[stage]
        assert seq or sessions
        start=min([r[0] for r in seq]+[r['start'] for r in sessions])
        end=max([r[1] for r in seq]+[r['last'] for r in sessions])
        stages[stage]=dict(start=start,end=end,wall_s=end-start,worker_card_h=sum(b-a for a,b,g in seq)/3600,
            worker_jobs=len(seq),cards=sorted(set(g for a,b,g in seq)),sessions=sessions,
            wait_s=sum(r['wait_s'] for r in sessions),net_s=sum(r['net_s'] for r in sessions))
    real=read('checks/waves_audit.json')
    assert real['episodes']==2000 and real['waves']==500 and real['status']=='PASS'
    recorded=defaultdict(list)
    for n,h in real['per_wave_sha256'].items():
        p=Path('recordings',n);assert digest(p)==h
        x=read(p);recorded[x['execution']['physical']['uuid']].append((x['wave_s'],x['peak_GiB'],x['reserved_GiB'],x['memory_free_MiB']))
    devices={k:dict(waves=len(v),wave_seconds=math.fsum(t[0] for t in v),peak_GiB=max(t[1] for t in v),reserved_GiB=max(t[2] for t in v),low_free_MiB=min(t[3] for t in v)) for k,v in recorded.items()}
    assert sum(t['waves'] for t in devices.values())==500
    s=stages['formal']; wall=s['wall_s']
    admission=min(x['unix'] for x in phases if x['stage']=='EVAL_2000')
    finished=min(x['unix'] for x in phases if x['stage']=='B1')
    start_verify=min(x['unix'] for x in phases if x['stage']=='VERIFY')
    assert admission<=s['start']<s['end']<=finished<=start_verify
    return dict(status='PASS',stages=stages,workers=events,no_end_receipt=list(starts.values()),devices=devices,
            eval_wall_s=wall,eval_worker_h=s['worker_card_h'],eval_wait_s=s['wait_s'],eval_episodes_per_h=7200000/wall,
            eval_wave_span_s=real['elapsed_s'],eval_wave_card_h=math.fsum(z['wave_seconds'] for z in devices.values())/3600,
            b1_tail_s=start_verify-finished,protocol='B4 wall: first formal scheduler session to last worker drain. Card hours include loading and per-device checks. B1 and cold checks separate.')
def main(ro):
    p=Path('results/resources.json');d=compute()
    if ro or p.exists():assert read(p)==d
    else:atomic(p,d)
    print('resource accounting PASS',d['eval_wall_s'],d['eval_worker_h'])
if __name__=='__main__':main('--verify' in sys.argv)
