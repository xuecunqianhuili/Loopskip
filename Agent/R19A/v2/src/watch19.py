"""Read-only foreground status watch for this session. No scheduler or lease operations."""
import json,time,sys,os
from pathlib import Path
from datetime import datetime
A=Path(__file__).resolve().parents[1]
def status():
    s=json.loads((A/'STATUS.json').read_text())
    age=time.time()-datetime.fromisoformat(s['heartbeat']).timestamp()
    issues=[p.name for p in (A/'control/blocked').glob('*.json')]
    if not (A/'DONE.json').exists():
        if age>210:issues.append('stale status')
        try:
            cmd=(Path('/proc')/str(s['pid'])/'cmdline').read_bytes()
            if b'src/supervisor.py' not in cmd:issues.append('controller mismatch')
        except OSError:issues.append('controller absent')
    if any(t in s['gpu_uuids'] and t not in s.get('shared_with_B',[]) for t in s.get('peer_gpu_uuids',[])):issues.append('overlap reported, check live leases')
    devices=[(x['job']['domain'],x['job']['stage'],x['device']['id'],x['job'].get('case'),x.get('worker_pid')) for x in s['jobs']]
    totals={d:[v[c]['done'] for c in ('P42','BS2-42','F60','U36')] for d,v in s['progress'].items()}
    brief=dict(time=s['heartbeat'],age=round(age),issues=issues,stalls={d:round(t/60,1) for d,t in s.get('stalled_domains',{}).items()},
               n=totals,pairs={d:v['paired_BS2']['P42'] for d,v in s['resources'].items()},
               rate_h={d:round(v['episodes_h'] or 0,1) for d,v in s['resources'].items()},jobs=devices,
               B1=s['latency'],complete=(A/'DONE.json').is_file())
    brief['environments']={d:r.get('active_environments') for d,r in s['resources'].items()}
    brief['shared_with_B']=len(s.get('shared_with_B',[]))
    brief['free_mib']=[g['free_mib'] for g in s['devices']]
    if issues or s.get('stalled_domains'):brief.update(alert=s['blockers'],free=[x['free_mib'] for x in s['devices']])
    return brief
def watch(timeout,goal):
    until=time.monotonic()+timeout
    first=status()
    while True:
        r=status()
        if (r['issues'] or r['stalls'] or r['complete'] or r['B1']!=first['B1']
            or time.monotonic()>=until or
            any(a==0 and b>0 for d in r['n'] for a,b in zip(first['n'][d],r['n'][d]))):break
        time.sleep(max(0,min(12,until-time.monotonic())))
    print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':watch(int(sys.argv[1]) if len(sys.argv)>1 else 0,int(sys.argv[2]) if len(sys.argv)>2 else 201)
