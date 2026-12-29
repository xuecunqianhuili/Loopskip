"""Read-only foreground monitoring for Agent A. The supervisor alone schedules work."""
import sys,time,json,os,datetime
from pathlib import Path
A=Path(__file__).resolve().parents[1]
C=A/'control'
G='robocasa_gr1'
def read(p):
    return json.loads(p.read_bytes())
def change():
    return tuple(sorted(x.name for d in ('incidents','blocked') for x in (C/d).glob('*.json')))
def count(p):
    return sum(len(x['job']['items']) for x in p['jobs'] if x.get('campaign')=='gr1_fresh' and x['job']['stage']=='score')
def workers(p):
    return sorted(x.get('worker_pid',0) or 0 for x in p['jobs'] if x.get('campaign')=='gr1_fresh')
def status():
    s=read(A/'STATUS.json')
    age=time.time()-datetime.datetime.fromisoformat(s['heartbeat']).timestamp()
    events=[]
    if (A/'DONE.json').is_file():events+=['DONE']
    if age>160:events+=['stale']
    try:
        if b'src/supervisor.py' not in Path('/proc',str(s['pid']),'cmdline').read_bytes():events+=['PID changed']
    except OSError:events+=['supervisor missing']
    if list((C/'blocked').glob('*.json')):events+=['review']
    if s.get('stalled_domains'):events+=['stalled']
    if s['remaining']==0:events+=['closures complete']
    if any(d['free_mib']<2150 and any(p['owner']=='R19A' for p in d['jobs']) for d in s['devices']):events+=['memory pressure']
    return s,events
def poll(until):
    start=time.monotonic()
    first,issues=status()
    prior=change()
    before={k:x['done'] for k,x in first['progress'][G].items()}
    s=first
    last=s['new']
    updated=time.time()
    while not issues and time.monotonic()-start<until:
        time.sleep(min(12,max(.01,until-time.monotonic()+start)))
        s,issues=status()
        if change()!=prior:issues+=['incident']
        if s['new']>last:
            updated=time.time()
            last=s['new']
        if updated<time.time()-360 and s['remaining']>0:issues+=['no commits 6 min']
        if count(s)!=count(first):issues+=['assigned concurrency changed']
        if workers(s)!=workers(first):issues+=['service transition']
        if s.get('packing',{}).get('stage','observe')!=first.get('packing',{}).get('stage','observe'):issues+=['packing transition']
        if s.get('packing',{}).get('steady') and not first.get('packing',{}).get('steady'):issues+=['expanded lanes committed']
        if s.get('latency')!=first.get('latency'):issues+=['timing changed']
        if any(r['done']==1200 and before[k]<1200 for k,r in s['progress'][G].items()):issues+=['path complete']
        if s.get('adaptive',{}).get('addition') is None and first.get('adaptive',{}).get('addition') is not None:issues+=['expansion decision']
    q=s['resources'][G];m=s.get('adaptive',{})
    print(json.dumps(dict(time=s['heartbeat'],cause=issues or ['scheduled'],paths={k:r['done'] for k,r in s['progress'][G].items()},pairs=q['paired_BS2'],new=s['new'],left=s['remaining'],
        n=q.get('active_environments'),assigned=count(s),last20=s['recent_20m']['commits'],per_hour=s['recent_20m']['episodes_h'],eta=s['last_20m_eta_h'],cpu=m.get('host',{}).get('busy'),busy=m.get('encoding_busy'),
        gpu={i:[d['lanes'],d['free_mib'],d['head']] for i,d in m.get('devices',{}).items()},notes=m.get('extra_hold',[]),
        peer=m.get('peer'),incidents=change()[-3:]),ensure_ascii=False))
if __name__=='__main__':poll(float(sys.argv[1]) if len(sys.argv)>1 else 0)
