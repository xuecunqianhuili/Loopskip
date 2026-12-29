"""Lease from the sustained free-memory lower bound over recent scans."""
import time,json
from pathlib import Path
from collections import deque
import pipeline as c

def runnable(dev,counts,idle):
    t=time.time()
    # R17 drops private EGL buffers momentarily when changing tasks.
    # Measured high-water marks include resident policy plus four EGL clients.
    # Other users can release and reacquire ~6.2 GiB between workload phases.
    with open('logs/capacity.jsonl','rb') as f:
        f.seek(max(0,Path(f.name).stat().st_size-65536))
        recent=[json.loads(line)['devices'] for line in deque(f,maxlen=10)]
    avail=[g for g,d in dev.items() if d['free']>=12800 and d['temp']<82 and g not in c.quarantine and c.cooling.get(g,0)<=t]
    fresh=[g for g in avail if not counts[g]]
    def stable(g):
        return (len(recent)>=5 and min(x.get(str(g),{}).get('free',0) for x in recent[-5:])>=15600
                and dev[g]['free']>=17600)
    spare=[g for g in avail if counts[g] and stable(g) and all(p.unit!='loading' and t-p.t0>90 for p in list(c.procs.values()) if p.card==g)]
    key=lambda g:(counts[g],-dev[g]['free'],dev[g]['util'])
    return sorted(fresh,key=key)+sorted(spare,key=key)[:max(0,int((idle-1.5*len(fresh)-1)/2.0))]
