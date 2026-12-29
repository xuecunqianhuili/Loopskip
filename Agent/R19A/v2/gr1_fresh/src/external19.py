"""Admission guard for external jobs that disappear briefly while changing scenes."""
from base19 import *
PATH=A/'control/external_peaks.json'
def used(d):
    return sum(int(x['memory'].split()[0]) for x in d['jobs'] if x['owner']=='external')

def update(gpus):
    t=time.time()
    prev=maybe(PATH)
    # Preserve brief external allocations even when a client disappears
    # between regular samples.
    if t-prev.get('time',0)<20 and all(used(d)<=prev.get('peaks',{}).get(d['uuid'],0)+512 for d in gpus):return
    samples=[r for r in prev.get('samples',[]) if t-r['time']<=540]
    samples.append(dict(time=t,used={d['uuid']:used(d) for d in gpus}))
    peak={d['uuid']:max(q['used'][d['uuid']] for q in samples) for d in gpus}
    write(PATH,dict(time=t,peaks=peak,samples=samples))

def reserve(d):
    # External jobs on 0 and 1 returned after 6m50s and 4m20s. Do not count
    # their temporarily released memory twice when admitting another service.
    p=maybe(PATH)
    if time.time()-p.get('time',0)>540:return 0
    gap=p.get('peaks',{}).get(d['uuid'],0)-used(d)
    return gap if gap>4096 else 0
