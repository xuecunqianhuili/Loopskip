"""Report rates and real cards without presenting partial performance as a score."""
from common13 import *
import collections
require(BENCH=='robocasa_gr1','GR1 only')
ids=read(R/'pair_next.json')['signatures']
out={'time':stamp(),'jobs':{},'monitor':read(R/'pair.json')['stage'],'E_precheck':maybe(R/'prestage_E.json')}
now=time.time()
for k,sid in ids.items():
    record=maybe(R/('eval.json' if k=='F' else 'baseline.json'),{})
    paths=sorted((D/'results'/sid/'C').glob('*.json'),key=lambda p:p.stat().st_mtime)
    gpu=collections.Counter(str(x['uuid']) for x in record.get('services',{}).values() if x['kind']=='full')
    if k=='E' and not record:
        parallel=maybe(R/'parallel_E.json',{})
        if parallel.get('sig')==sid:
            record=parallel
            if record.get('stage')=='SCORED':
                gpu[record['device']['uuid']]=1
    rate={}
    for minutes in (3,10,30):
        period=60*minutes
        if paths and now-paths[0].stat().st_mtime>=period:
            count=sum(now-path.stat().st_mtime<=period for path in paths)
            rate[str(minutes)]=dict(count=count,episodes_per_hour=round(count*3600/period,1))
    out['jobs'][k]=dict(committed_files=len(paths),verified_online=read(R/'pair.json')['counts'][k],stage=record.get('stage','QUEUED'),
                        workers_by_uuid=dict(gpu),recent_minutes=rate)
print(canonical(out))
