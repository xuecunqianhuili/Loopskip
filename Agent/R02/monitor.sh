#!/bin/bash
cd "$(dirname "$0")"
TZ=Asia/Shanghai date
python - <<'PY'
import json,time,os
from progress import report,D,R,load
a=report()
state=load(R/'status.json')
print('CPU',round(os.getloadavg()[0],2),'controller',state['updated'],state['phase'],'windows',[(g,len(list((D/g).glob('*.npz')))*4) for g in ['train','dev','test']])
print('jobs',[(k,r['status']) for k,r in state['jobs'].items() if r['status']!='ok'])
print('offline',a['offline'],'A/G6, triples, additional per service, additional both',a['unique_A_G6'],a['unique_triples'],a['estimated_additional_triples'],a['estimated_both_services_additional'],'alerts',a['alerts'])
for name,z in a['bench'].items():
 if z['errors'] or z['missing'] or name==max(a['bench'],key=lambda k:(D/'bench'/k/'plan.json').stat().st_mtime):
    print(name,str(z))
    for p in sorted((D/'logs').glob(name+'-*.log'))[-1:]:
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-500));print(f.read().decode(errors='replace').strip().splitlines()[-1][:162] if p.stat().st_size else 'loading')
PY
