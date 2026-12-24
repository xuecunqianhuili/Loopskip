from base12 import *
from shards12 import records
from independent12 import verify
from statistics12 import sensitivity,stats
import numpy as np
def run(spec,routes):
    files=[p for p in records(spec['version']) if p.name.startswith('dev-')]
    report=verify(spec,routes,False,files)
    assert report['counts']==dict(dev=3372,audit42=3372)
    result={}
    for r in routes[1:]:
        v=[]
        for p in files:
            m=read(p)
            a,b=[unpack(OUT/m['files'][t+'y'+r]['path']) for t in ('','audit_')]
            assert np.array_equal(a['key'],b['key'])
            v.append((a['key'],a['y'],b['y']))
        k,y,z=map(np.concatenate,zip(*v))
        result[r]=dict(main=stats(y),audit=sensitivity(k,y,z),audit42=stats(z))
    print(result)
    save(OUT/'checks'/spec['version']/f'dev-{routes}.json',dict(independent=report,diagnostics=result))
if __name__=='__main__':
    st=read('STATUS.json')
    run(read(OUT/'plans'/st['current_version']/'manifest.json'),st['routes'])
