"""R14A read-only raw evidence replay, isolated Python process. No files change in R14A."""
from pathlib import Path
import argparse, hashlib, json, sys
D=Path(__file__).resolve().parents[1]
A=D.parent/'R14A_F5'
sys.path.insert(0,str(A/'src'))
import rev_raw as ar
from common import save,read,digest,canonical
assert ar.OUT==A and __debug__

def audit(case):
    assert case in ('F36','L30','F150')
    h=A/f'checks/rev_raw_{case}.json'
    signed=read(A/'checks/rev_stats.json')
    assert signed['status']=='PASS' and signed['sources'][case]==digest(h)
    assert all(digest(A/'src'/k)==v for k,v in signed['code'].items())
    payload_path=D/f'cache/review/archive_{case}.json'
    source_cache=A/f'cache/review/{case}.json'
    def readonly(path,obj):
        # Intercept both sinks before the read-only verification function runs.
        if path==source_cache:
            save(payload_path,obj)
            assert digest(payload_path)==read(h)['cache_sha256']
        elif path==h:
            assert canonical(obj)==canonical(read(h))
        else:
            raise ValueError(path)
    ar.save=readonly
    data=ar.audit_case(case,fresh=True)
    rows=data['rows']
    assert len(rows)==2000 and len(data['devices'])==500
    folders=(ar.CASE,ar.F/'recordings'/ar.H) if case=='F150' else (A/'results'/case,A/'recordings'/case)
    spec=read(folders[0]/'spec.json')
    proof=dict(status='PASS',case=case,episodes=len(rows),waves=len(data['devices']),success=sum(x['success'] for x in rows),
               long_success=sum(x['success'] for x in rows if x['suite']=='libero_10'),raw_dir=str(folders[1]),
               run_dir=str(folders[0]),sources=read(h)['sources'],archive_audit=digest(h),audit_sha256=digest(__file__),
               cache_sha256=digest(payload_path),spec=spec,pending='R14B replay')
    save(D/f'checks/rev_archive_{case}.json',proof)
    print(case,proof['episodes'],proof['success'],proof['long_success'])
if __name__=='__main__':
    for c in sys.argv[1:]: audit(c)
