"""Additional, per-device proof of native BF16 weight residency, without prompt memoization."""
from base19 import *
from functools import lru_cache
def receipt(d,u):
    return A/'checks'/d/'resident_v1'/(u+'.json')
def binding(d,u):
    folder=A/'checks'/d
    return dict(domain=d,uuid=u,script=sha(A/'src/resident19.py'),entry=sha(A/'src/request19.py'),
        loader=sha(R13/'src/policy13.py'),gate=sha(folder/'gates'/(u+'.json')),
        request_gate=sha(folder/'request_gates'/(u+'.json')),placement='BF16 weights on device, fresh T5 per request')
@lru_cache(None)
def approved(d,u):
    f=receipt(d,u)
    data=signed(f)
    check(data['binding']==binding(d,u) and data['status']=='PASS','placement provenance')
    g=read(A/'checks'/d/'gates'/(u+'.json'))
    check(g['status']=='PASS' and data['input_replay']=={x['id']:sig(x['test']) for x in g['tests']},'placement vs native')
    check(data['t5_bytes']>10*1024**3 and data['memo'] is False,'placement validation')
    check(len(data['staged_s'])==len(data['resident_s'])==4 and all(x>0 for x in data['staged_s']+data['resident_s']),'placement samples')
    return dict(placement='resident_v1',placement_src=data['binding']['script'],resident_gate=sha(f))
def check_row(x):
    plans=x['plans'];fields=('placement','placement_src','resident_gate')
    if all('remote_text' in q for q in plans):
        check(not any(any(k in q for k in fields) for q in plans),'mixed weight placement')
        return 'shared_resident'
    check(all('placement' in q for q in plans),'unsupported text placement')
    verified=approved(x['domain'],x['hardware']['uuid'])
    check(all(all(q.get(k)==v for k,v in verified.items()) for q in plans),'weight placement record')
    return 'resident_v1'
