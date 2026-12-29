"""Immutable case summaries. No policy-dependent test information is loaded here."""
from pathlib import Path
from evalproto import D,canonical,digest,read
import math,re
R17=D.parent/'R17'
R21=D.parent/'R21'
BASE='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
def spec(case):
    assert re.fullmatch('[A-Za-z0-9_-]+',case)
    assert digest(R17/'weights/router.pt')==BASE
    if case in ('R17','R21'):
        root=R17 if case=='R17' else R21
        x=read(root/'plans/deployment.json')
        assert x['router_sha256']==digest(root/'weights/router.pt')
        return dict(signature=x['signature'],router_sha256=x['router_sha256'],name=case,
            eta=float(x.get('eta',0)),counts=x.get('counts',[0,10000,0]),source={},
            path=str(root/'weights/router.pt'))
    if case in ('Adaptive','Shuffle'):
        x=read(D/'plans/deployment.json')
    else:x=read(D/f'weights/{case}.json')
    assert canonical({k:v for k,v in x.items() if k!='signature'})==x['signature']
    assert x['parent']==BASE and x['protocol']==read('plans/protocol.json')['signature']
    assert math.isfinite(x['eta']) and sum(x['counts'])==10000
    assert digest(D/x['path'])==x['router_sha256']
    for path,v in x['source'].items():
        if path.endswith(('.py','.sh')):assert digest(D/path)==v,path
    return x
