"""R21B device qualification on the independent R10F four-suite fixture.

The R21 proof runs the original R17 implementation side by side with a forced
Standard, checks independent static actions, K/V, padded and mixed batches.
Each new package also needs a deterministic device-independent budget proof.
"""
import argparse
import fcntl
import os
import re

import numpy as np
import torch

from evalproto import D, MAP, P, atomic, digest, occupancy, read, require
from model_step0 import stack_gate, fixtures, evidence, portable
from check21 import check
from step0c import INPUT


def budget_ids(spec, q, proposals, gate):
    """Independent CPU FP32 budget recomputation in explicit tie order."""
    fast, std, slow = np.asarray(q, np.float32)
    eta = np.float32(spec['eta'])
    assert np.isfinite(q).all() and np.isfinite(gate).all() and np.isfinite(eta)
    scores = np.column_stack((std, fast + eta, slow - eta))
    assert np.isfinite(scores).all()
    choices = np.asarray([42,39,45])[scores.argmax(axis=1)].tolist()
    ids = [u if b==42 and v>0 else 0 if b==42 else u+20 if b==39 else u+40
           for b,u,v in zip(choices,proposals,gate,strict=True)]
    return choices,ids


def check_proof(data, case, release):
    old = read(D.parent/'R17/checks/anchor.json')['R17']
    prior = read(D.parent/'R21/checks/anchor.json')['data']
    for name in ('B4','B4_pad','B1_0','B1_1','B1_2','B1_3'):
        got = data[name]
        assert got['head'] == old[name]['head'] and got['actual'] == old[name]['actual']
        assert got['features'] == old[name]['feature']
        if case=='R21':
            assert got == prior[name], ('R21 score or path drift',name)
        rows = got['head']['rows']
        proposals = [r['proposal'] for r in rows]
        gate = [r['gate'] for r in rows]
        assert all(1<=u<=20 for u in proposals)
        choices,ids = budget_ids(release,got['scores'],proposals,gate)
        assert choices == got['choices'] and ids == got['adaptive']['ids']
        if case=='R17':
            assert set(choices)=={42} and got['adaptive']==got['actual']
        for b,offset in ((39,20),(45,40)):
            assert got[str(b)]['ids']==[u+offset for u in proposals]
        for b in (39,42,45):
            if set(choices)=={b}:
                expected=got['actual'] if b==42 else got[str(b)]
                assert got['adaptive']==expected
    for name in ('uniform0','uniform1','uniform21','uniform60','padding','mixed'):
        assert data[name]==prior[name],('static path drift',name)


def paths(case,g):
    assert re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*',case)
    base=D/'checks'/case
    return base/'anchor.json',base/f'gpu{g}.json'


def verify(case,g):
    from bundle import spec
    release=spec(case)
    anchor,card=paths(case,g)
    record=read(anchor)
    assert record['case']==case and record['signature']==release['signature']
    assert record['fixture']==digest(INPUT)
    check_proof(record['data'],case,release)
    assert read(card)==dict(status='PASS',case=case,signature=release['signature'],
                            device=P['topology'][g],uuid=MAP[g]['visible'],anchor_sha256=digest(anchor))
    return card


@torch.inference_mode()
def certify(p,stage,g):
    from bundle import spec
    case=p.case
    release=spec(case)
    anchor,card=paths(case,g)
    anchor.parent.mkdir(parents=True,exist_ok=True)
    assert p.timer is None and p.trace_calls and p.force is None and p.active is None and p.override is None
    old=read(D.parent/'R17/plans/deployment.json')
    assert digest(D.parent/'R17/weights/router.pt')==old['router_sha256']=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
    obs=stack_gate(p,g)
    print('Checking',case,stage,g,release['signature'],flush=True)
    data=check(p,obs,False)
    # When the baseline has no optional budget module, generate its fixed-budget proof too.
    if 'scores' not in data['B4']:
        assert case=='R17'
        for name,args,active in fixtures(p,obs):
            p.active=active
            natural=evidence(p,args)
            k=len(args[-1])
            data[name].update(adaptive=portable(natural),choices=p.adaptive,
                              scores=[q.tolist() for q in (p.q39,p.q42,p.q45)])
            for b in (39,45):
                p.override=[b]*k
                data[name][str(b)]=portable(evidence(p,args))
            p.override=p.active=None
    check_proof(data,case,release)
    assert p.override is None and p.force is None and p.active is None
    record=dict(case=case,signature=release['signature'],fixture=digest(INPUT),data=data)
    with (anchor.parent/'anchor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if anchor.exists():
            assert record==read(anchor),('cross-device drift',case,g)
        else:
            atomic(anchor,record)
        atomic(card,dict(status='PASS',case=case,signature=release['signature'],
                         device=P['topology'][g],uuid=MAP[g]['visible'],anchor_sha256=digest(anchor)))
    print('Aligned',case,'GPU',g,'R17 forced 42, static references, original K/V, mixed paths and padding',flush=True)
    return verify(case,g)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case')
    parser.add_argument('--verify',type=int,metavar='GPU')
    args=parser.parse_args()
    if args.verify is not None:
        print(verify(args.case,args.verify))
    else:
        from dynamicb import Dynamic
        g=int(os.environ['R08_GPU'])
        if occupancy(g).get('available_mib',0)<9800:raise SystemExit(75)
        require(g)
        print(certify(Dynamic(args.case),'startup',g))
