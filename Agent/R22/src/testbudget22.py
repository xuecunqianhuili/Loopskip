"""CPU checks. Default tests are synthetic. --anchors reads only verified R20 features and proposals."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np
import torch

from budget22 import (BUDGETS, REFERENCE_SHA, ROOT, SIZE, allocation, apply_heads, decide, deck, digest, encode,
                      signature)
from fit22 import (FLOOR, REFERENCE, calibrate, dev_report, heads, predict, sealed, solve)


def reference():
    source = Path(REFERENCE).read_bytes()
    assert digest(source) == REFERENCE_SHA
    ref = json.loads(source)
    namespace = dict(np=np, torch=torch, sha256=hashlib.sha256, json=json, combinations=combinations,
                     canonical=signature, Counter=Counter, math=math, **ref['constants'])
    # Only the pinned, inspected pure excerpts in R22 are executed. The R21 workspace is never imported.
    for k, text in ref['pure'].items():
        exec(compile(text, REFERENCE+'#'+k, 'exec'), namespace)
    return namespace


def tests():
    assert __debug__ and Path.cwd() == ROOT and torch.get_num_threads() == 1
    from model22 import PATHS, select, slots
    ref = reference()
    assert ref['PATHS'] == PATHS
    assert ref['LOGICAL21'] == [slots(i) for i in range(61)]
    for u in range(1,21):
        for g in (-1., -0., 0., 1e-40, 1.):
            for tier in BUDGETS:
                expect = {39:20+u,42:u if g>0 else 0,45:40+u}[tier]
                assert select('Adaptive',u,g,tier) == expect
                for adaptive in BUDGETS:
                    assert select(('Shuffle',tier),u,g,adaptive) == expect
    rng = np.random.default_rng(21042)
    zero = np.zeros(5,np.float32)
    q39, q45 = zero.copy(), zero.copy()
    q39[1:4], q45[1:4] = [1,1,2], [1,2,1]
    g = np.array([-1,0,-1,2,1], np.float32)
    inputs = (*map(torch.from_numpy,(q39,g,q45)),0.)
    assert decide(*inputs)[1].tolist() == ref['decide'](*inputs)[1].tolist() == [42,39,45,42,42]
    for bad in (np.nan, -np.inf, np.inf):
        for i in range(4):
            vals = [torch.zeros(1) for _ in range(3)] + [0.]
            if i == 3:
                vals[i] = bad
            else:
                vals[i][0] = bad
            try:
                decide(*vals)
            except ValueError:
                continue
            raise AssertionError('accepted nonfinite score')
    cal = calibrate(zero,zero,zero,np.full(5,20))
    assert cal['eta'] == 0. and cal['dev_constant'] and cal['counts'] == [0,10000,0]
    unit = np.nextafter(np.float32(0),np.float32(1))
    grid = np.arange(-100,101,dtype=np.float32) * unit
    for _ in range(100):
        q = rng.integers(-40,41,(3,25)).astype(np.float32) * unit
        q[1] = np.maximum(q[1],0)
        plans = rng.integers(1,21,25)
        scores = np.stack([q[1] + np.zeros((len(grid),1),np.float32),q[0]+grid[:,None],q[2]-grid[:,None]],axis=-1)
        net = np.array([0,-1,1])[scores.argmax(axis=-1)] @ plans
        cal = calibrate(*q,plans)
        assert cal == ref['calibrate'](*q,plans)
        assert min(zip(abs(net),abs(grid),grid))[2] == cal['eta']
    h = rng.standard_normal((128,64)).astype(np.float32)
    h[:,6] = 1
    y = rng.integers(-1,2,(128,2))
    y[:,1] = 1
    w = np.linspace(1,4,len(h))
    w /= w.sum()
    sol = solve(h,w,y)
    old = ref['solve'](h,w,y)
    assert all(np.array_equal(v,old[k]) for k,v in sol.items())
    assert sol['scale'][6] == FLOOR and np.allclose(sol['raw32'][:,1], np.eye(65)[:,64], atol=1e-8)
    assert not np.any(solve(h,w,np.zeros_like(y))['raw32'])
    wg, bias = heads(sol['raw32'])
    g = torch.linspace(-1,1,len(h))
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for i in range(len(h)):
            args = (wg,bias,torch.from_numpy(h[i:i+1]),g[i:i+1],.125)
            a, b, c, chosen = apply_heads(*args)
            assert all(torch.equal(x,y) for x,y in zip((a,b,c,chosen),ref['apply_heads'](*args)))
            assert a.dtype == b.dtype == c.dtype == torch.float32
            assert np.array_equal(chosen.numpy(),predict(a.numpy(),b.numpy(),c.numpy(),.125))
    before_torch, before_np = torch.random.get_rng_state(), np.random.get_state()
    proofs = []
    for dev_counts in ([1,1,1],[1,0,0],[0,20,0],[11,25,48],[6200,10640,6200]):
        counts = allocation(dev_counts)
        assert counts == ref['allocation'](dev_counts)
        for key in ('000-engineering-000','000-000','023-049'):
            a = deck(key,counts)
            assert np.array_equal(a,deck(key,counts)) and np.array_equal(a,ref['deck'](key,counts))
            assert tuple(int((a == b).sum()) for b in BUDGETS) == counts
            proofs.append((key,counts,digest(a.tobytes())))
    assert allocation([1,1,1]) == (3334,3333,3333)
    assert torch.equal(before_torch,torch.random.get_rng_state())
    assert all(np.array_equal(a,b) for a,b in zip(before_np,np.random.get_state()))
    assert len(set(x[2] for x in proofs if all(x[1]))) == 9
    # Hand-counted, ephemeral test of expected gains, including nonzero-root deduplication.
    d = {k:np.asarray(v) for k,v in dict(A=[0,1,1],B=[1,0,1],F=[0,0,1],S=[1,1,1],R42=[1,1,1],
         g=[1.,0.,-.2],split=['dev']*3,root=['d']*3,inherited_prefix=[False,False,True]).items()}
    methods = dev_report(d,np.array(BUDGETS),dict(dev_counts=[20]*3,proportions=[1/3]*3))['methods']
    assert methods['R20']['gain_A'] == 1/3 and methods['Adaptive']['gain_A'] == 0
    assert methods['ShuffleExpected']['gain_A'] == 1/9 and methods['ShuffleExpected']['gain_42'] == -2/9
    assert methods['ShuffleExpected']['nonzero_roots_42'] == 1
    return dict(status='PASS', scope='CPU synthetic unit tests only, no rollout or training evidence',
                reference_sha256=REFERENCE_SHA, masks_equal=61, selection_checks=1200,
                rejected_nonfinite=12, exhaustive_fp32_calibrations=100, cpu_b1_equal=128,
                ridge_equal=True, decks_equal=len(proofs), deck_proof=signature(proofs),
                rng_preserved=True, expected_gains_equal=True)


def anchors():
    from audit22 import verify_index, ANCHORS
    from router20 import load_router
    from budget22 import PARENT
    from fit22 import ROUTER
    audit = verify_index()
    assert audit['router'] == PARENT == digest(Path(ROUTER).read_bytes())
    data = [json.loads(line) for line in ANCHORS.read_bytes().splitlines()]
    rows = sorted(data, key=lambda r:r['key'])
    coverage = Counter(r['root'] for r in rows)
    assert len(rows)==len({r['key'] for r in rows})==4608 and len(coverage)==1536
    assert set(coverage.values()) == {3}
    gate = load_router(ROUTER).gate[2]
    h,g = (np.array([r[k] for r in rows], dtype=np.float64) for k in ('h','g'))
    for x in (h,g):
        assert np.isfinite(x).all() and np.array_equal(x,x.astype(np.float32))
    with torch.inference_mode(), torch.autocast('cpu',enabled=False):
        v = torch.cat([gate(x)[:,0] for x in torch.from_numpy(h.astype(np.float32)).split(1)]).numpy()
    assert v.tobytes() == g.astype(np.float32).tobytes()
    out = dict(status='PASS',scope='GR1 signed anchor features only, no F/S labels used, no heads trained',
               router=PARENT,anchors_sha256=audit['anchors_sha256'],rows=len(rows),roots=len(coverage),
               ordering='lexicographic key',gate_cpu_fp32_b1_sha256=digest(v.tobytes()),gate_mismatches=0)
    sealed('checks/budget_anchors.json',encode(out)+b'\n')
    print(json.dumps(out,sort_keys=True))


if __name__=='__main__':
    if sys.argv[1:] == ['--anchors']:
        anchors()
    else:
        assert len(sys.argv)==1
        result = tests()
        print(json.dumps(result,sort_keys=True))
        sealed('checks/budget_cpu.json',encode(result)+b'\n')
