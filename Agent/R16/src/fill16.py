"""R16 train-only OOF joins and sparse F5 completions in original R15 B4 slots.

Every completion is keyed by the immutable OOF proposal. Reused targets never
go to F5. The small known-candidate replays are isolated from the join.
"""
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import labels as L  # R15 readers, F5 stack, masks, gripper protocol. Never call its writers.

R = Path(__file__).resolve().parents[1]
assert R.name == 'R16' and L.R == R.parent/'R15'
N = 30598
PLAN = R/'plans/fill.json'
FILLED = R/'results/filled.npz'
GATE = R/'cache/gate_labels.npz'
CHECK = R/'checks/fill.json'
MANIFEST = L.R/'checks/labels.json'
MANIFEST_SHA = 'acc101474283d4be8f68d7713c872e7ba46da2f1ec382256d96861583d22f2a7'
TRAIN = R/'cache/train.npz'
OOF = R/'plans/oof.npz'
PAIRS = R/'plans/missing_pairs.jsonl'
RAW = R/'cache/fill'
WIDTH = L.SHARD*4
assert __debug__ and WIDTH == 32


def commit(path, data, *, recover=False):
    path = path.resolve()
    assert path.is_relative_to(R)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent/('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    if path.exists():
        if path.read_bytes() == data:
            return
        if not recover:
            raise RuntimeError(f'Conflicting immutable file {path}. Check source signature and isolate first.')
        quarantine = R/'review/fill_recovery'/(str(time.time_ns())+'-'+path.name)
        quarantine.parent.mkdir(exist_ok=True, parents=True)
        os.link(path, quarantine)
        print('preserved damaged artifact', path, quarantine, flush=True)
    with tmp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    assert tmp.read_bytes() == data
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2)+'\n').encode()


def pack(items):
    buf = io.BytesIO()
    np.savez(buf, **items)
    data = buf.getvalue()
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        for field, a in items.items():
            L.same(np.asarray(a), z[field], field)
    return data


def inputs():
    L.check(MANIFEST, MANIFEST_SHA)
    manifest = L.read(MANIFEST)
    assert manifest['status'] == 'PASS' and manifest['signature'] == L.signature()
    L.check(L.PROJECT/'checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json', L.STATS)
    L.check(L.PLAN/'index.json', L.INDEX)
    L.check(L.VIEWS/'ready.json', L.VIEW)
    for name, sha in L.read(L.PLAN/'index.json')['files'].items():
        L.check(L.BASE/name, sha)
    src = {str(f.relative_to(R)): L.digest(f) for f in (Path(__file__).resolve(), R/'env.sh', OOF, PAIRS, TRAIN)}
    spec = dict(files=src, r15=manifest['signature'], manifest=MANIFEST_SHA, f5=L.F5_SHA,
                minmax=L.STATS, index=L.INDEX, views=L.VIEW, noise=L.NOISE,
                protocol='R15 original train slots B4 H8 K4 N2 d0.5, only missing proposals, FP32/BF16')
    return manifest, spec


def make_plan(spec):
    with np.load(TRAIN, allow_pickle=False) as z:
        tr = {k: z[k] for k in ('key', 'row', 'batch', 'slot', 'u', 'E', 'E6', 'Eg')}
    oof = L.arrays(OOF)
    assert len(tr['key']) == len(set(tr['key'])) == N and tr['key'].dtype == 'S64'
    L.same(tr['key'], oof['key'], 'cache order vs OOF')
    assert np.array_equal(tr['batch']*4+tr['slot'], np.arange(N))
    assert np.array_equal(tr['row'], L.arrays(L.PLAN/'batches.npz')['train'].ravel()[:N])
    assert np.array_equal(tr['key'], L.arrays(L.PLAN/'ground_truth.npz')['key'][tr['row']])
    expected = np.array([L.sample(k) for k in tr['key']])
    assert np.array_equal(tr['u'], expected)
    u = oof['u']
    assert u.dtype == np.int64 and u.shape == (N,) and u.min() >= 1 and u.max() <= 20
    unseen = ~(u[:, None] == tr['u']).any(axis=1)
    indices = np.flatnonzero(unseen)
    records = [json.loads(line) for line in PAIRS.read_text().splitlines()]
    assert len(records) == len(indices)
    assert sorted(r['index'] for r in records) == indices.tolist()
    for r in records:
        i = r['index']
        assert r['key'] == tr['key'][i].decode('ascii') and r['u'] == u[i]
        assert (r['row'], r['batch'], r['slot']) == (tr['row'][i], i//4, i%4)
    shards, sizes = np.unique(indices//WIDTH, return_counts=True)
    units = [indices[i:i+n] for i, n in zip(np.cumsum(sizes)-sizes, sizes)]
    assert all(len(set(ix//WIDTH)) == 1 for ix in units)
    plan = dict(status='PASS', spec=spec, signature=L.sha(dump(spec)),
                units=sizes.tolist(), r15_shards=shards.tolist(), missing=len(indices),
                reused=N-len(indices), total=N, active_batches=len(set(indices//4)))
    return plan, units, tr, u


def source_shard(manifest, k):
    path = L.filename('train', k)
    L.check(path, manifest['files'][str(path.relative_to(L.R))])
    d = L.arrays(path)
    assert not d['smoke'] and str(d['signature']) == manifest['signature'] and str(d['noise']) == L.NOISE
    return d


def shard(k):
    return RAW/f'{k:05d}.npz'


def committed(k, signature, count, *, detail=False):
    path = shard(k)
    side = path.with_suffix('.sha256')
    if not (side.is_file() and path.is_file()):
        return False
    h = L.digest(path)
    if side.read_bytes() != f'{h}  {path.relative_to(R)}\n'.encode():
        return False
    if detail:
        with np.load(path, allow_pickle=False) as z:
            if str(z['signature']) != signature or len(z['index']) != count or int(z['unit']) != k:
                raise ValueError(f'Foreign result in {path}. Quarantine it before resuming.')
    return h


def progress():
    """Durable work only. No label tensors are loaded into the supervisor."""
    if not PLAN.is_file():
        return 0, 0, 0, 0
    plan = L.read(PLAN)
    sizes = plan['units']
    done = [n for i,n in enumerate(sizes) if committed(i, plan['signature'], n)]
    return len(done), sum(done), len(sizes), plan['missing']


def solve(p, inp, refs, ids, ix, audit=False):
    """Compute a single action prediction in each requested original slot."""
    import torch
    from labels_features import prefill, pool
    j, = np.unique(ix//4)
    active = (ix%4).tolist()
    rows = inp.batches['train'][j][active]
    rr = ix%WIDTH
    assert np.array_equal(rows, refs['row'][rr])
    assert np.array_equal(inp.keys[rows], refs['key'][rr])
    allids = [0]*4
    for a, u in zip(active, ids, strict=True):
        allids[a] = int(u)
    args = inp.args(p, 'train', j)
    frame = prefill(p, args)
    noise = frame.z.cpu().numpy().copy()
    assert all(L.sha(z.tobytes()) == L.NOISE for z in noise)
    x = pool(frame)
    assert x.shape == (4, 7176)
    ub = L.evaluate(frame, p, allids, active)
    physical = p.action.backward(ub)
    assert ub.dtype == physical.dtype == torch.float32 and ub.shape == (4,8,7)
    L.same(noise, frame.z.cpu().numpy(), 'unchanged noise')
    L.same(x.cpu().numpy()[active], refs['x'][rr], ('R15 original FP32 features', j, active))
    if audit:
        L.same(x[:, -8:], p.state.forward(args[1]), 'native state Min-Max')
        expert = torch.as_tensor(inp.gt['physical'][rows], device=p.device)
        normalized = p.action.forward(expert)
        L.same(normalized.cpu().numpy(), inp.gt['u'][rows], 'native action Min-Max')
        cmd = torch.sign(1.-2.*p.action.backward(normalized)[:,:,6]).to(torch.int8)
        L.same(cmd.cpu().numpy(), inp.gt['cmd'][rows], 'expert gripper sign(1-2g)')
    d = dict(index=ix, u=ids, key=inp.keys[rows], row=rows,
             slot=ix%4, batch=ix//4, normalized=ub.cpu().numpy()[active], physical=physical.cpu().numpy()[active])
    errs = L.errors(d['normalized'][:, None], d['physical'][:, None], inp.gt, rows)
    d.update({k: errs[k][:,0] for k in ('E6','Eg','E','cmd')})
    L.finite(d)
    return d


def replay(p, inp, manifest, signature):
    # Active partial slots, two anchors, mixed masks and the last padded batch.
    cases = [(np.arange(4), [0,1,2,3]), (np.array([1,3]), [4,2]),
             (np.arange(N-2,N), [3,4])]
    evidence = []
    for ix, columns in cases:
        refs = source_shard(manifest, int(ix[0]//WIDTH))
        rid = (ix%WIDTH, columns)
        d = solve(p, inp, refs, refs['u'][rid], ix, audit=True)
        for k in ('normalized','physical','cmd','E6','Eg','E','u'):
            L.same(d[k], refs[k][rid], ('R15 known replay', k, ix))
        for i in range(len(ix)):
            evidence.append(dict(index=int(ix[i]), key=d['key'][i].decode(), u=int(d['u'][i]),
                                 column=columns[i], E=float(d['E'][i]), **{k:L.sha(d[k][i].tobytes())
                                  for k in ('normalized','physical','cmd')}))
    stats = L.metrics()
    proof = dict(status='PASS', signature=signature, known=evidence, **stats)
    path = R/'checks/fill_devices'/f"{stats['uid']}-{stats['pid']}-{time.time_ns()}.json"
    commit(path, dump(proof))
    print('R15 replay PASS', len(evidence), stats, flush=True)
    return str(path.relative_to(R)), L.digest(path)


def worker(manifest, plan, units, u):
    import torch
    uid = os.environ['CUDA_VISIBLE_DEVICES']
    stop = R/'run'/('stop_FILL_MISSING_'+uid)
    if stop.exists() or torch.cuda.mem_get_info()[0] < 10000 << 20:
        raise SystemExit(75)
    p = L.policy(uid)
    inp = L.Input()
    frozen = [v._version for v in p.net.parameters()]
    sig = plan['signature']
    with torch.inference_mode():
        evidence, evidence_sha = replay(p, inp, manifest, sig)
        for k, ix in enumerate(units):
            if stop.exists():
                raise SystemExit(75)
            path = shard(k)
            with (R/'run'/f'fill-{k:05d}.lock').open('a+') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if committed(k, sig, len(ix), detail=True):
                    continue
                start = time.time()
                refs = source_shard(manifest, plan['r15_shards'][k])
                print('begin', k, len(ix), L.metrics(), flush=True)
                parts = []
                for j in np.unique(ix//4):
                    if stop.exists() or torch.cuda.mem_get_info()[0] < 2500 << 20:
                        raise SystemExit(75)
                    ii = ix[ix//4 == j]
                    try:
                        parts.append(solve(p, inp, refs, u[ii], ii))
                    except BaseException:
                        print('failed', k, j, ii, u[ii], refs['key'][ii%WIDTH], flush=True)
                        raise
                d = {name: np.concatenate([v[name] for v in parts], axis=0) for name in parts[0]}
                assert frozen == [v._version for v in p.net.parameters()]
                assert not any(v.requires_grad or v.grad is not None for v in p.net.parameters())
                L.same(ix, d['index'], 'missing indices')
                L.same(u[ix], d['u'], 'OOF proposal IDs')
                assert not np.any(refs['u'][ix%WIDTH] == d['u'][:,None])
                d.update(unit=k, signature=sig, device_proof=evidence, proof_sha256=evidence_sha,
                         noise=L.NOISE, uid=uid)
                data = pack(d)
                h = L.sha(data)
                commit(path, data, recover=True)
                commit(path.with_suffix('.sha256'), f'{h}  {path.relative_to(R)}\n'.encode(), recover=True)
                assert committed(k, sig, len(ix), detail=True) == h
                print('committed', json.dumps(dict(shard=k,windows=len(ix),candidates=len(ix),elapsed=time.time()-start,
                                                    sha256=h,**L.metrics())), flush=True)


def independent(raw, gt):
    """Independent FP64 rescoring directly from eight commands and 48 normalized values."""
    n = len(raw['row'])
    idx = raw['row']
    assert raw['physical'].shape == raw['normalized'].shape == (n,8,7)
    assert raw['physical'].dtype == raw['normalized'].dtype == np.float32
    assert np.isfinite(raw['physical']).all() and np.isfinite(raw['normalized']).all()
    assert np.array_equal(raw['key'], gt['key'][idx])
    cont = raw['normalized'][:,:,:6].astype(np.float64) - gt['u'][idx,:,:6].astype(np.float64)
    e6 = np.abs(cont).reshape(n,48).sum(axis=1)/48.
    g = raw['physical'][:,:,6].astype(np.float64)
    cmd = (g < .5).astype(np.int8) - (g > .5).astype(np.int8)
    expert_g = gt['physical'][idx,:,6]
    assert np.all((expert_g == 0.) | (expert_g == 1.))
    expert = np.where(expert_g == 0., 1, -1)
    assert np.array_equal(expert, gt['cmd'][idx])
    L.same(cmd, raw['cmd'], 'independent gripper command')
    eg = np.count_nonzero(cmd != expert, axis=1)/8.
    e = e6 + eg/10
    for name, value in [('E6', e6), ('Eg', eg), ('E', e)]:
        assert raw[name].dtype == np.float64 and raw[name].shape == (n,)
        assert np.allclose(raw[name], value, rtol=0., atol=2e-14), (name, idx)
    assert np.array_equal(raw['E'], raw['E6'] + .1*raw['Eg'])
    return float(np.max(np.abs(raw['E']-e), initial=0.))


def check_device(path, h, plan, manifest):
    p = (R/path).resolve()
    assert p.parent == R/'checks/fill_devices'
    L.check(p, h)
    proof = L.read(p)
    assert proof['signature'] == plan['signature'] and proof['status'] == 'PASS'
    assert len(proof['known']) == 8
    for k in (0, (N-1)//WIDTH):
        d = source_shard(manifest, k)
        for r in proof['known']:
            if r['index']//WIDTH != k:
                continue
            i, c = r['index']%WIDTH, r['column']
            assert r['key'] == d['key'][i].decode() and r['u'] == d['u'][i,c] and r['E'] == d['E'][i,c]
            for name in ('cmd','normalized','physical'):
                assert r[name] == L.sha(d[name][i,c].tobytes())
    assert {0, 1}.issubset({r['u'] for r in proof['known']})
    return proof


def verify(manifest, plan, units, tr, u, readonly):
    gt = L.arrays(L.PLAN/'ground_truth.npz')
    wanted = {shard(k) for k in range(len(units))}
    assert wanted == set(RAW.glob('*.npz'))
    gate = dict(key=tr['key'], u=u, E0=tr['E'][:,0], reused=np.zeros(N,bool))
    gate.update({k: np.full(N, np.nan) for k in ('E','E6','Eg')})
    files, devices, proofs = {}, {}, {}
    n_replays = 0
    high = 0.
    # Locate blind proposals in the original R15 train shards, without using
    # the generator's missing flags. Re-score both P42 and all matched actions.
    for shard_id, start in enumerate(range(0,N,WIDTH)):
        d = source_shard(manifest, shard_id)
        ix = np.arange(start,min(N,start+WIDTH))
        for name in tr:
            assert np.array_equal(tr[name][ix], d[name]), (name, shard_id)
        ii,jj = np.where(d['u'] == u[ix,None])
        assert len(set(ii)) == len(ii) and not np.any(jj == 0)
        gate['reused'][ix[ii]] = True
        for name in ('E','E6','Eg'):
            gate[name][ix[ii]] = d[name][ii,jj]
        rows = np.r_[np.arange(len(ix)),ii]
        cols = np.r_[np.zeros(len(ix),dtype=np.int64),jj]
        raw = {name:d[name][rows,cols] for name in ('normalized','physical','cmd','E6','Eg','E')}
        raw.update(key=d['key'][rows], row=d['row'][rows])
        high = max(high,independent(raw, gt))
    miss = np.flatnonzero(~gate['reused'])
    assert len(miss) == plan['missing']
    assert np.array_equal(np.concatenate(units) if units else [], miss)
    for k, ix in enumerate(units):
        h = committed(k, plan['signature'], len(ix), detail=True)
        assert h, ('missing or corrupt fill', k)
        path = shard(k)
        files[str(path.relative_to(R))] = h
        d = L.arrays(path)
        assert str(d['noise']) == L.NOISE
        for name, ref in [('key',tr['key'][ix]), ('index',ix), ('row',tr['row'][ix]),
                          ('u',u[ix]), ('batch',ix//4), ('slot',ix%4)]:
            L.same(d[name], ref, (k,name))
        high = max(high,independent(d,gt))
        for name in ('E','E6','Eg'):
            assert np.isnan(gate[name][ix]).all()
            gate[name][ix] = d[name]
        p, h = str(d['device_proof']), str(d['proof_sha256'])
        if p not in proofs:
            proof = check_device(p,h,plan,manifest)
            uid = proof['uid']
            n_replays += len(proof['known'])
            proofs[p] = dict(sha256=h, uid=uid, replayed=len(proof['known']))
            devices[uid] = devices.get(uid,0)+1
        assert proofs[p]['sha256'] == h and proofs[p]['uid'] == str(d['uid'])
    assert int(gate['reused'].sum()) == plan['reused']
    assert all(np.isfinite(gate[k]).all() for k in ('E','E0','E6','Eg'))
    assert len(gate['key']) == N and np.array_equal(gate['E'], gate['E6'] + .1*gate['Eg'])
    filled = dict(index=miss, **{k:gate[k][miss] for k in ('key','u','E','E6','Eg')})
    for path, arrays in [(FILLED,filled),(GATE,gate)]:
        if not readonly:
            commit(path,pack(arrays),recover=True)
        saved = L.arrays(path)
        assert set(saved) == set(arrays)
        for name,val in arrays.items():
            L.same(saved[name], val, (path,name))
    result = dict(status='PASS', signature=plan['signature'], plan=L.digest(PLAN),
                  total=N, proposals=N, reused=plan['reused'], missing=len(miss), filled=len(miss),
                  verified_from_actions=N*2, audited_p42=N, audited_proposals=N,
                  max_rescore_abs=high, known_replays=n_replays, active_batches=plan['active_batches'],
                  source_manifest=MANIFEST_SHA, files=files, workers=proofs, devices=devices,
                  sha256=L.digest(FILLED), joined_sha256=L.digest(GATE), duplicate=0,
                  repair_preserved=sorted(str(f.relative_to(R)) for f in (R/'review/fill_recovery').glob('*')))
    if not readonly:
        commit(CHECK,dump(result),recover=True)
    assert L.read(CHECK) == result
    print('read-only audit PASS' if readonly else 'verify PASS',
          {k:v for k,v in result.items() if k not in ('files','workers')},flush=True)


def main(mode):
    assert Path.cwd() == R and mode in ('plan','worker','verify','audit')
    manifest, spec = inputs()
    plan, units, tr, u = make_plan(spec)
    if mode == 'plan':
        commit(PLAN, dump(plan))
        print('frozen fill plan', plan['signature'], 'units', len(units), 'original batches',
              plan['active_batches'], 'reused', plan['reused'], 'missing', plan['missing'], flush=True)
        return
    assert L.read(PLAN) == plan, 'input or code changed after OOF join'
    if mode == 'worker':
        import torch
        try:
            worker(manifest, plan, units, u)
        except torch.cuda.OutOfMemoryError:
            import traceback
            traceback.print_exc()
            raise SystemExit(75)
    else:
        verify(manifest, plan, units, tr, u, readonly=mode=='audit')


if __name__ == '__main__':
    main(sys.argv[1])
