"""CPU-only audit of the R17 native roots, signed raw interventions and frozen Gate.

Run from R21. The only access to official states is R17's existing fingerprint
quarantine in recheck_roots17.py. No official outcomes or traces are read.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / 'R17'
ROUTER = '2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
NOISE = '4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
TRIPLES = [()] + list(itertools.combinations(range(1, 7), 3))
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
SPLITS = {'train': 48, 'dev': 16}


def enc(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(x):
    return sha(enc(x))


def read(file):
    return json.loads(Path(file).read_bytes())


def digest(file):
    return sha(Path(file).read_bytes())


def signed(path, skip=('signature',)):
    data = read(path)
    assert data['signature'] == canonical({k: v for k, v in data.items() if k not in skip}), path
    assert data.get('status', 'PASS') == 'PASS', path
    return data


def verify(root, hashes):
    for name, expected in hashes.items():
        assert digest(root / name) == expected, ('signature mismatch', name)


def put(path, data, readonly):
    path = Path(path).resolve()
    assert path.is_relative_to(ROOT)
    if not readonly and not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix='.uncommitted-', delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass
        finally:
            os.unlink(f.name)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    assert path.read_bytes() == data, ('artifact differs, kept previous copy', path)
    return sha(data)


def put_csv(path, rows, readonly):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return put(path, buf.getvalue().encode(), readonly)


def put_data(stem, d, rows, proof, readonly, files=None):
    out = dict(files or {})
    path = 'results/' + stem
    buf = io.BytesIO()
    np.savez(buf, **d)
    out[path + '.npz'] = put(path + '.npz', buf.getvalue(), readonly)
    out[path + '.csv'] = put_csv(path + '.csv', rows, readonly)
    with np.load(path + '.npz', allow_pickle=False) as saved:
        assert set(d) == set(saved.files)
        for k, a in d.items():
            x = saved[k]
            assert x.dtype == a.dtype and np.array_equal(x, a), k
    proof.update(status='PASS', files=out)
    proof['signature'] = canonical(proof)
    dest = 'checks/' + stem + '.json'
    put(dest, enc(proof) + b'\n', readonly)
    assert signed(dest) == proof
    print(stem, proof['status'], proof['signature'], 'verified', len(rows), 'pairs', flush=True)


def inputs():
    run = read(PREV / 'plans/run.json')
    assert run['signature'] == canonical(run['spec'])
    deploy = signed(PREV / 'plans/deployment.json', ('signature', 'router_sha256'))
    fit = signed(PREV / 'checks/fit.json')
    labels = signed(PREV / 'checks/labels.json')
    audit = signed(PREV / 'checks/audit_fit.json')
    assert run['spec']['model'] == deploy['signature'] == audit['deployment']
    assert run['spec']['deployment'] == digest(PREV / 'plans/deployment.json')
    assert run['spec']['inference']['router_sha256'] == deploy['router_sha256'] == ROUTER
    assert deploy['protocol']['noise_sha256'] == NOISE
    assert digest(PREV / 'weights/router.pt') == ROUTER
    assert deploy['paths'] == list(map(list, TRIPLES)) and deploy['threshold'] == 0.
    assert deploy['lambda'] == fit['lambda'] == audit['lambda'] == 1.
    assert fit['signature'] == deploy['fit_signature'] == audit['fit']
    assert labels['signature'] == audit['labels']
    assert audit['bitwise_gate_scores'] and audit['paired'] == labels['main'] == 7680
    for manifest in (deploy, fit, labels, audit):
        verify(PREV, manifest['source'])
        verify(PREV, manifest.get('files', {}))
    smoke = read(PREV / 'checks/empty_intervention.json')
    assert smoke['status'] == 'PASS' and smoke['nulls'] == 48 and smoke['errors'] == 0
    assert set(w['suite'] for w in smoke['waves']) == set(SUITES)
    assert all(w['n'] == 12 and w['max_abs_error'] == 0 for w in smoke['waves'])
    # Run the archived read-only programs in a separate process with their
    # required working directory. No locks or outputs are opened in R17.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(ROOT/'tmp'))
    args = dict(cwd=PREV, env=env, stdin=subprocess.DEVNULL)
    state = json.loads(subprocess.check_output([sys.executable, '-B', 'src/recheck_roots17.py'], **args))
    assert state['official'] == 2000 and state['collisions'] == 0
    print('Native root audit', state, flush=True)
    subprocess.run([sys.executable, '-B', 'src/labels17.py', '--readonly'], check=True, **args)
    source = {str(p.relative_to(ROOT.parent)): digest(p) for p in [
        Path(__file__).resolve(), *(PREV/k for k in [
            'src/recheck_roots17.py', 'src/labels17.py', 'checks/disjoint.json',
            'weights/router.pt', 'weights/router.json', 'plans/deployment.json',
            'plans/run.json', 'plans/roots.jsonl', 'plans/anchors.jsonl', 'plans/branches.jsonl',
            'checks/collection.json', 'checks/labels.json', 'checks/fit.json',
            'checks/audit_fit.json', 'results/labels.csv', 'results/labels.npz',
            'results/fit_predictions.npz'])]}
    return deploy, fit, audit, labels, dict(
        source_root='..', source=source, raw_files=len(labels['raw']),
        raw_manifest_sha256=canonical(labels['raw']), collection_signature=labels['collection_signature'],
        disjoint=state, historical_smoke_nulls=smoke['nulls'], historical_null_roots=labels['null_roots'],
        dev_123_overlaps=labels['reused_123'], dev_123_excluded=labels['extra_123'],
        router_sha256=ROUTER, old_run=run['signature'], deployment=deploy['signature'])


def frozen_gate(d, deploy, fit, audit):
    import model16
    import torch
    torch.set_num_threads(1)
    gate = model16.load_router(PREV / 'weights/router.pt', 'cpu')
    previous = model16.load_router(PREV.parent / 'R16/weights/router.pt', 'cpu')
    assert isinstance(gate.gate[1], torch.nn.SiLU)
    for k, v in gate.state_dict().items():
        assert sha(v.numpy().tobytes()) == deploy['tensor_sha256'][k], k
        if not k.startswith('gate.2.'):
            assert torch.equal(v, previous.state_dict()[k]), k
    h = d['h']
    assert h.shape == (7680, 64) and h.dtype == np.float32 and np.isfinite(h).all()
    with np.load(PREV / 'results/fit_predictions.npz', allow_pickle=False) as scores:
        assert np.array_equal(scores['branch_key'], d['branch_key'])
        assert str(scores['signature']) == fit['input']
        g = scores['score'][fit['index']]
        assert g.dtype == np.float32 and np.isfinite(g).all()
        assert sha(g.tobytes()) == audit['operator']['selection_score_sha256']
        assert np.array_equal(np.where(g > 0, d['u'], 0), scores['decisions'][fit['index']])
    # Replay the actual frozen final linear on CPU in original four-slot groups
    # and verify its decisions against the signed CUDA floating-point values.
    _, group = np.unique(np.column_stack((d['wave'], d['step'])), axis=0, return_inverse=True)
    group = group.reshape(-1)
    assert len(set(zip(group, d['slot']))) == len(h)
    batch = np.zeros((group.max()+1, 4, 64), np.float32)
    batch[group, d['slot']] = h
    with torch.inference_mode():
        check = torch.stack([gate.gate[2](x)[:, 0] for x in torch.from_numpy(batch)]).numpy()[group, d['slot']]
    raw = np.r_[gate.gate[2].weight.numpy()[0], gate.gate[2].bias.numpy()]
    assert np.array_equal(raw, np.asarray(deploy['raw32'], np.float32))
    ref = h.astype(np.float64) @ raw[:-1].astype(np.float64) + float(raw[-1])
    assert (np.max(abs(check-g)) < 1e-7 and np.max(abs(ref-g)) < 1e-7
            and np.array_equal(check > 0, g > 0) and np.array_equal(ref > 0, g > 0))
    return g, dict(
        h='R17 signed P42 mother post-SiLU activation in original slot, shared with frozen Selector and Gate trunk',
        u='Signed unfiltered top proposal from P42 mother, checked against anchor, intervention id and applied slots',
        g='R17 final linear FP32, original B4 CUDA values after CPU B4 and FP64 cross-check',
        gate_sha256=sha(g.tobytes()), cpu_recomputed=len(check), cpu_b4_max_abs=float(np.max(abs(check-g))),
        fp64_max_abs=float(np.max(abs(ref-g))), decision_mismatches=0,
        changed_vs_collection_gate=int(np.count_nonzero((g > 0) != (d['gate'] > 0))))


def old(readonly):
    deploy, fit, audit, labels, proof = inputs()
    with np.load(PREV / 'results/labels.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    g, numerical = frozen_gate(d, deploy, fit, audit)
    proof.update(numerical=numerical, anchors=len(g), roots=len(set(d['root_key'])))
    assert proof['anchors'] == len(set(d['branch_key'])) == 7680 and proof['roots'] == 2560
    assert np.array_equal(d['R0'] + d['y'], d['R'])
    assert np.isin(d['R0'], (0, 1)).all() and np.isin(d['R'], (0, 1)).all()
    out = {k: d[k] for k in ('root_key', 'split', 'suite', 'slot', 'wave', 'j', 'step', 'k',
                             'q', 'u', 'branch_key', 'h', 'score', 'gap')}
    out.update(task=d['task_id'], g=g, R_A=d['R0'], R_B=d['R'], R_42=np.where(g > 0, d['R'], d['R0']))
    rows = []
    with (PREV / 'results/labels.csv').open(newline='') as f:
        for i, r in zip(range(7680), csv.DictReader(f), strict=True):
            for key in ('root_key', 'split', 'suite', 'slot', 'wave', 'task_id', 'step', 'u', 'R0', 'R',
                        'branch_key', 'j', 'k', 'y'):
                assert str(d[key][i]) == r[key], (i, key)
            assert float(r['q']) == d['q'][i] and r['noise'] == NOISE
            j, k, T, step, u = map(int, (r['j'], r['k'], r['T'], r['step'], r['u']))
            lo, hi = j*T//k, (j+1)*T//k
            assert k == 3 and 0 <= j < k and lo < hi
            assert step == 8 * (lo + int(canonical([17043, r['root_key'], j]), 16) % (hi-lo))
            assert 1 <= u <= 20 and r['mask'] == ''.join(map(str, TRIPLES[u]))
            assert canonical([r['root_key'], step, u, 'P42', proof['collection_signature']]) == r['branch_key']
            assert int(r['R0']) == int(r['terminal0'] == 'success') and int(r['R']) == int(r['terminal'] == 'success')
            assert T == (int(r['steps0'])+7)//8
            assert (r['reuse123'] == 'True') == (r['split'] == 'dev' and u == 1)
            rows.append(dict(
                root_key=r['root_key'], split=r['split'], suite=r['suite'], task=int(r['task_id']),
                root_index=int(r['root_index']), wave=int(r['wave']), slot=int(r['slot']), j=j,
                step=step, limit=int(r['limit']), remaining=int(r['limit'])-step, T=T, plans=hi-lo,
                q=float(r['q']), u=u, mask=r['mask'], score=float(r['score']), gap=float(r['gap']),
                h_sha256=sha(d['h'][i].tobytes()), g=float(g[i]), gate16_diagnostic=float(r['gate']),
                state=r['state'], input_sha256=r['input_sha256'], noise_sha256=NOISE,
                R_A=int(r['R0']), R_B=int(r['R']), R_42=int(out['R_42'][i]), y_old=int(r['y']),
                action_A=r['action0'], action_B=r['action'], end_A=int(r['steps0']), end_B=int(r['steps']),
                mother='../R17/'+r['mother'], branch_key=r['branch_key'], branch_B='../R17/'+r['branch']))
    for k in ('root_index', 'T', 'plans', 'limit', 'remaining', 'state', 'input_sha256', 'noise_sha256'):
        out[k] = np.array([r[k] for r in rows])
    # Check every segment is represented once and requests sum to exact mother counts.
    assert all(len(set(t)) == 1 for t in out['root_key'].reshape(-1, 3))
    assert np.array_equal(out['plans'].reshape(-1, 3).sum(1), out['T'][::3])
    for split, quota in SPLITS.items():
        w = out['split'] == split
        assert w.sum() == 120*quota and np.all(out['q'][w] == 1./(120*quota))
        assert set(zip(out['suite'][w], out['task'][w], out['root_index'][w], out['j'][w])) == set(
            itertools.product(SUITES, range(10), range(quota), range(3)))
        proof[split] = dict(**labels[split], represented_plans=int(out['plans'][w].sum()),
                            accepted=int((g[w] > 0).sum()), planned_incremental_branches=int(2*w.sum()))
    put_data('old', out, rows, proof, readonly)
    print('Gate audit', numerical, flush=True)


if __name__ == '__main__':
    assert __debug__ and Path.cwd() == ROOT
    assert sys.argv[1:] in ([], ['--readonly'])
    old(bool(sys.argv[1:]))
