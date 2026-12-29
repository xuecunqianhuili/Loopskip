"""Fit GR1 heads from sealed train/dev records, then reload in a clean CPU process."""
import fcntl
import io
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import torch

from budget22 import (ROOT, BUDGETS, SEED, SIZE, PARENT, E_SHA, REFERENCE_SHA, Budget,
                      allocation, apply_heads, digest, encode, require, signature)

RIDGE, FLOOR = 1., 1.e-6
DATA = 'collection/records.jsonl'
PROOF = 'checks/records.json'
ANCHORS = 'collection/anchors.jsonl'
AUDIT = 'checks/audit.json'
REFERENCE = 'plans/r21_reference.json'
ROUTER = '../R20/weights/router.pt'
PARENT_INFO = '../R20/plans/deployment.json'
SOURCES = [DATA, PROOF, ANCHORS, AUDIT, REFERENCE, ROUTER, PARENT_INFO, 'plans/collection.json', '../R20/weights/router.json',
           '../R20/src/router20.py', 'src/budget22.py', 'src/fit22.py', 'src/model22.py', 'src/audit22.py', 'src/journal22.py', 'checks/preflight.json', 'collection/queue.jsonl', 'env.sh']
SOLUTION = 'weights/heads_solution.npz'
PRED = 'results/dev_predictions.npz'
REPORT = 'results/dev.json'
FIT = 'checks/budget_fit.json'
RELOAD = 'checks/budget_reload.json'
MODEL = 'weights/heads.pt'
INFO = 'weights/heads.json'
RULE = dict(features='frozen R20 Gate SiLU h and raw output g',
            weights='1 / (24 * roots_in_task * anchors_in_root), normalized on train',
            targets=['F-A','S-A'], parameters=130, solver='CPU FP64 weighted MSE, unpenalized intercept',
            ridge=RIDGE, std_floor=FLOOR, online='single thread CPU FP32 B1 Linear(64,1) x 2',
            scores=['f_F + eta', 'max(0,g)', 'f_S - eta'], ties=[42,39,45],
            standard='B iff g > 0, else A',
            calibration='dev scores only, 20 requests per anchor, lexicographic min(abs(n45-n39),abs(eta),eta) in FP32')
SHUFFLE = dict(seed=SEED, size=SIZE, order=list(BUDGETS), allocation='largest remainder, ties 39/42/45',
               key='sim20.key(root), compact UTF-8 JSON [21042,key]',
               stream='NumPy PCG64 seeded by SHA256 as big-endian integer, shuffle once, zero-based planning index')


def read(path):
    return json.loads(Path(path).read_bytes())


def hashes(paths):
    return {str(p):digest(Path(p).read_bytes()) for p in paths}


def sealed(path, data, check_only=False):
    p = Path(path).resolve()
    require(p.is_relative_to(ROOT), 'write outside R22')
    if not check_only and not p.exists():
        with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            try:
                os.link(f.name, p)
            except FileExistsError:
                pass
        finally:
            Path(f.name).unlink(missing_ok=True)
        fd = os.open(p.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    require(p.read_bytes() == data, f'seal conflict {path}')


def dataset():
    require(__debug__ and Path.cwd() == ROOT and ROOT.name == 'R22', 'run from R22 with assertions')
    require(torch.get_num_threads() == 1, 'source env.sh first')
    source = hashes(SOURCES)
    collection = read('plans/collection.json')
    require(hashes(collection) == collection,'changed collection inputs')
    parent = read(PARENT_INFO)
    require(source[ROUTER] == PARENT == parent['router_sha256'] and not parent['test'] and
            parent['threshold'] == 0 and parent['lambda_selected'] == RIDGE, 'wrong R20')
    require(source[REFERENCE] == REFERENCE_SHA, 'R21 algorithms changed')
    proof = read(PROOF)
    require(proof['status'] == 'PASS' and proof['sha256'] == source[DATA] and
            proof['collection_sha256'] == source['plans/collection.json'] and proof['anchors_sha256'] == source[ANCHORS] and
            proof['source_sha256'] == source['src/journal22.py'] and proof['audit_sha256'] == source[AUDIT] and
            proof['preflight_sha256'] == source['checks/preflight.json'] and proof['queue_sha256']==source['collection/queue.jsonl'] and
            proof['signature'] == signature({k:v for k,v in proof.items() if k != 'signature'}), 'unsigned labels')
    audit = read(AUDIT)
    require(audit['status'] == 'PASS' and audit['source_sha256'] == source['src/audit22.py'] and
            audit['router'] == PARENT and audit['E'] == E_SHA and audit['anchors_sha256'] == source[ANCHORS], 'unsigned anchor index')
    require(audit['queued'] == proof['real_branches'] and audit['anchors']==proof['anchors']==4608,
            'incomplete physical coverage')
    anchors = [json.loads(line) for line in Path(ANCHORS).read_bytes().splitlines()]
    records = [json.loads(line) for line in Path(DATA).read_bytes().splitlines()]
    index = {r['key']:r for r in anchors}
    assert len(records) == len(anchors) == len(index) == len({r['key'] for r in records}) == 4608
    records.sort(key=lambda r:r['key'])
    groups = defaultdict(list)
    tasks = defaultdict(set)
    paths = [None] + list(itertools.combinations(range(1,7), 3))
    for row in records:
        base = index[row['key']]
        assert all(row[k] == base[k] for k in
                   ('split','task','root','t','U','h','g','A','B','R42','inherited_prefix')), row['key']
        split, task, root, t = (row[k] for k in ('split','task','root','t'))
        assert split in ('train','dev') and type(task) is int and 0 <= task < 24
        assert isinstance(root,str) and len(root) == 64 and type(t) is int and 0 <= t < 60
        assert tuple(row['U']) in paths[1:] and ('u' not in row or paths.index(tuple(row['U'])) == row['u'])
        assert all(type(row[k]) in (int, bool) and row[k] in (0,1) for k in ('A','B','R42','F','S'))
        assert row['R42'] == (row['B'] if row['g'] > 0 else row['A'])
        assert type(row['inherited_prefix']) is bool
        if row['inherited_prefix']:
            assert row['A'] == row['B'] == row['F'] == row['S'] == base['F'] == base['S'] == 1
            assert 'receipts' not in row
        else:
            assert base['F'] is base['S'] is None and set(row['receipts']) == {'F','S'}
            for branch, receipt in row['receipts'].items():
                assert receipt['path'] == 'collection/'+branch+'/'+row['key']+'.json'
                assert all(len(receipt[k])==64 for k in ('sha256','trace','admission'))
        groups[root].append(t)
        tasks[split,task].add(root)
    assert len(groups) == 1536 and all(sorted(t//20 for t in times) == [0,1,2] for times in groups.values())
    assert all(len(tasks[split,k]) == n for k in range(24) for split,n in (('train',48),('dev',16)))
    d = {k:np.array([r[k] for r in records]) for k in ('key','root','task','split','t','inherited_prefix')}
    for k in ('A','B','R42','F','S'):
        d[k] = np.array([r[k] for r in records], dtype=np.int64)
    for k in ('h','g'):
        x = np.array([r[k] for r in records], dtype=np.float64)
        d[k] = x.astype(np.float32)
        assert np.isfinite(x).all() and np.array_equal(x, d[k]), 'lossy CPU FP32 input'
    assert d['h'].shape == (4608,64) and d['g'].shape == (4608,)
    d['u'] = np.array([paths.index(tuple(r['U'])) for r in records], dtype=np.int64)
    d['plans'] = np.full(len(records),20,np.int64)
    d['weights'] = np.array([1./(24 * len(tasks[r['split'],r['task']]) * len(groups[r['root']])) for r in records])
    for split in ('train','dev'):
        assert abs(math.fsum(d['weights'][d['split']==split]) - 1.) < 1e-14
    return d, source


# Pure R21 algorithms pinned in plans/r21_reference.json. No LIBERO artifacts are loaded.
def solve(h, weights, targets):
    """Standardize and solve on the training split only. The last row holds both biases."""
    x = np.asarray(h, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    assert x.shape == (len(w), 64) and y.shape == (len(w), 2)
    assert np.all(w > 0) and abs(math.fsum(w) - 1.) < 1e-14
    mu = w @ x
    std = np.sqrt(w @ np.square(x - mu))
    scale = np.maximum(std, FLOOR)
    z = np.column_stack(((x - mu) / scale, np.ones(len(x))))
    gram = z.T @ (w[:, None] * z)
    rhs = z.T @ (w[:, None] * y)
    reg = np.diag([RIDGE] * 64 + [0.])
    theta = np.linalg.solve(gram + reg, rhs)
    residual = np.abs((gram + reg) @ theta - rhs).max(axis=0)
    # Independent augmented weighted least squares checks the solve and unpenalized intercept.
    design = np.vstack((np.sqrt(w[:, None]) * z, np.sqrt(reg)[:64]))
    responses = np.vstack((np.sqrt(w[:, None]) * y, np.zeros((64, 2))))
    qr_diff = np.abs(np.linalg.lstsq(design, responses, rcond=None)[0] - theta).max(axis=0)
    raw = theta.copy()
    raw[:64] /= scale[:, None]
    raw[-1] -= mu @ raw[:64]
    fold_error = np.abs(z @ theta - (x @ raw[:64] + raw[-1])).max(axis=0)
    mse = w @ np.square(z @ theta - y)
    penalty = RIDGE * np.square(theta[:64]).sum(axis=0)
    assert max(residual) < 1e-10 and max(qr_diff) < 1e-9 and max(fold_error) < 1e-8
    out = dict(mu=mu, sigma=std, scale=scale, gram=gram, rhs=rhs, theta=theta,
               raw64=raw, raw32=raw.astype(np.float32), residual=residual, lstsq_error=qr_diff,
               fold_error=fold_error, mse=mse, penalty=penalty, loss=mse + penalty)
    assert all(np.isfinite(v).all() for v in out.values())
    # A constant prediction equal to the weighted training mean has zero penalty.
    # The optimum cannot exceed that feasible objective, apart from FP64 roundoff.
    label_mean = w @ y
    constant_loss = w @ np.square(y - label_mean)
    require(np.isfinite(constant_loss).all() and (mse >= 0).all() and (penalty >= 0).all()
            and (out['loss'] <= constant_loss + 1e-10).all(), 'ridge loss exceeds intercept-only baseline')
    return out


def predict(fast, q42, slow, eta):
    """Inputs use a common dtype. FP32 here includes both adjustments."""
    a = fast + fast.dtype.type(eta)
    b = slow - slow.dtype.type(eta)
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(q42).all()
    return np.where((q42 >= a) & (q42 >= b), 42, np.where(a >= b, 39, 45))


def calibrate(fast, q42, slow, plans):
    """Binary search ordered FP32 bit patterns, then both nearest plateau edges.

    For each request cost is nonincreasing in eta. Integer request counts remove
    rounding ambiguity in the primary objective. Two adjacent plateaus bracket 42.
    On each, the point nearest zero is optimal under the secondary objective.
    """
    assert fast.dtype == q42.dtype == slow.dtype == np.float32
    assert fast.shape == q42.shape == slow.shape == plans.shape
    assert len(fast) and (plans > 0).all() and np.issubdtype(plans.dtype, np.integer)
    assert all(np.isfinite(a).all() for a in (fast, q42, slow))
    plans = plans.astype(np.int64)
    total = int(plans.sum())
    # Sign-magnitude ranks put +0 and -0 at the same location, rank 0.
    def value(rank):
        return np.uint32(abs(rank) | ((rank < 0) << 31)).view(np.float32)
    bound = int(np.float32(4 * max(1., *(float(np.abs(a).max()) for a in (fast,q42,slow)))).view(np.uint32))
    seen = {}
    def net(rank):
        if rank not in seen:
            b = predict(fast, q42, slow, value(rank))
            seen[rank] = int(plans[b == 45].sum() - plans[b == 39].sum())
        return seen[rank]
    def first_at_most(target):
        lo, hi = -bound, bound + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if net(mid) <= target:
                hi = mid
            else:
                lo = mid + 1
        return lo
    assert net(-bound) == total and net(bound) == -total
    crossing = first_at_most(0)
    candidates = {0, crossing, crossing - 1}
    plateaus = []
    for rank in (crossing - 1, crossing):
        d = net(rank)
        left, right = first_at_most(d), first_at_most(d - 1) - 1
        nearest = min(right, max(0, left))
        assert left <= rank <= right and net(nearest) == d
        candidates.add(nearest)
        plateaus.append(dict(left=float(value(left)), right=float(value(right)), nearest=float(value(nearest)), net=d))
    winner = min(candidates, key=lambda i: (abs(net(i)), abs(i), i))
    eta = float(value(winner))
    choices = predict(fast, q42, slow, eta)
    counts = [int(plans[choices == b].sum()) for b in BUDGETS]
    assert sum(counts) == total and counts[2] - counts[0] == net(winner)
    neighbors = [dict(eta=float(value(i)), net=net(i)) for i in (winner-1, winner, winner+1)]
    assert neighbors[0]['net'] >= neighbors[1]['net'] >= neighbors[2]['net']
    return dict(eta=eta, dev_counts=counts, dev_mean=42. + 3. * net(winner) / total,
                proportions=[n / total for n in counts], counts=list(allocation(counts)),
                dev_requests=total, dev_anchors=len(plans), dev_constant=sum(n > 0 for n in counts) == 1,
                plateaus=plateaus, neighbors=neighbors, candidates_evaluated=len(seen))


def heads(raw):
    return torch.from_numpy(raw[:64].T.copy()), torch.from_numpy(raw[-1].copy())


@torch.inference_mode()
def replay(d, scorer):
    """Recompute R20 g and both linear heads one request at a time on the deployment operator."""
    from router20 import load_router
    router = load_router(ROUTER)
    rows = []
    with torch.autocast('cpu', enabled=False):
        for h in torch.from_numpy(d['h']).split(1):
            gate = router.gate[2](h)[:,0]
            f, q, s, selected = scorer(h, gate)
            rows.append(torch.stack((gate,f,q,s,selected.float()),1))
    raw = torch.cat(rows).numpy()
    g, fast, standard, slow, action = raw.T
    assert g.tobytes() == d['g'].tobytes(), 'R20 Gate replay drift'
    assert np.array_equal(standard, np.maximum(0, g)) and np.isin(action,BUDGETS).all()
    return (fast, standard, slow), action.astype(np.int64)


def diagnostics(d, sol, scores, choice, cal):
    """Report all rounding flips and require a measured FP32 error explanation for each."""
    x = d['h'].astype(np.float64)
    pred64 = ((x - sol['mu']) / sol['scale']) @ sol['theta'][:-1] + sol['theta'][-1]
    fast, std, slow = scores
    eta = cal['eta']
    choice64 = predict(pred64[:,0], std.astype(np.float64), pred64[:,1], eta)
    delta = abs(pred64 - np.column_stack((fast,slow)))
    assert np.isfinite(delta).all() and delta.max() < 1e-6
    adj = np.column_stack((fast + np.float32(eta), slow - np.float32(eta)))
    margin = np.diff(np.sort(np.column_stack((adj,std)), axis=1)[:,1:], axis=1)[:,0]
    flips = choice != choice64
    error = abs(adj - (pred64 + [eta,-eta])).max(axis=1)
    assert (margin[flips] <= 2 * error[flips] + 1e-13).all()
    out = {}
    for split in ('train','dev'):
        m = d['split'] == split
        out[split] = dict(anchors=int(m.sum()), max_abs=delta[m].max(axis=0).tolist(),
                          mean_abs=delta[m].mean(axis=0).tolist(), fp64_vs_fp32_flips=int(flips[m].sum()),
                          fp64_vs_fp32_flip_keys=d['key'][m & flips].tolist(),
                          fp32_top_ties=int((margin[m] == 0).sum()), min_margin=float(margin[m].min()),
                          budget_counts=[int((choice[m] == b).sum()) for b in BUDGETS],
                          standard_split_count=int((d['g'][m] > 0).sum()))
    if cal['dev_constant']:
        out['constant_audit'] = dict(dev_score_ranges=[[float(v[m].min()), float(v[m].max())]
                                   for v in (adj[:,0],std,adj[:,1])],
                                   raw_head_norm=np.linalg.norm(sol['raw32'][:-1],axis=0).tolist(),
                                   fp32_argmax_matches=bool(np.array_equal(choice,predict(*scores,eta))),
                                   disposition='retain exact result, no rebalance')
    return out


def supervision(d):
    out = {}
    for split in ('train','dev'):
        m = d['split'] == split
        nr = lambda use: len(set(d['root'][m & use]))
        inherited = int(d['inherited_prefix'][m].sum())
        diff = (d['F'] != d['A']) | (d['S'] != d['A'])
        stats = dict(anchors=int(m.sum()), roots=len(set(d['root'][m])), inherited_prefix=inherited,
                     real_branches=2 * (int(m.sum()) - inherited), inherited_bits=2 * inherited,
                     nonzero_roots=nr(diff), nonzero_anchors=int((m & diff).sum()))
        for k, ref in itertools.product(('F','S'),('A','R42')):
            delta = d[k] - d[ref]
            stats[k+'_'+ref] = dict(positive=int((delta[m] > 0).sum()), negative=int((delta[m] < 0).sum()),
                                    zero=int((delta[m] == 0).sum()), nonzero_roots=nr(delta != 0))
        out[split] = stats
    return out


def dev_report(d, choice, cal):
    """All dev roots have three equally weighted anchors. Compute expectations as exact integer ratios."""
    m = d['split'] == 'dev'
    a, b, f, s = (d[k][m] for k in ('A','B','F','S'))
    std = np.where(d['g'][m] > 0, b, a)
    assert np.array_equal(std, d['R42'][m])
    adaptive = np.where(choice[m] == 39, f, np.where(choice[m] == 45, s, std))
    counts = np.array(cal['dev_counts'], np.int64)
    total = int(counts.sum())
    assert total == 20 * len(a)
    assert [int((choice[m] == b).sum()) * 20 for b in BUDGETS] == counts.tolist()
    root = d['root'][m]
    def summary(value, proportions, denom=1):
        gain_a, gain_std = value - a * denom, value - std * denom
        avg = lambda arr: int(arr.sum()) / (len(a) * denom)
        return dict(success=avg(value), gain_A=avg(gain_a), gain_42=avg(gain_std),
                    nonzero_roots_A=len(set(root[gain_a != 0])),
                    nonzero_roots_42=len(set(root[gain_std != 0])),
                    proportions=proportions, mean=math.fsum(p*b for p,b in zip(proportions,BUDGETS)))
    methods = dict(R20=summary(std,[0.,1.,0.]), Adaptive=summary(adaptive,cal['proportions']),
                   ShuffleExpected=summary(np.column_stack((f,std,s)) @ counts, cal['proportions'], total))
    return dict(scope='GR1 dev one 12-step intervention then P42. Includes proven cumulative-success prefixes. '
                      'Gains and proportions are fractions. Independent Shuffle uses unrounded dev probabilities. '
                      'Nonzero roots have at least one nonzero anchor difference. No formal scores.',
                anchors=len(a), roots=len(set(root)), budget_order=list(BUDGETS), P42=float(a.mean()),
                calibration=cal, methods=methods, supervision=supervision(d))


def npz(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def build(d, source, verify=False):
    train = d['split'] == 'train'
    y = np.column_stack([d[k][train] - d['A'][train] for k in ('F','S')])
    sol = solve(d['h'][train], d['weights'][train], y)
    weight, bias = heads(sol['raw32'])
    assert weight.numel() + bias.numel() == 130
    scores, raw_choice = replay(d, lambda h,g:apply_heads(weight,bias,h,g,0.))
    assert np.array_equal(raw_choice,predict(*scores,0.))
    dev = d['split'] == 'dev'
    cal = calibrate(*(v[dev] for v in scores), d['plans'][dev])
    choice = predict(*scores,cal['eta'])
    diag = diagnostics(d,sol,scores,choice,cal)
    if verify:
        budget = Budget()
        assert torch.equal(budget.weight,weight) and torch.equal(budget.bias,bias)
        assert budget.eta == cal['eta'] and budget.counts == tuple(cal['counts'])
        operator = budget.score
    else:
        operator = lambda h,g:apply_heads(weight,bias,h,g,cal['eta'])
    deployed, selected = replay(d, operator)
    assert all(a.tobytes() == b.tobytes() for a,b in zip(scores,deployed))
    assert np.array_equal(selected, choice), 'FP32 online vs calibration decision mismatch'
    report = dev_report(d,choice,cal)
    proof = read(PROOF)
    for split, values in report['supervision'].items():
        for key,value in values.items():
            journal_key = key[0]+'_minus_'+key[2:] if key.startswith(('F_','S_')) else key
            assert value == proof[split][journal_key], (split,key,'supervision changed')
    artifacts = {SOLUTION:npz(**sol), REPORT:encode(report)+b'\n',
                 PRED:npz(**{k:d[k] for k in ('key','root','u','g','split','plans','weights')},
                          q39=scores[0], q42=scores[1], q45=scores[2], choice=choice, gate_split=d['g'] > 0)}
    fit = dict(status='PASS', source=source, artifacts={p:digest(b) for p,b in artifacts.items()},
               diagnostics=diag, rule=RULE, calibration=cal, gate_replay=digest(d['g'].tobytes()),
               fp32_score_mismatches=0, decision_mismatches=0, replayed=len(choice),
               solve={k:sol[k].tolist() for k in ('loss','mse','penalty','residual','lstsq_error','fold_error')},
               numpy=np.__version__, torch=str(torch.__version__))
    fit['signature'] = signature(fit)
    artifacts[FIT] = encode(fit)+b'\n'
    info = dict(domain='robocasa_gr1',parent=PARENT,E_sha256=E_SHA,source=source,rule=RULE,
                fit_sha256=digest(artifacts[FIT]),fit_signature=fit['signature'],shuffle=SHUFFLE,
                heads_sha256=digest(weight.numpy().tobytes()+bias.numpy().tobytes()),
                **{k:sol[k].tolist() for k in ('mu','sigma','scale','theta','raw32')},**cal)
    info['signature'] = signature(info)
    pkg = dict(weight=weight,bias=bias,eta=cal['eta'],counts=cal['counts'],parent=PARENT,signature=info['signature'])
    stream = io.BytesIO()
    torch.save(pkg,stream)
    artifacts[MODEL] = stream.getvalue()
    info['sha256'] = digest(artifacts[MODEL])
    artifacts[INFO] = encode(info)+b'\n'
    assert hashes(SOURCES) == source
    for path,data in artifacts.items():
        sealed(path,data,verify)
    print('PASS', 'clean reload' if verify else 'fit',info['signature'],len(choice),'CPU B1 decisions',
          'eta',cal['eta'],'dev mean',cal['dev_mean'],'proportions',cal['proportions'], flush=True)


def main():
    require(__debug__ and len(sys.argv) == 2 and sys.argv[1] in ('fit','verify'), 'usage: fit22.py fit|verify')
    if sys.argv[1] == 'verify':
        build(*dataset(), verify=True)
        return
    with (ROOT/'checks/budget_fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(INFO).exists():
            build(*dataset())
        subprocess.run([sys.executable, '-B', __file__, 'verify'], check=True,
                       env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        info = read(INFO)
        receipt = dict(status='PASS',signature=info['signature'],sha256=info['sha256'],
                       source=hashes([FIT,MODEL,INFO,REPORT,PRED,SOLUTION]),
                       replayed=read(FIT)['replayed'], fp32_score_mismatches=0, decision_mismatches=0)
        sealed(RELOAD, encode(receipt)+b'\n')


if __name__ == '__main__':
    main()
