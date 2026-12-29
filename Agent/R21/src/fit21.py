"""R21 training, outcome-blind dev budget calibration, release and clean replay.

Use 'fit' once after the independent branch audit. 'verify' is read-only.
'selftest' needs only CPU and makes no deployment or training artifacts.
"""
import csv
import fcntl
import io
import json
import math
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import model16
from budget21 import BUDGETS, PARENT, SIZE, SEED, Budget, allocation, apply_heads, deck, decide


ROOT = Path(__file__).resolve().parents[1]
R17 = '../R17/weights/router.pt'
DATA = 'results/labels.npz'
SOL = 'checkpoints/fit.npz'
PRED = 'results/fit_predictions.npz'
FIT = 'checks/fit.json'
DPL = 'plans/deployment.json'
MODEL = 'weights/router.pt'
INFO = 'weights/router.json'
OFFLINE = 'results/offline.json'
TABLE = 'results/offline.csv'
LOCK = 'plans/protocol.json'
SOURCES = [LOCK, DATA, 'checks/labels.json', 'env.sh', R17, '../R17/weights/router.json',
           '../R17/plans/deployment.json', '../R17/plans/run.json', '../R16/src/model16.py',
           '../R16/src/dynamic16.py', '../R17/src/dynamic17.py'] + [
    'src/' + s + '.py' for s in ('fit21', 'budget21', 'paths21', 'dynamic21', 'check21',
                                'eval21', 'evalproto', 'old21', 'labels21')]
FLOOR = 1e-6
RIDGE = 1.
RULE = dict(
    inputs='R17 frozen SiLU output h, proposal from first maximum of Selector, raw g',
    train='train only, p(anchor)=1/(40 * roots_per_task * anchors_per_root)',
    targets=['R_F - R_A', 'R_S - R_A'], parameters=130,
    solve='weighted MSE + lambda*sum(square(non-bias coefficients)), CPU FP64 direct two-column solve',
    ridge=RIDGE, std_floor=FLOOR, deploy='FP32 folded Linear(64,1) twice, autocast and TF32 disabled',
    scores=['f_F + eta', 'max(0,g)', 'f_S - eta'], tie=[42,39,45],
    standard='B iff raw R17 g > 0 else A',
    calibration='dev scores and request multiplicity only, min (abs(n45-n39),abs(eta),eta) over FP32',
    degenerate='retain fitted decisions and report, no balancing or retraining')
SHUFFLE = dict(seed=SEED, size=SIZE, budgets=list(BUDGETS), apportionment='largest remainder, ties 39 then 42 then 45',
               key='UTF-8 compact JSON [21042,"suite/task_id/init_id"]',
               random='NumPy PCG64, big-endian SHA256 integer seed, shuffle ascending array once per episode',
               index='zero-based active request index, no padding draws')


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(b):
    return sha256(b).hexdigest()


def canonical(obj):
    return digest(encode(obj).rstrip())


def hashes(paths):
    return {str(p): digest(Path(p).read_bytes()) for p in paths}


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write(path, data):
    p = Path(path).resolve()
    assert p.is_relative_to(ROOT)
    if p.exists():
        assert p.read_bytes() == data, ('existing immutable artifact differs', path)
        return
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name('.' + p.name + '.' + uuid4().hex)
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_bytes() == data
    os.replace(tmp, p)
    fd = os.open(p.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_npz(path, **d):
    stream = io.BytesIO()
    np.savez(stream, **d)
    write(path, stream.getvalue())


def dataset():
    assert __debug__ and Path.cwd() == ROOT and ROOT.name == 'R21'
    source = hashes(SOURCES)
    assert source[R17] == PARENT == read('../R17/plans/deployment.json')['router_sha256']
    assert read('../R17/weights/router.json')['lambda'] == RIDGE
    proof = read('checks/labels.json')
    assert proof['status'] == 'PASS' and proof['signature'] == canonical({k:v for k,v in proof.items() if k != 'signature'})
    assert source[DATA] == proof['files'][DATA], 'unsigned labels'
    lock = read(LOCK)
    assert lock['signature'] == canonical(lock['spec']) and lock['spec']['reference']['router_sha256'] == PARENT
    d = arrays(DATA)
    n = len(d['g'])
    assert n == len(set(d['branch_key'])) == len(set(zip(d['root_key'], d['step'])))
    assert d['h'].shape == (n, 64) and d['h'].dtype == d['g'].dtype == np.float32
    assert np.isfinite(d['h']).all() and np.isfinite(d['g']).all()
    assert np.isin(d['u'], range(1, 21)).all() and np.isin(d['slot'], range(4)).all()
    assert np.issubdtype(d['plans'].dtype, np.integer) and (d['plans'] > 0).all()
    assert np.isin(d['split'], ['train', 'dev']).all()
    for k in ('R_A','R_B','R_F','R_S'):
        assert np.isin(d[k], [0,1]).all()
        d[k] = d[k].astype(np.int64)
    for split, per_task in (('train', 48), ('dev', 16)):
        use = d['split'] == split
        roots = d['root_key'][use]
        by_key = dict(zip(roots, zip(d['suite'][use], d['task'][use])))
        tasks = Counter(by_key.values())
        assert len(tasks) == 40 and set(tasks.values()) == {per_task}
        assert all(by_key[r] == (s, t) for r,s,t in zip(roots,d['suite'][use],d['task'][use]))
        nr = Counter(roots)
        assert 1 <= min(nr.values()) <= max(nr.values()) <= 3
        weights = np.array([1. / (40 * per_task * nr[r]) for r in roots])
        assert np.array_equal(d['q'][use], weights) and abs(math.fsum(weights) - 1.) < 1e-14
    assert len(set(d['root_key'])) == 40 * (48 + 16)
    return d, source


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
def replay(d, solution=None, deployed=False):
    """Evaluate in original B4 slots. Padded rows never enter the calibration."""
    assert torch.cuda.device_count() == 1 and 'A800' in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    router = model16.load_router(MODEL if deployed else R17, 'cuda')
    if deployed:
        budget = Budget(MODEL, 'cuda')
        score = budget.score
    else:
        weight, bias = (x.cuda() for x in heads(solution['raw32']))
        def score(h, g):
            return apply_heads(weight, bias, h, g, 0.)
    _, group = np.unique(np.column_stack((d['wave'], d['step'])), axis=0, return_inverse=True)
    group = group.reshape(-1)
    slot = d['slot']
    assert len(set(zip(group, slot))) == len(slot)
    batch = np.zeros((int(group.max()) + 1, 4, 64), dtype=np.float32)
    batch[group, slot] = d['h']
    outputs = []
    with torch.autocast('cuda', enabled=False):
        for h in torch.from_numpy(batch).cuda().unbind(0):
            g = router.gate[2](h)[:, 0]
            f, std, s, chosen = score(h, g)
            outputs.append(torch.stack((g, f, std, s, chosen.float()), 1))
    scores = torch.stack(outputs).cpu().numpy()[group, slot]
    assert np.isfinite(scores).all()
    g, fast, q42, slow, chosen = scores.T
    assert g.tobytes() == d['g'].tobytes(), ('R17 Gate replay drift', np.max(abs(g - d['g'])))
    assert np.array_equal(q42, np.maximum(0, g))
    assert np.array_equal(chosen, predict(fast, q42, slow, budget.eta if deployed else 0.))
    meta = dict(b4_groups=len(batch), rows=len(g), R17_gate_bytes=digest(g.tobytes()),
                R17_gate_equal=True, device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=str(torch.version.cuda), numpy=np.__version__, tf32=torch.backends.cuda.matmul.allow_tf32)
    return (fast, q42, slow), chosen.astype(np.int64), meta


def diagnostics(d, sol, scores, choice, calibration):
    x = d['h'].astype(np.float64)
    pred64 = ((x - sol['mu']) / sol['scale']) @ sol['theta'][:-1] + sol['theta'][-1]
    fast, std, slow = scores
    eta = calibration['eta']
    choice64 = predict(pred64[:, 0], std.astype(np.float64), pred64[:, 1], eta)
    delta = np.abs(pred64 - np.column_stack((fast, slow)))
    assert np.isfinite(delta).all() and delta.max() < 1e-6
    top = np.sort(np.column_stack((fast + np.float32(eta), std, slow - np.float32(eta))), axis=1)
    margin = top[:, 2] - top[:, 1]
    flips = choice != choice64
    # A closest-to-zero FP32 plateau boundary can change a single FP64 tie.
    # Every flip must be explainable by the actual measured rounding error.
    adj = np.column_stack((fast + np.float32(eta), slow - np.float32(eta)))
    error = abs(adj - (pred64 + [eta, -eta])).max(axis=1)
    assert (margin[flips] <= 2 * error[flips] + 1e-13).all()
    out = {}
    for name in ('train', 'dev'):
        mask = d['split'] == name
        out[name] = dict(anchors=int(mask.sum()), roots=len(set(d['root_key'][mask])),
                         max_abs=delta[mask].max(axis=0).tolist(), mean_abs=delta[mask].mean(axis=0).tolist(),
                         fp64_vs_fp32_flips=int(flips[mask].sum()),
                         fp64_vs_fp32_flip_keys=d['branch_key'][mask & flips].tolist(),
                         fp32_ties=int((margin[mask] == 0).sum()),
                         budget_counts=[int((choice[mask] == b).sum()) for b in BUDGETS],
                         R17_B_count=int((d['g'][mask] > 0).sum()),
                         target_nonzero=[int(np.count_nonzero(d[k][mask] != d['R_A'][mask]))
                                         for k in ('R_F', 'R_S')])
    return out


def offline(d, choice, calibration):
    """Outcomes become available to reporting only after the sole eta is chosen."""
    a, b, f, s = (d[k] for k in ('R_A','R_B','R_F','R_S'))
    standard = np.where(d['g'] > 0, b, a)
    if 'R_42' in d:
        assert np.array_equal(standard, d['R_42'])
    actual = np.where(choice == 39, f, np.where(choice == 45, s, standard))
    fixed = np.column_stack((f, standard, s))
    methods = dict(P42=a, Proposal=b, Fast39=f, R17=standard, Slow45=s, Adaptive=actual,
                   Oracle3=fixed.max(axis=1), Oracle4=np.maximum.reduce([a,b,f,s]))
    out = dict(note='One intervention and P42 continuation. Dev used for R17 selection and eta calibration. '
                    'Oracle3 and Oracle4 are retrospective per-anchor references only. '
                    'ShuffleExpected matches Adaptive proportions in that split and weighting. '
                    'ShuffleDeckExpected uses the rounded deployment proportions. Gains are fractions.')
    rows = []
    for name in ('train', 'dev'):
        m = d['split'] == name
        out[name] = {}
        for unit in ('root', 'request'):
            w = d['q'][m] if unit == 'root' else d['plans'][m] / int(d['plans'][m].sum())
            assert abs(math.fsum(w) - 1.) < 1e-14
            rates = np.array([math.fsum(w[choice[m] == c]) for c in BUDGETS])
            if name == 'dev' and unit == 'request':
                assert np.allclose(rates, calibration['proportions'], atol=1e-14, rtol=0)
            table = out[name][unit] = {}
            for method, outcome in dict(methods, ShuffleExpected=fixed @ rates,
                                        ShuffleDeckExpected=fixed @ (np.array(calibration['counts']) / SIZE)).items():
                summary = dict(success=math.fsum(w * outcome[m]), gain_A=math.fsum(w * (outcome[m] - a[m])),
                               gain_42=math.fsum(w * (outcome[m] - standard[m])))
                table[method] = summary
                rows.append(dict(split=name, weighting=unit, method=method, **summary))
            assert table['Oracle3']['gain_42'] >= table['Adaptive']['gain_42'] - 1e-14
            assert table['Oracle4']['gain_42'] >= table['Oracle3']['gain_42'] - 1e-14
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out, buf.getvalue().encode()


def train(d):
    m = d['split'] == 'train'
    y = np.column_stack((d['R_F'][m] - d['R_A'][m], d['R_S'][m] - d['R_A'][m]))
    return solve(d['h'][m], d['q'][m], y)


def release(d, source):
    sol = train(d)
    scores, _, device = replay(d, sol)
    dev = d['split'] == 'dev'
    cal = calibrate(*(a[dev] for a in scores), d['plans'][dev])
    choices = predict(*scores, cal['eta'])
    # Confirm torch FP32 score addition and tie order before serialization.
    _, check = decide(*(torch.from_numpy(a.copy()).cuda() for a in (scores[0], d['g'], scores[2])), cal['eta'])
    assert np.array_equal(check.cpu().numpy(), choices)
    stats = diagnostics(d, sol, scores, choices, cal)
    report, table = offline(d, choices, cal)
    write_npz(SOL, **sol)
    write_npz(PRED, branch_key=d['branch_key'], g=d['g'], u=d['u'], q39=scores[0], q42=scores[1], q45=scores[2],
              plans=d['plans'], choice=choices, proposal_accepted=d['g'] > 0, split=d['split'])
    write(OFFLINE, encode(report))
    write(TABLE, table)
    fit = dict(status='PASS', source=source, rule=RULE, device=device, diagnostics=stats,
               calibration=cal, files=hashes([SOL,PRED,OFFLINE,TABLE]),
               solve={k: sol[k].tolist() for k in ('loss','mse','penalty','lstsq_error','residual','fold_error')})
    fit['signature'] = canonical(fit)
    write(FIT, encode(fit))
    base = torch.load(R17, map_location='cpu', weights_only=True)
    weight, bias = heads(sol['raw32'])
    assert weight.numel() + bias.numel() == 130
    plan = dict(task='R21', source={**source, **fit['files'], **hashes([FIT])}, parent_sha256=PARENT,
                predecessor=base['signature'], fit_signature=fit['signature'], shuffle=SHUFFLE, **cal,
                rule=RULE, head_order=['Fast39', 'Slow45'],
                budget_sha256=digest(weight.numpy().tobytes() + bias.numpy().tobytes()),
                protocol=dict(base['protocol'], case='R21', action_blocks=list(BUDGETS)))
    plan['signature'] = canonical(plan)
    pkg = dict(base, protocol=plan['protocol'], fit_signature=fit['signature'], signature=plan['signature'],
               budget_parent=PARENT, budget_weight=weight, budget_bias=bias, budget_eta=cal['eta'],
               budget_counts=cal['counts'])
    stream = io.BytesIO()
    torch.save(pkg, stream)
    data = stream.getvalue()
    plan['router_sha256'] = digest(data)
    info = dict(plan, sha256=plan['router_sha256'], pair=base['pair'], router_code=source['../R16/src/model16.py'],
                mu=sol['mu'].tolist(), sigma=sol['sigma'].tolist(), scale=sol['scale'].tolist(),
                theta=sol['theta'].tolist(), raw32=sol['raw32'].tolist())
    assert source == hashes(SOURCES)
    write(MODEL, data)
    write(INFO, encode(info))
    write(DPL, encode(plan))
    print('Frozen R21', plan['signature'], 'eta', cal['eta'], 'mean', cal['dev_mean'],
          'active dev frequencies', cal['proportions'], 'deck', cal['counts'], flush=True)


def verify():
    d, source = dataset()
    plan = read(DPL)
    assert plan['signature'] == canonical({k:v for k,v in plan.items() if k not in ('signature','router_sha256')})
    assert plan['source'] == hashes(plan['source']) and all(plan['source'][k] == v for k,v in source.items())
    assert plan['router_sha256'] == hashes([MODEL])[MODEL] and plan['shuffle'] == SHUFFLE
    info = read(INFO)
    assert all(info[k] == v for k,v in plan.items())
    fit = read(FIT)
    assert fit['signature'] == plan['fit_signature'] == canonical({k:v for k,v in fit.items() if k != 'signature'})
    assert fit['source'] == source and fit['rule'] == RULE and fit['status'] == 'PASS'
    parent = model16.load_router(R17, 'cpu')
    child = model16.load_router(MODEL, 'cpu')
    assert set(parent.state_dict()) == set(child.state_dict())
    for name, value in child.state_dict().items():
        assert torch.equal(value, parent.state_dict()[name]), ('R17 changed', name)
    budget = Budget(MODEL, 'cpu')
    sol, pred = arrays(SOL), arrays(PRED)
    recomputed = train(d)
    for k, arr in sol.items():
        assert np.allclose(arr, recomputed[k], atol=2e-13, rtol=2e-12), k
    weight, bias = heads(recomputed['raw32'])
    assert torch.equal(weight, budget.weight) and torch.equal(bias, budget.bias)
    assert plan['budget_sha256'] == digest(weight.numpy().tobytes() + bias.numpy().tobytes())
    assert all(np.array_equal(sol[k], np.asarray(info[k])) for k in ('mu', 'sigma', 'scale', 'theta', 'raw32'))
    assert all(np.array_equal(d[k], pred[k]) for k in ('g','u','plans','branch_key','split'))
    scores, choice, _ = replay(d, deployed=True)
    for name, value in zip(('q39','q42','q45'), scores):
        assert value.tobytes() == pred[name].tobytes(), ('reload mismatch', name)
    assert np.array_equal(choice, pred['choice']) and np.array_equal(d['g'] > 0, pred['proposal_accepted'])
    dev = d['split'] == 'dev'
    cal = calibrate(*(a[dev] for a in scores), d['plans'][dev])
    assert fit['calibration'] == cal and all(plan[k] == v for k,v in cal.items())
    assert diagnostics(d, sol, scores, choice, cal) == fit['diagnostics']
    report, table = offline(d, choice, cal)
    assert read(OFFLINE) == report and Path(TABLE).read_bytes() == table
    print('Clean process reproduced frozen R17 tensors, FP32 B4 scores and all', len(choice),
          'budget decisions. Signature', plan['signature'], flush=True)


def fit():
    with Path('run/fit21.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not Path(DPL).exists():
            release(*dataset())
        subprocess.run([sys.executable, '-B', __file__, 'verify'], check=True)
        plan = read(DPL)
        receipt = dict(status='PASS', signature=plan['signature'], router_sha256=plan['router_sha256'],
                       source=hashes([DPL, MODEL, INFO, FIT]), replayed=int(len(arrays(PRED)['g'])),
                       fp32_score_mismatches=0, decision_mismatches=0)
        write('checks/reload.json', encode(receipt))


def selftest():
    """CPU-only unit checks. No simulation, official episodes, or saved weights."""
    rng = np.random.default_rng(21042)
    z = np.zeros(5, dtype=np.float32)
    fast, slow = z.copy(), z.copy()
    fast[1:4] = [1, 1, 2]
    slow[1:4] = [1, 2, 1]
    g = np.array([-1, 0, -1, 2, 1], np.float32)
    assert decide(*map(torch.from_numpy, (fast, g, slow)), 0.)[1].tolist() == [42, 39, 45, 42, 42]
    for i, bad in enumerate((np.nan, np.inf, -np.inf)):
        v = [torch.zeros(1) for _ in range(3)]
        v[i][0] = bad
        assert decide(*v, 0.)[1].item() == -1
    assert calibrate(z, z, z, np.arange(1,6))['eta'] == 0.
    # Enumerate a fine grid of consecutive FP32 subnormals. Every transition in
    # these examples is strictly inside the searched grid, including direct 45→39 jumps.
    unit = np.nextafter(np.float32(0), np.float32(1))
    grid = np.arange(-100, 101, dtype=np.float32) * unit
    for _ in range(100):
        q = rng.integers(-40, 41, (3, 25)).astype(np.float32) * unit
        q[1] = np.maximum(q[1], 0)
        weights = rng.integers(1, 20, 25)
        table = np.stack([q[1] + np.zeros((len(grid), 1), np.float32),
                          q[0] + grid[:,None], q[2] - grid[:,None]], axis=-1)
        result = np.array([0, -1, 1])[table.argmax(axis=-1)] @ weights
        best = min(zip(abs(result), abs(grid), grid))
        cal = calibrate(*q, weights)
        assert best[2] == cal['eta']
    h = rng.standard_normal((128, 64)).astype(np.float32)
    h[:, 6] = 1
    y = rng.integers(-1, 2, (128, 2))
    y[:, 1] = 1
    w = np.linspace(1, 4, num=len(h))
    w /= w.sum()
    sol = solve(h, w, y)
    assert sol['scale'][6] == FLOOR and np.allclose(sol['raw32'][:,1], np.eye(65)[:,64], atol=1e-8)
    zeros = solve(h, w, np.zeros_like(y))
    assert not np.any(zeros['raw32'])
    wg, bias = heads(sol['raw32'])
    g = torch.linspace(-1., 1., len(h))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for n in (1, 4):
            a, b, c, chosen = apply_heads(wg, bias, torch.from_numpy(h[:n]), g[:n], .125)
            assert a.dtype == b.dtype == c.dtype == torch.float32
            assert np.array_equal(chosen.numpy(), predict(a.numpy(), b.numpy(), c.numpy(), .125))
            assert np.allclose(np.stack([a.numpy(), c.numpy()], 1),
                               h[:n] @ sol['raw64'][:-1] + sol['raw64'][-1], atol=1e-6)
    key = 'sample/7/22'
    counts = allocation([1,1,1])
    assert counts == (3334,3333,3333)
    before_torch, before_np = torch.random.get_rng_state(), np.random.get_state()
    stream = deck(key, counts)
    assert np.array_equal(stream, deck(key, counts)) and not np.array_equal(stream, deck('sample/7/21', counts))
    assert [int((stream == b).sum()) for b in BUDGETS] == list(counts)
    assert torch.equal(before_torch, torch.random.get_rng_state())
    assert all(np.array_equal(a,b) for a,b in zip(before_np, np.random.get_state()))
    print('PASS CPU synthetic ridge, biases, variance floor, exact FP32 ties and 100 exhaustive calibration cases, '
          'nonfinite sentinel, B1/B4, largest remainders and independent reproducible decks.')


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 2
    {'fit':fit, 'verify':verify, 'selftest':selftest}[sys.argv[1]]()
