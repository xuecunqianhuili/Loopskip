"""Reconstruct R13B's *consumed* global stream and finish three full cycles without a reset."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import fcntl
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'R13B'
DOMAINS = ('robocasa_gr1', 'robotwin')
BATCH = 128
SWITCH = 10850


def require(cond, why):
    if not cond:
        raise ValueError(str(why))


def read(f):
    return json.loads(f.read_bytes())


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**23), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_name('.' + path.name + '.partial')
    with tmp.open('wb') as fp:
        if isinstance(obj, np.ndarray):
            np.save(fp, obj, allow_pickle=False)
        else:
            fp.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False).encode())
        fp.flush()
        os.fsync(fp.fileno())
    signature = sha(tmp)
    if path.exists():
        require(signature == sha(path), f'different artifact {path}')
        tmp.unlink()
    else:
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return signature


def quota(sizes, n):
    total = int(sizes.sum())
    counts = sizes*n//total
    counts[np.argsort(-(sizes*n % total), kind='stable')[:n-counts.sum()]] += 1
    require(counts.sum() == n, 'sum of quotas')
    return counts


def validate(old, s, win):
    """Check all logged batches against signed R13B arrays and endpoint, including masks."""
    p = old/'plans'
    require(s['planner'] == sha(OLD/'shared/src/plan13.py'), 'R13 planner')
    require(s['steps'] == SWITCH and s['batch'] == BATCH and s['seed'] == 42 and s['H'] == 32, 'R13 shape')
    require(win.shape == (SWITCH, BATCH) and s['positions'] == win.size, 'stream size')
    require(sha(p/'index.json') == s['index'] and all(sha(p/k) == v for k,v in s['sha256'].items()), 'R13 plan')
    contract = read(old/'checks/G4.json')['identity']['contract']
    require(contract['schedule'] == s['sha256'] and contract['data_sha'] == s['index'], 'R13 contract')
    updates = old/'logs/updates.jsonl'
    rows = [json.loads(line) for line in updates.read_bytes().splitlines()]
    require(len(rows) == SWITCH, 'duplicate, malformed or missing records, reconcile manually')
    for i, row in enumerate(rows):
        require(row['step'] == row['global_step'] == i+1 and row['n'] == BATCH and row['positions'] == BATCH*(i+1), i)
        require(row['n_sc'] == win[i]['sc'].sum() == 32 and row['n_future'] == win[i]['future'].sum() > 0, i)
        require(row['batch_plan'] == s['sha256']['windows.npy'] and row['sample_key'] == digest(list(range(i*128, (i+1)*128))), i)
        require(all(math.isfinite(row[k]) and row[k] > 0 for k in ['g_main', 'g_future', 'g_head', 'delta_l2']), i)
    require(rows[-1]['checkpoint'] == read(old/'checkpoints/latest.json'), 'R13 endpoint')
    return dict(steps=len(rows), positions=sum(x['n'] for x in rows), future=sum(x['n_future'] for x in rows),
                logs_sha256=sha(updates), checkpoint=rows[-1]['checkpoint'], schedule=sha(p/'schedule.json'),
                windows_sha256=s['sha256']['windows.npy'], anchors_sha256=s['sha256']['anchors.npy'])


def random_fields(rng, w):
    w['sc'] = False
    w['sc'][::4] = True
    w['choice'] = rng.integers(0, 4, len(w), dtype='u1')
    w['u'] = rng.random(len(w), dtype='f4')
    for key in ('main_seed', 'aux_seed'):
        w[key] = rng.integers(0, 2**63-1, len(w), dtype='i8')


def recover(rng, s, oldp, prefix, labels, codes, sizes, lengths, starts):
    """Replay every RNG-consuming call in plan13.py, retaining the unused suffix in each layer."""
    n = prefix.size
    counts = quota(sizes, n)
    order = rng.permutation(np.repeat(np.arange(len(sizes)), counts))
    remainders = []
    rms = []
    for i, name in enumerate(labels):
        eps = np.flatnonzero(codes == i)
        idx = np.flatnonzero(order == i)
        q = len(idx)
        require(0 < q < sizes[i] and s['strata'][name]['draws'] == q, name)
        all_picks = rng.permutation(sizes[i])
        ends = lengths[eps].cumsum()
        ep = eps[ends.searchsorted(all_picks, side='right')]
        off = all_picks - (ends-lengths[eps])[ends.searchsorted(all_picks, side='right')]
        remainders.append((starts[ep[q:]] + off[q:]).astype('i4'))
        ep, off = ep[:q], off[:q]
        require(np.array_equal(ep, prefix['episode'][idx]) and np.array_equal(off, prefix['t'][idx]), name)
        valid = np.flatnonzero(off+s['E'] < lengths[ep])
        spread = rng.permutation(valid)
        first = rng.permutation(spread[np.unique(ep[spread], return_index=True)[1]])
        choose = np.concatenate([first, np.setdiff1d(spread, first)])[:128]
        rms.extend(idx[choose].tolist())
    require(np.array_equal(rms, np.load(oldp/'rms.npy')), 'RMS stream')
    scratch = np.zeros_like(prefix)
    random_fields(rng, scratch)
    for field in ('sc', 'choice', 'u', 'main_seed', 'aux_seed'):
        require(np.array_equal(prefix[field], scratch[field]), field)
    require(np.array_equal(rng.choice(SWITCH, 16, replace=False), s['calibration_zero_based']), 'calibration RNG')
    return counts, remainders


def extend(rng, anchors, sizes, starts, lengths, codes, used, rest):
    """Mix only the unvisited anchors of cycle 1. Exhaust every stratum before reshuffling."""
    m = int(sizes.sum())
    n = int(used.sum())
    for turn in range(1, 5):
        stop = min(turn*m, len(anchors))
        if stop == n:
            break
        counts = sizes-used if turn == 1 else quota(sizes, stop-n)
        order = rng.permutation(np.repeat(np.arange(len(sizes), dtype='i2'), counts))
        group = np.argsort(order, kind='stable')
        j = 0
        for i, count in enumerate(counts):
            if turn == 1:
                batch = rest[i]
            else:
                eps = np.flatnonzero(codes == i)
                ends = lengths[eps].cumsum()
                pick = rng.permutation(sizes[i])[:count]
                pos = ends.searchsorted(pick, side='right')
                batch = starts[eps[pos]] + pick - (ends-lengths[eps])[pos]
            require(len(batch) == count, 'stratum length')
            anchors[n + group[j:j+count]] = batch
            j += count
        require(j == stop-n, 'cycle length')
        if turn <= 3:
            require(np.all(np.bincount(anchors[stop-m:stop], minlength=m) == 1), 'repeat within traversal')
        else:
            require(np.unique(anchors[n:stop]).size == stop-n, 'duplicate overshoot')
        n = stop


def language(oldp, out, s, index, anchors):
    legacy = read(oldp/'text.json')
    require(legacy['index'] == s['index'] and legacy['shard'] == 128, 'text index')
    require(legacy['wan'] == sha(OLD.parent/'R13A/review/wan.sha256'), 'T5 identity')
    require(legacy['protocol'] == sha(ROOT.parents[1]/'third_git/LoopedWAM/src/loopedwam/data/text.py'), 'text protocol')
    for name, key in [('text_order.npy','order'), ('text_offsets.npy','offsets'), ('prompt_id.npy','input')]:
        require(legacy[key] == sha(oldp/name), name)
    prompt = np.load(oldp/'prompt_id.npy')
    order = np.load(oldp/'text_order.npy')
    offsets = np.load(oldp/'text_offsets.npy')
    require(len(prompt) == s['windows'] and len(order) == legacy['size'], 'prompt size')
    require(len(set(index['prompts'])) == len(index['prompts']) == len(offsets), 'repeated description')
    require(np.array_equal(np.unique(prompt), np.arange(len(offsets))), 'prompt range')
    require(np.array_equal(offsets[order], np.arange(len(order))), 'legacy text order')
    legacy_shards = (len(order)+127)//128
    pids = prompt[anchors]
    pending = offsets[pids[:s['windows']]] < 0
    require(not pending[:s['positions']].any(), 'old prompt gap')
    unseen = pids[:s['windows']][pending]
    new = unseen[np.sort(np.unique(unseen, return_index=True)[1])]
    if len(new):
        # Do not re-encode the last partially filled R13B block.
        start = legacy_shards * 128
        offsets[new] = start + np.arange(len(new))
        order = np.concatenate([order, np.full(start-len(order), -1, dtype='i4'), new]).astype('i4')
    require((offsets >= 0).all() and np.array_equal(order[offsets], np.arange(len(offsets))), 'unmapped prompt')
    needed = np.maximum(0, offsets[pids].reshape(-1, 128).max(1)//128 + 1 - legacy_shards)
    needed = np.maximum.accumulate(needed).astype('i4')
    ident = dict(plan=sha(oldp/'text.json'), source=sha(OLD/'shared/src/text13.py'),
                 torch=importlib.metadata.version('torch'), chunk=16)
    new_cache = digest(dict(**ident, suffix=hashlib.sha256(new.tobytes()).hexdigest(), protocol='R19B.1'))
    require((oldp.parent/'cache/text'/digest(ident)).is_dir(), 'legacy T5 shards')
    text = dict(legacy, size=len(order), prompts=len(offsets), legacy_size=legacy['size'],
                legacy_shards=legacy_shards, legacy_cache=digest(ident), legacy_order=legacy['order'],
                legacy_identity=ident, new_cache=new_cache, extra=len(new), extra_shards=(len(new)+127)//128,
                missing_windows=int(pending.sum()), order=save(out/'text_order.npy', order),
                offsets=save(out/'text_offsets.npy', offsets), needed=save(out/'text_needed.npy', needed))
    require(text['extra_shards'] == int(needed[-1]), 'final T5 shard')
    save(out/'text.json', text)
    return text


def plan(bench, out):
    old = OLD/bench
    p = old/'plans'
    s = read(p/'schedule.json')
    index = read(p/'index.json')
    win = np.load(p/'windows.npy')
    auth = validate(old, s, win)
    prefix = win.reshape(-1)
    lengths = np.asarray(index['lengths'], dtype='i8')
    ends = lengths.cumsum()
    starts = ends - lengths
    m = int(ends[-1])
    labels, codes = np.unique(index['strata'], return_inverse=True)
    sizes = np.bincount(codes, weights=lengths).astype('i8')
    require(len(codes) == len(lengths) and all(lengths > 0) and m == s['windows'], 'episode lengths')
    require(len(labels) == (100 if bench == 'robotwin' else 24), 'strata')
    require(index['revision'] == s['revision'] and s['E'] == (24 if bench == 'robotwin' else 12), 'domain')
    require(int(np.maximum(lengths-s['E'], 0).sum()) == s['valid_windows'], 'future windows')
    marks = [(i*m+127)//128 for i in (1, 2, 3)]
    total = marks[-1]*BATCH
    n = len(prefix)
    anchors = np.empty(total, dtype='i4')
    anchors[:n] = np.load(p/'anchors.npy')
    require(np.array_equal(anchors[:n], starts[prefix['episode']] + prefix['t']), 'prefix anchor')
    rng = np.random.default_rng(42)
    used, rest = recover(rng, s, p, prefix, labels, codes, sizes, lengths, starts)
    auth.update(rng_after_plan=rng.bit_generator.state, cursor=used.tolist(), verified=True)
    print('prefix verified', bench, n, 'target', marks, flush=True)
    extend(rng, anchors, sizes, starts, lengths, codes, used, rest)
    w = np.zeros(total, dtype=win.dtype)
    w[:n] = prefix
    tail = w[n:]
    tail['episode'] = ends.searchsorted(anchors[n:], side='right')
    tail['t'] = anchors[n:] - starts[tail['episode']]
    duration = lengths[w['episode']]-w['t']
    tail['valid'] = np.minimum(duration[n:], 32)
    tail['future'] = duration[n:] > s['E']
    random_fields(rng, tail)
    require(np.array_equal(w['valid'], np.minimum(duration, 32)) and np.array_equal(w['future'], duration>s['E']), 'masks')
    require(np.array_equal(w[:n], prefix) and np.all(w['sc'].reshape(-1,128).sum(1) == 32), 'prefix or SC')
    require(np.all(w['future'].reshape(-1,128).sum(1) > 0), 'futureless batch')
    strata_ids = codes[w['episode']].astype('i4')
    cursor = np.zeros((marks[-1]+1, len(labels)), dtype='i4')
    keys = np.arange(marks[-1], dtype='i4')[:, None]*len(labels) + strata_ids.reshape(-1, 128)
    cursor[1:] = np.bincount(keys.ravel(), minlength=marks[-1]*len(labels)).reshape(-1,len(labels)).cumsum(0)
    require(np.array_equal(cursor[SWITCH], used) and np.all(cursor.sum(1) == np.arange(len(cursor))*128), 'stratum cursor')
    by_mode = {'clean': np.char.endswith(labels, '/clean'), 'randomized':np.char.endswith(labels, '/randomized')} if bench=='robotwin' else {'tabletop':np.ones(len(labels),bool)}
    require(np.all(np.sum(list(by_mode.values()),axis=0)==1), 'modes')
    cover = {}
    for step in (SWITCH, SWITCH+1, SWITCH+100, *marks):
        seen = step*128
        unique = int(np.minimum(cursor[step], sizes).sum())
        require(unique == min(seen,m), 'window coverage')
        modes = {}
        for mode, mask in by_mode.items():
            sampled = int(cursor[step][mask].sum())
            distinct = int(np.minimum(cursor[step], sizes)[mask].sum())
            modes[mode] = dict(positions=sampled, unique=distinct, windows=int(sizes[mask].sum()),
                               repeat_fraction=1-distinct/sampled, episodes=int(mask[codes].sum()), strata=int(mask.sum()))
        episodes = int(np.unique(w['episode'][:seen]).size)
        require(episodes == len(lengths), 'uncovered episode')
        cover[str(step)] = dict(positions=seen, epochs=seen/m, future=int(w['future'][:seen].sum()), unique=unique,
                                coverage=unique/m, repeat_fraction=1-unique/seen, episodes=episodes, modes=modes,
                                full_passes=seen//m, cursor=cursor[step].tolist())
    strata = {}
    valid = np.bincount(strata_ids, weights=w['future'])
    for i, label in enumerate(labels):
        strata[str(label)] = dict(s['strata'][label], draws=int(cursor[-1,i]), unique=int(sizes[i]), valid_future=int(valid[i]))
    print('coverage', bench, cover[str(SWITCH)]['unique'], cover[str(marks[-1])]['unique'], flush=True)
    for name in ['index.json','prompt_id.npy','rms.npy']:
        dst = out/name
        if not dst.exists():
            dst.symlink_to(os.path.relpath(p/name, out))
        require(dst.resolve() == (p/name).resolve(), dst)
    text = language(p, out, s, index, anchors)
    hashes = dict(s['sha256'], **{'anchors.npy': save(out/'anchors.npy', anchors),
                                 'windows.npy': save(out/'windows.npy', w.reshape(-1,128)),
                                 'cursors.npy': save(out/'cursors.npy', cursor)})
    sched = dict(s, steps=marks[-1], positions=total, epochs=total/m, unique=m, repeat_fraction=1-m/total,
                 future=int(w['future'].sum()), milestones=marks, remaining_updates=marks[-1]-SWITCH,
                 prefix=auth, coverage=cover, strata=strata, stratum_order=labels.tolist(), sha256=hashes,
                 text=sha(out/'text.json'), planner=sha(Path(__file__)), numpy=np.__version__,
                 sampling='R13 replay through calibration choice, unused permutation tails, two full permutations, largest-remainder overshoot',
                 rng_end=rng.bit_generator.state)
    signature = save(out/'schedule.json', sched)
    print('PASS', bench, signature, 'extra prompts', text['extra'], 'new shards', text['extra_shards'], flush=True)


def verify(bench, out):
    s = read(out/'schedule.json')
    require(sha(out/'index.json') == s['index'] and sha(out/'text.json') == s['text'], 'plan metadata')
    require(s['planner'] == sha(Path(__file__)), 'planner changed')
    for name, expected in s['sha256'].items():
        require(sha(out/name) == expected, name)
    text = read(out/'text.json')
    for name, key in [('text_order.npy','order'), ('text_offsets.npy','offsets'), ('text_needed.npy','needed'), ('prompt_id.npy','input')]:
        require(sha(out/name) == text[key], name)
    before = np.load(OLD/bench/'plans/windows.npy', mmap_mode='r')
    after = np.load(out/'windows.npy', mmap_mode='r')
    require(np.array_equal(before, after[:SWITCH]), 'changed prefix')
    print('verified', bench, sha(out/'schedule.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bench', nargs='?', default='both', choices=(*DOMAINS, 'both'))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    for bench in DOMAINS if args.bench == 'both' else [args.bench]:
        out = ROOT/bench/'plans'
        out.mkdir(parents=True, exist_ok=True)
        with (out/'plan.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not args.verify:
                plan(bench, out)
            verify(bench, out)
