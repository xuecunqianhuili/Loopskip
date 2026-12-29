"""Immutable R13 text shards, augmented in order of first new use. BENCH selects the domain."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = os.environ['BENCH']
if BENCH not in ('robotwin', 'robocasa_gr1'):
    raise ValueError(BENCH)
OLD = ROOT.parents[1] / 'R13B'
SRC = OLD / 'shared/src'
REPO = ROOT.parents[2]
D = ROOT / BENCH
P = D / 'plans'
R = D / 'run'
BASE = OLD / BENCH
CHUNK = 128


def require(test, msg):
    if not test:
        raise ValueError(str(msg))


def read(p):
    return json.loads(p.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**23), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}')
    with tmp.open('x') as f:
        json.dump(obj, f, sort_keys=True, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity():
    return dict(plan=sha(BASE / 'plans/text.json'), source=sha(SRC / 'text13.py'),
                torch=importlib.metadata.version('torch'), chunk=16)


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_ctime_ns, s.st_size]


def audit():
    """Once-only byte check of every legacy shard. Cache stamps permit cheap mmap validation."""
    import torch
    prior = BASE / 'plans'
    meta = read(prior / 'text.json')
    order = np.load(prior / 'text_order.npy')
    require(sha(prior / 'text_order.npy') == meta['order'] and sha(prior / 'index.json') == meta['index'], 'old order')
    prompts = read(prior / 'index.json')['prompts']
    dest = BASE / 'cache/text' / digest(identity())
    records = {}
    total = (meta['size'] + 127) // 128
    for k in range(total):
        f = dest / f'{k:06}.pt'
        start = stamp(f)
        seal = read(f.with_suffix('.ok'))
        require(start[-1] == seal['nbytes'] and sha(f) == seal['sha256'] and start == stamp(f), f)
        x = torch.load(f, map_location='cpu', mmap=True, weights_only=False)
        ids = order[k*CHUNK:(k+1)*CHUNK]
        require(x['plan'] == meta['order'] and np.array_equal(x['id'], ids), f)
        require(x['words'] == digest([prompts[i] for i in ids]), f)
        require(x['packed'].dtype == torch.bfloat16 and x['packed'].shape == (int(x['ends'][-1]), 4096), f)
        require(torch.equal(x['mask'].sum(1).cumsum(0), x['ends']), f)
        records[k] = dict(stamp=start, sha256=seal['sha256'])
        if (k+1) % 256 == 0:
            print('verified', k+1, '/', total, flush=True)
    report = dict(legacy=dest.name, shards=total, prompts=len(order), records=records)
    atomic(P / 'legacy_text_audit.json', report)
    print('PASS', BENCH, dest.name, total, len(order), flush=True)


@lru_cache(1)
def config():
    meta = read(P / 'text.json')
    for name, key in [('text_order.npy', 'order'), ('text_offsets.npy', 'offsets'), ('text_needed.npy', 'needed')]:
        require(sha(P / name) == meta[key], name)
    require(digest(identity()) == meta['legacy_cache'] and meta['domain'] == BENCH, 'legacy cache identity')
    return meta


@lru_cache(1)
def legacy():
    p = P / 'legacy_text_audit.json'
    if not p.exists():
        return {}
    info = read(p)
    require(info['legacy'] == config()['legacy_cache'], 'legacy stamp table')
    return info['records']


def extra_dir():
    return D / 'cache/text' / config()['new_cache']


def extra_file(k):
    return extra_dir() / f'{k:06}.pt'


@lru_cache(1)
def need_array():
    config()
    return np.load(P / 'text_needed.npy', mmap_mode='r')


def needed(k):
    """Minimum number of extra shards committed before zero-based step k."""
    return int(need_array()[k])


def ready(k):
    n = needed(k)
    return n == 0 or extra_file(n-1).with_suffix('.ok').is_file()


@lru_cache(1)
def offsets():
    config()
    return np.load(P / 'text_offsets.npy', mmap_mode='r')


@lru_cache(1)
def order():
    config()
    return np.load(P / 'text_order.npy', mmap_mode='r')


verified = {}


def checked_block(path, index, expected, old):
    import torch
    seal = read(path.with_suffix('.ok'))
    before = stamp(path)
    require(before[-1] == seal['nbytes'], path)
    mark = dict(stamp=before, sha256=seal['sha256'])
    old_mark = legacy().get(str(index)) if old else None
    if old_mark:
        require(old_mark['sha256'] == seal['sha256'], path)
    if old_mark != mark and verified.get(path) != mark:
        require(sha(path) == seal['sha256'], path)
        verified[path] = mark
    x = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    require(before == stamp(path), path)
    require(x['plan'] == expected and np.array_equal(x['id'], order()[index*128:(index+1)*128][:len(x['id'])]), path)
    limit = config()['legacy_size'] if old else config()['size']
    require(len(x['id']) == min(128, limit-index*128), path)
    return x


@lru_cache(maxsize=192)
def block(index):
    meta = config()
    if index < meta['legacy_shards']:
        path = BASE / 'cache/text' / meta['legacy_cache'] / f'{index:06}.pt'
        return checked_block(path, index, meta['legacy_order'], True)
    path = extra_file(index - meta['legacy_shards'])
    if not path.with_suffix('.ok').is_file():
        raise FileNotFoundError(f'additional robotwin language shard pending {path}')
    return checked_block(path, index, meta['order'], False)


def features(ids):
    import torch
    context = torch.zeros((len(ids), 128, 4096), dtype=torch.bfloat16)
    mask = torch.empty((len(ids), 128), dtype=torch.bool)
    for j, off in enumerate(offsets()[ids]):
        require(off >= 0, 'prompt omitted')
        k, i = divmod(int(off), 128)
        data = block(k)
        require(data['id'][i] == ids[j], 'wrong prompt')
        a = int(data['ends'][i-1]) if i else 0
        b = int(data['ends'][i])
        mask[j] = data['mask'][i]
        context[j, mask[j]] = data['packed'][a:b]
    return context, mask


def reconcile():
    """Recover a committed shard whose writer exited before updating run/text.json."""
    meta = config()
    total = meta['extra_shards']
    if not total:
        return 0
    progress = R/'text.json'
    past = read(progress) if progress.exists() else {}
    written = int(past.get('written', 0))
    if past:
        require(past['signature'] == meta['new_cache'] and past['total'] == total, 'stale T5 cursor')
    n = 0
    while n < total:
        path = extra_file(n)
        seal = path.with_suffix('.ok')
        if not seal.exists():
            break
        info = read(seal)
        require(info['nbytes'] == path.stat().st_size and (n < written or info['sha256'] == sha(path)), path)
        n += 1
    require(n >= written, 'missing committed text shard')
    if n != written:
        atomic(progress, dict(past, written=n, total=total, signature=meta['new_cache'], recovered_utc=time.time()))
    return n


def run(limit, resident):
    import torch
    from storage13 import configure, loadpt, WAN, publish, stamp as beijing, gpu_meta, tensor_hash
    from loopedwam.models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder

    meta = config()
    total = meta['extra_shards']
    target = min(total, limit) if limit is not None else total
    require(target >= 0, 'negative shard count')
    start = reconcile()
    if target <= start or (R/'text.release').exists():
        print(BENCH, 'extra shards', start, 'of', total, flush=True)
        return
    require(sha(P/'index.json') == meta['index'] and sha(ROOT.parents[1]/'R13A/review/wan.sha256') == meta['wan'], 'T5 input')
    require(sha(REPO/'third_git/LoopedWAM/src/loopedwam/data/text.py') == meta['protocol'], 'text protocol')
    require(read(P/'schedule.json')['text'] == sha(P/'text.json'), 'T5 plan')
    ids = order()[meta['legacy_shards']*128:]
    require(ids.size == meta['extra'] and (ids >= 0).all(), 'T5 suffix')
    dev = configure()
    prompts = read(P/'index.json')['prompts']
    tokenizer = HuggingfaceTokenizer(str(WAN/'google/umt5-xxl'), seq_len=128, clean='whitespace')
    with torch.device('meta'):
        net = WanTextEncoder()
    state = loadpt(WAN/'models_t5_umt5-xxl-enc-bf16.pth')
    net.load_state_dict(state, strict=True, assign=True)
    net.requires_grad_(False).eval()
    require(not net.shared_pos and all(x.dtype == torch.bfloat16 for x in net.parameters()), 'unexpected T5')
    if resident:
        net.blocks.to(dev)
        net.norm.to(dev)

    # Match R13B text13.py: exact BF16 embedding gather, batches of 16, native forward recheck.
    def stream(layer, hooks):
        source = layer.state_dict()

        def before(module, args):
            module.to(dev)

        def after(module, args, output):
            module.load_state_dict(source, strict=True, assign=True)

        hooks.extend([layer.register_forward_pre_hook(before), layer.register_forward_hook(after)])

    t0 = time.monotonic()
    samples = 0
    with torch.no_grad():
        for k in range(start, target):
            if (R/'text.release').exists():
                return
            indices = ids[k*128:(k+1)*128].copy()
            words = [prompts[i] for i in indices]
            tokens, mask = tokenizer(words, return_mask=True, add_special_tokens=True)
            x = net.dropout(net.token_embedding(tokens)).to(dev)
            m = mask.bool().to(dev)
            for layer in [*net.blocks, net.norm]:
                if not resident:
                    cpu = layer.state_dict()
                    layer.to(dev)
                for j in range(0, len(x), 16):
                    sl = slice(j, j+16)
                    z = layer(x[sl], m[sl], pos_bias=None) if layer is not net.norm else layer(x[sl])
                    x[sl].copy_(z)
                if not resident:
                    layer.load_state_dict(cpu, strict=True, assign=True)
            x = net.dropout(x)
            require(torch.isfinite(x).all().item() and m.any(dim=1).all().item(), 'nonfinite text')
            if k == start:
                hooks = []
                if not resident:
                    for layer in [*net.blocks, net.norm]:
                        stream(layer, hooks)
                hooks.append(net.token_embedding.register_forward_hook(lambda _, args, out: out.to(dev)))
                try:
                    ref = net(tokens[:16], m[:16])
                finally:
                    for handle in hooks:
                        handle.remove()
                require(torch.equal(x[:16].view(torch.int16), ref.view(torch.int16)), 'native text differs')
                atomic(D/'checks'/f'extra_reference_{k:06}.json',
                       dict(byte_equal=True, context=tensor_hash(ref), ids=indices[:16].tolist(), plan=meta['order'],
                            shape=list(ref.shape), resident=resident, utc=time.time(), **gpu_meta()))
            payload = dict(id=indices, words=digest(words), plan=meta['order'], mask=mask.bool(),
                           ends=mask.sum(1).cumsum(0).cpu(), packed=x[m].cpu().contiguous())
            publish(extra_file(k), payload, verify=False)
            samples += len(words)
            elapsed = time.monotonic()-t0
            report = dict(written=k+1, total=total, signature=meta['new_cache'], per_s=samples/elapsed,
                          wall_s=elapsed, resident=resident, beijing=beijing(), **gpu_meta())
            atomic(R/'text.json', report)
            if k%10 == 0 or k+1 == target:
                print(BENCH, report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resident', action='store_true')
    parser.add_argument('--shards', type=int, help='stop after this many total extra shards')
    parser.add_argument('--audit', action='store_true', help='only verify all original shards on CPU')
    parser.add_argument('--sync', action='store_true', help='reconcile the durable extra shard cursor on CPU')
    args = parser.parse_args()
    if args.audit:
        return audit()
    R.mkdir(parents=True, exist_ok=True)
    with (R/'extra.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.sync:
            print('extra committed', reconcile(), flush=True)
            return
        run(args.shards, args.resident)


if __name__ == '__main__':
    main()
