"""GR1 support for nonuniform counts of *whole* 8-sample microbatches.

The existing checkpoint contract partitions the 128 possible start indices.
The owner of a microbatch start computes that entire microbatch. No rank,
sample, or normalization weight is added. Execution uses the real NCCL world.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
from pathlib import Path

GB, MICRO = 128, 8
FLEX = (5, 6, 7)
STANDARD = (1, 2, 4, 8)
WORLD_SIZES = STANDARD + FLEX
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SEMANTICS = ('shards partition possible start indices [floor(i*128/world),floor((i+1)*128/world)); '
             'compute_shards are half-open sample ranges of complete 8-sample microbatches owned by start index')


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def shards(world):
    _check(type(world) is int and world in WORLD_SIZES, 'unsupported training world')
    return [[i*GB//world, (i+1)*GB//world] for i in range(world)]


def compute_shards(world):
    return [[(edge+MICRO-1)//MICRO*MICRO for edge in bounds] for bounds in shards(world)]


def _world(x):
    return x.get('world', x.get('contract', {}).get('world'))


def _matches(value, expected):
    return (type(value) is list and value == expected
            and all(type(pair) is list and all(type(a) is int for a in pair) for pair in value))


def validate_layout(x):
    """Supplement state19.validate, never replace its full checkpoint checks."""
    w = _world(x)
    logical = shards(w)
    if w in STANDARD:
        _check(not any(k in x for k in ('compute_shards', 'shard_semantics', 'flex_sha256')),
               'unexpected flex metadata for a standard layout')
        return True
    _check(x.get('world') == w and type(x.get('micro')) is int and x['micro'] == MICRO
           and x.get('recompute') is False and x.get('contract', {}).get('batch') == GB,
           'wrong GR1 compute configuration')
    _check(_matches(x.get('shards'), logical), 'wrong logical start-index intervals')
    _check(_matches(x.get('compute_shards'), compute_shards(w)), 'wrong compute intervals')
    _check(x.get('shard_semantics') == SEMANTICS and x.get('flex_sha256') == SOURCE_SHA256,
           'unrecognized flex implementation or layout')
    devices = x.get('devices')
    _check(type(devices) is list and len(devices) == w
           and all(type(u) is str and u.startswith('GPU-') and len(u)>4 for u in devices)
           and len(set(devices)) == w, 'missing or repeated physical GPU UUID')
    _check(type(x.get('rng')) is list and len(x['rng']) == w, 'missing physical rank RNG')
    return True


def _runtime(e):
    class FlexRuntime(e.Runtime):
        # Keep engine13.Runtime initialization, except for the partition boundaries.
        # In particular the inherited batch(), accumulate(), and close() are unchanged.
        def __init__(self, micro, recompute, model=True):
            self.dev = e.configure()
            self.rank, self.world = e.topology()
            self.micro, self.recompute = micro, recompute
            _check(self.world in FLEX and 0 <= self.rank < self.world and e.GB == GB
                   and micro == MICRO and recompute is False, 'unexpected GR1 process layout')
            e.dist.init_process_group('nccl', device_id=self.dev, timeout=timedelta(minutes=60))
            _check((e.dist.get_rank(), e.dist.get_world_size()) == (self.rank, self.world),
                   'NCCL process topology mismatch')
            self.slice = slice(*compute_shards(self.world)[self.rank])
            self.io = ThreadPoolExecutor(max_workers=1)
            self.jobs = {}
            if model:
                self.net = e.policy.build(e.BENCH, self.dev).train()
                self.lora = self.net.lora_params()
                self.head = self.net.head_params()
                self.leaves = self.lora + self.head
                self.sizes = [p.numel() for p in self.leaves]
                self.nl = sum(self.sizes[:48])
                _check(len(self.leaves) == len(set(map(id, self.leaves))) == 54 and self.nl == 1572864,
                       'LoRA registration')
                self.initial = e.hashstate(self.leaves)
                _check(len(set(e.gather(self.initial))) == 1, 'different initial weights')
                self.v = None
    return FlexRuntime


def _previous(t, r, k, old, gm, gf):
    """Replay each saved physical rank once, preserving local FP32 accumulation order."""
    if old['world'] in STANDARD:
        return t._previous(r, k, old, MICRO, gm, gf)
    main, future = t.torch.zeros_like(gm), t.torch.zeros_like(gf)
    chunks = []
    for old_rank in range(r.rank, old['world'], r.world):
        start, end = compute_shards(old['world'])[old_rank]
        sl = slice(start, end)
        entry = t.frames.prepare_cpu(k, sl, rank=0)
        _check('signature' in entry[0], 'missing signed VAE packet in topology check')
        batch = t.frames.materialize(None, r.dev, k, entry, sl, pin=False)
        del entry
        chunks.extend(t._chunks(batch, start, MICRO))
        m, f = t.torch.zeros_like(main), t.torch.zeros_like(future)
        for j in range(0, end-start, MICRO):
            inputs = {name: v[j:j+MICRO] for name, v in batch.items()}
            with t.e.policy.amp(r.dev):
                out = r.net(inputs, recompute=old['recompute'])
            m.add_(t.e.stackgrad(out['main'].sum(), r.lora))
            f.add_(t.e.stackgrad(out['future'].sum(), r.leaves))
            del out, inputs
        main.add_(m)
        future.add_(f)
        del batch, m, f
    return chunks, main, future


def _verify(t, r, b, x, k, total, gm, gf, row):
    """The topology19 gate with microbatch-aligned hashes and uneven physical shards."""
    validate_layout(x)
    old = {name: x.get(name, x['contract'].get(name)) for name in ('world', 'micro', 'recompute')}
    new = dict(world=r.world, micro=r.micro, recompute=r.recompute)
    _check(t.GB == GB and x['step'] == k and x['cursor'] == GB*k, 'global cursor')
    _check(all(q['world'] in WORLD_SIZES and q['micro'] == MICRO and q['recompute'] is False
               for q in (old, new)), 'incompatible GR1 configuration')
    _check(t.e.topology() == (r.rank, r.world) and r.slice == slice(*compute_shards(r.world)[r.rank]),
           'runtime shard mismatch')
    _check(len(x['rng']) == old['world'], 'saved RNG count')
    positions = t.pk.packet_positions(k)
    _check(positions.tolist() == list(range(k*GB, (k+1)*GB)), 'global positions')
    windows = t.pk.windows()[positions]
    nf = int(windows['future'].sum())
    _check((row['n'], row['n_sc'], row['n_future']) == (GB, 32, nf) and nf > 0, 'global counts')
    seed = t.hashstate(x['rng'][0])
    _check(all(t.hashstate(s) == seed for s in x['rng']), 'rank-dependent saved RNG')
    local = windows[r.slice]
    bits = all(t.torch.equal(b[field].cpu(), t.frames.noise(local[src]))
               for field, src in [('noise', 'main_seed'), ('aux_noise', 'aux_seed')])
    bits &= all(t.torch.equal(b[field].cpu(), t.torch.from_numpy(local[src].copy()))
                for field, src in [('choice', 'choice'), ('sc', 'sc'), ('u', 'u'), ('future_mask', 'future')])
    gathered = t.e.gather((bits, t.hashstate(t.e.rng()), t.hashstate([gm, gf, total]),
                           t._chunks(b, r.slice.start, MICRO)))
    _check(len(gathered) == r.world and all(a[:3] == (True, seed, gathered[0][2]) for a in gathered),
           'RNG or reduced gradients differ')
    chunks = [c for a in gathered for c in a[3]]
    _check([i for i, _ in chunks] == list(range(0, GB, MICRO)), 'GBS partition')
    proof = t.SOURCE / 'checks/G3.json'
    g3 = t.read(proof)
    _check(g3['status'] == 'PASS' and g3['init'] == t.SW['contract']['init']
           and g3['relative_L2'] <= g3['threshold'] == 1.e-4, 'R13B G3 proof')
    previous, main, future = _previous(t, r, k, old, gm, gf)
    parts = t.e.gather((previous, t.hashstate(t.e.rng())))
    _check(all(h == seed for _, h in parts), 'reference consumed ambient RNG')
    _check(sorted(c for p, _ in parts for c in p) == chunks, 'topology changed batch contents')
    t.e.global_sum(main).div_(GB)
    t.e.global_sum(future).div_(nf)
    merged = future * x['lam']
    merged[:r.nl].add_(main)
    diffs = dict(main=t._difference(gm, main), auxiliary_lora=t._difference(gf[:r.nl], future[:r.nl]),
                 auxiliary_head=t._difference(gf[r.nl:], future[r.nl:]), total=t._difference(total, merged))
    _check(all(d['relative_L2'] <= g3['threshold'] for d in diffs.values()),
           'topology gradient mismatch ' + repr(diffs))
    return dict(status='PASS', previous=old, current=new, changed=old != new, batch=k, gbs=GB,
                n_future=nf, rng_sha256=seed, sample_stream_sha256=t.hashstate(windows),
                chunk_size=MICRO, batch_sha256=t.hashstate(chunks), gradients_sha256=gathered[0][2],
                r13_g3_sha256=t.sha(proof), threshold=g3['threshold'], differences=diffs,
                reference='previous logical rank replay', previous_compute_shards=compute_shards(old['world']),
                compute_shards=compute_shards(r.world), shard_semantics=SEMANTICS, flex_sha256=SOURCE_SHA256)


def install(tr):
    """Opt-in at the GR1 training entry point, before train19.main constructs its Runtime."""
    import state19 as s
    import topology19 as t
    e = tr.e
    _check(__debug__ and tr.BENCH == 'robocasa_gr1' and e is s.e is t.e and s.GB == GB, 'GR1 only')
    if getattr(e, '_flex19_installed', False):
        return
    _, world = e.topology()
    shards(world)
    original_verify, original_validate = t.verify_topology, s.validate

    def verify(r, b, x, k, total, gm, gf, row):
        if r.world in STANDARD and _world(x) in STANDARD:
            return original_verify(r, b, x, k, total, gm, gf, row)
        return _verify(t, r, b, x, k, total, gm, gf, row)

    def validate(x, n):
        result = original_validate(x, n)
        validate_layout(x)
        return result

    t.verify_topology = verify
    s.validate = validate
    if world in FLEX:
        original_publish = s.publish

        def publish(path, payload, **kwargs):
            if path.parent == s.CK and path.name.startswith('update_'):
                _check(payload.get('world') == world and path.name == f"update_{payload['step']:06}.pt",
                       'unexpected online checkpoint')
                payload = dict(payload, compute_shards=compute_shards(world),
                               shard_semantics=SEMANTICS, flex_sha256=SOURCE_SHA256)
                validate_layout(payload)
            return original_publish(path, payload, **kwargs)

        s.publish = publish
        e.Runtime = _runtime(e)
    e._flex19_installed = True
