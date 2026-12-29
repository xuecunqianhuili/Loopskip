"""Check a proposed training topology on one restored batch before opt.update.

Uses only the signed packet that Runtime.batch has already encoded. There is no
second model, optimizer step, cursor advance or change to the process group.
"""
import torch
import frames13 as frames
from state19 import GB, SOURCE, SW, e, hashstate, pk, read, require, sha


def _chunks(batch, start, width):
    """Hash aligned pieces so shard boundaries cannot conceal a reordered input."""
    n = len(batch['sc'])
    require(n % width == 0 and all(len(v) == n for v in batch.values()), 'invalid shard')
    return [(start + j, hashstate({k: v[j:j + width] for k, v in batch.items()}))
            for j in range(0, n, width)]


def _previous(r, k, old, width, gm, gf):
    """Replay complete previous logical ranks, including their FP32 summation order."""
    main, future = torch.zeros_like(gm), torch.zeros_like(gf)
    chunks = []
    length = GB // old['world']
    for rank in range(r.rank, old['world'], r.world):
        sl = slice(rank * length, (rank + 1) * length)
        entry = frames.prepare_cpu(k, sl, rank=0)
        require('signature' in entry[0], 'missing signed VAE packet in topology check')
        batch = frames.materialize(None, r.dev, k, entry, sl, pin=False)
        del entry
        chunks.extend(_chunks(batch, sl.start, width))
        m, f = torch.zeros_like(main), torch.zeros_like(future)
        for j in range(0, length, old['micro']):
            inputs = {name: v[j:j + old['micro']] for name, v in batch.items()}
            with e.policy.amp(r.dev):
                out = r.net(inputs, recompute=old['recompute'])
            m.add_(e.stackgrad(out['main'].sum(), r.lora))
            f.add_(e.stackgrad(out['future'].sum(), r.leaves))
            del out, inputs
        main.add_(m)
        future.add_(f)
        del batch, m, f
    return chunks, main, future


def _difference(current, reference):
    delta = current - reference
    return dict(relative_L2=float(delta.norm() / reference.norm().clamp_min(1e-30)),
                max_abs=float(delta.abs().max()))


def verify_topology(r, b, x, k, total, gm, gf, row):
    """All ranks call this during the isolated gate, after Runtime.accumulate."""
    old = {name: x.get(name, x['contract'].get(name)) for name in ('world', 'micro', 'recompute')}
    new = dict(world=r.world, micro=r.micro, recompute=r.recompute)
    require(GB == 128 and x['step'] == k and x['cursor'] == k * GB, 'global cursor')
    for shape in (old, new):
        require(shape['world'] in (1, 2, 4, 8) and GB % (shape['world'] * shape['micro']) == 0,
                'non-integral topology')
    require(len(x['rng']) == old['world'], 'saved RNG count')
    width = GB // max(old['world'], r.world)
    positions = pk.packet_positions(k)
    require(positions.tolist() == list(range(k * GB, (k + 1) * GB)), 'global positions')
    windows = pk.windows()[positions]
    nf = int(windows['future'].sum())
    require((row['n'], row['n_sc'], row['n_future']) == (GB, 32, nf) and nf > 0, 'global counts')
    seed = hashstate(x['rng'][0])
    require(all(hashstate(s) == seed for s in x['rng']), 'rank-dependent saved RNG')
    local = windows[r.slice]
    bits = all(torch.equal(b[field].cpu(), frames.noise(local[src]))
               for field, src in [('noise', 'main_seed'), ('aux_noise', 'aux_seed')])
    bits &= all(torch.equal(b[field].cpu(), torch.from_numpy(local[src].copy()))
                for field, src in [('choice', 'choice'), ('sc', 'sc'), ('u', 'u'), ('future_mask', 'future')])
    shards = e.gather((bits, hashstate(e.rng()), hashstate([gm, gf, total]),
                       _chunks(b, r.slice.start, width)))
    require(all(q[:3] == (True, seed, shards[0][2]) for q in shards), 'RNG or reduced gradients differ')
    chunks = [chunk for q in shards for chunk in q[3]]
    require([a for a, _ in chunks] == list(range(0, GB, width)), 'GBS partition')
    proof = SOURCE / 'checks/G3.json'
    g3 = read(proof)
    require(g3['status'] == 'PASS' and g3['init'] == SW['contract']['init']
            and g3['relative_L2'] <= g3['threshold'], 'R13B G3 proof')
    evidence = dict(previous=old, current=new, changed=old != new, batch=k, gbs=GB, n_future=nf,
                    rng_sha256=seed, sample_stream_sha256=hashstate(windows), chunk_size=width,
                    batch_sha256=hashstate(chunks), gradients_sha256=shards[0][2],
                    r13_g3_sha256=sha(proof), threshold=g3['threshold'])
    if old != new:
        previous, main, future = _previous(r, k, old, width, gm, gf)
        parts = e.gather((previous, hashstate(e.rng())))
        require(all(h == seed for _, h in parts), 'reference consumed ambient RNG')
        require(sorted(c for p, _ in parts for c in p) == chunks, 'topology changed batch contents')
        e.global_sum(main).div_(GB)
        e.global_sum(future).div_(nf)
        merged = future * x['lam']
        merged[:r.nl].add_(main)
        diffs = dict(main=_difference(gm, main), auxiliary_lora=_difference(gf[:r.nl], future[:r.nl]),
                     auxiliary_head=_difference(gf[r.nl:], future[r.nl:]), total=_difference(total, merged))
        require(all(d['relative_L2'] <= g3['threshold'] for d in diffs.values()),
                'topology gradient mismatch ' + repr(diffs))
        evidence.update(reference='previous logical rank replay', differences=diffs)
    else:
        evidence.update(reference='unchanged topology', differences=None)
    return dict(status='PASS', **evidence)
