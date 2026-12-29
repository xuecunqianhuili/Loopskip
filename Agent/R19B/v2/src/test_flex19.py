"""CPU-only synthetic checks. No real processes, CUDA, checkpoint writes or data reads."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib.util
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import flex19 as flex
from storage13 import hashstate, require

HERE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(world):
    s = dict(step=0, cursor=0, lam=.5, contract=dict(batch=128), rng=[42]*world,
             world=world, micro=8, recompute=False, devices=[f'GPU-test-{i}' for i in range(world)],
             shards=flex.shards(world))
    if world in flex.FLEX:
        s.update(compute_shards=flex.compute_shards(world), shard_semantics=flex.SEMANTICS,
                 flex_sha256=flex.SOURCE_SHA256)
    return s


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('accepted invalid evidence')


def exercise(world):
    # Import the existing CPU-compatible reduction code with no network construction.
    fields = 'materialize prepare_cpu normalizers vision raw_cache vae windows packet_positions gate_batches spec calib_ids key'
    frames = NS(**dict.fromkeys(fields.split()))
    policy = NS(amp=lambda dev: contextlib.nullcontext())
    with patch.dict(sys.modules, frames13=frames, model13b=policy):
        e = load(HERE.parents[2]/'R13B/shared/src/engine13.py')
    e.configure = lambda: torch.device('cpu')
    e.rng = lambda: 42
    local = threading.local()
    e.topology = lambda: (getattr(local, 'rank', 0), world)
    e.dist = NS(init_process_group=lambda *a, **kw: None, get_rank=lambda: local.rank,
                get_world_size=lambda: world, is_initialized=lambda: False)
    box = [None]*world
    barrier = threading.Barrier(world, timeout=20)

    def gather(value):
        box[local.rank] = value
        barrier.wait()
        copied = box.copy()
        barrier.wait()
        return copied

    e.gather = gather
    e.global_sum = lambda tensor: tensor.copy_(sum(gather(tensor.clone())))
    original = e.Runtime
    records = np.zeros(128, dtype=[('future','?'), ('sc','?'), ('choice','u1'), ('u','f4'),
                                   ('main_seed','i8'), ('aux_seed','i8')])
    records['future'][65:] = True  # include empty local masks
    records['sc'][::4] = True
    records['choice'] = np.arange(128) % 4
    records['u'] = np.linspace(0,1,128)
    records['main_seed'] = np.arange(128)
    records['aux_seed'] = np.arange(128)+208
    frames.noise = lambda seq: torch.tensor(seq.copy(), dtype=torch.float32)[:, None]/400
    raw = dict(noise=frames.noise(records['main_seed']), aux_noise=frames.noise(records['aux_seed']),
               choice=torch.tensor(records['choice'].copy(), dtype=torch.long), sc=torch.tensor(records['sc'].copy()),
               u=torch.tensor(records['u'].copy()), future_mask=torch.tensor(records['future'].copy()),
               delta=torch.ones(128, 1))

    def batch(sl):
        return {name: v[sl] for name,v in raw.items()}

    frames.prepare_cpu = lambda k,sl,rank: ({'signature':'fake'}, {})
    frames.materialize = lambda v,dev,k,entry,sl,pin: batch(sl)
    pk = NS(packet_positions=lambda k: np.arange(128), windows=lambda: records)
    g3 = dict(init='test', status='PASS', relative_L2=0., threshold=1e-4)
    s = NS(e=e, GB=128, SOURCE=HERE, CK=HERE, SW=dict(contract=dict(init='test')), hashstate=hashstate,
           pk=pk, read=lambda p:g3, require=require, sha=lambda p:'fake', validate=lambda x,n:None,
           publish=lambda p, x: x)
    with patch.dict(sys.modules, frames13=frames, state19=s):
        t = load(HERE/'topology19.py')
    with patch.dict(sys.modules, state19=s, topology19=t):
        flex.install(NS(e=e, BENCH='robocasa_gr1'))
    assert e.Runtime.accumulate is original.accumulate
    assert (e.Runtime is original) == (world in flex.STANDARD)
    clean = snapshot(world)
    unsigned = {k:v for k,v in clean.items() if k not in ('compute_shards','shard_semantics','flex_sha256')}
    assert s.publish(HERE/'update_000000.pt', unsigned) == clean
    s.validate(clean, 0)

    def run(rank, old, bad=None):
        local.rank = rank
        r = e.Runtime(8, False, model=False)
        try:
            assert [r.slice.start, r.slice.stop] == flex.compute_shards(world)[rank]
            u, v = torch.tensor([.7,.9], requires_grad=True), torch.tensor([1.4,1.7], requires_grad=True)
            r.lora, r.leaves, r.nl, r.sizes = [u], [u,v], 2, [2,2]
            def fn(inputs,recompute):
                main = (inputs['noise']*u).square().mean(1)
                aux = (inputs['aux_noise']*u*v).square().mean(1)*inputs['future_mask']
                return dict(main=main, future=aux, sc_local=main, fm=main, endpoint=main)
            r.net = fn
            b = batch(r.slice)
            total,gm,gf,row = r.accumulate(b,.5)
            if bad == 'noise' and rank == 0:
                b['noise'] = b['noise'].roll(1,0)
            if bad == 'grad':
                total[-1] += .3
            if bad == 'batch' and rank == 0:
                b['delta'] = b['delta']+1
            return t.verify_topology(r,b,snapshot(old),0,total,gm,gf,row)
        finally:
            r.close()

    with ThreadPoolExecutor(max_workers=world) as pool:
        def check(old,bad=None):
            result = [pool.submit(run, rank, old, bad) for rank in range(world)]
            if bad:
                for future in result:
                    rejected(future.result)
                return
            rows = [f.result() for f in result]
            assert all(v == rows[0] and v['status']=='PASS' for v in rows)
            assert rows[0]['current']['world'] == world and rows[0]['previous']['world'] == old
            if old in flex.FLEX or world in flex.FLEX:
                assert rows[0]['compute_shards']==clean.get('compute_shards',flex.compute_shards(world))
            return max((q['relative_L2'] for q in (rows[0]['differences'] or {}).values()), default=0.)
        maximum = max(check(old) for old in flex.WORLD_SIZES)
        if world in flex.FLEX:
            for bad in ('noise','grad','batch'):
                check(4, bad)
    print('PASS all sources ->',world,'maximum relative L2',maximum)


if __name__ == '__main__':
    assert __debug__ and os.environ['BENCH']=='robocasa_gr1' and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    for w in flex.WORLD_SIZES:
        x = snapshot(w)
        assert flex.validate_layout(x)
        intervals = flex.compute_shards(w)
        assert [i for a,b in intervals for i in range(a,b)] == list(range(128))
        for (lo,hi),(a,b) in zip(x['shards'], intervals):
            assert [i for i in range(0,128,8) if lo<=i<hi] == list(range(a,b,8))
            if w == 5:
                assert b-a == (32 if a == 0 else 24)
            elif w in flex.FLEX:
                assert b-a in (16,24)
        if w in flex.FLEX:
            for key in ('compute_shards','shard_semantics','flex_sha256','devices','micro','rng','shards'):
                wrong = copy.deepcopy(x)
                del wrong[key]
                rejected(lambda: flex.validate_layout(wrong))
            x['compute_shards'][0][1] -= 8
            rejected(lambda: flex.validate_layout(x))
        exercise(w)
