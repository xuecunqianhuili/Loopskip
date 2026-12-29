"""Unscored, single-thread CPU diagnostic on the real archived engineering frame.
This does not issue any simulator command or authorize GPU use.
"""
import os
from pathlib import Path
import numpy as np
import torch

from base19 import signed, sig, sha, check, read
from common22 import put
from model22 import old, paths, traced_prefill, traced_action, pins, R20, ROUTER, Engine
from worker import describe


def observation():
    path = R20 / 'collection/engineering/mother/000-engineering-000.json'
    row = signed(path)
    s = row['initial']
    check(row['split'] == 'engineering' and sig(s) == row['scene_digest'] ==
          'c16aec83a88c9d3f722f48c6ec6fbb01c60fb2fd94071ef10e39918e0070c23f', 'engineering root')
    archive = R20 / 'collection/archive' / (row['archive'] + '.npz')
    check(sha(archive) == row['archive'], 'archived frame')
    with np.load(archive, allow_pickle=False) as bundle:
        obs = {k[4:]: bundle[k][0] for k in bundle.files if k.startswith('obs/')}
    check(describe('gr1', obs, True) == s['fields'], 'engineering raw observation')
    return obs, s['instruction'], s, row['archive']


@torch.inference_mode()
def main():
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and torch.get_num_threads() == 1, 'CPU only')
    obs, text, scene, archive = observation()
    binding = pins()
    policy = old.p.StaticPolicy('gr1', Path(old.E['checkpoint']), Path(old.E['stats']), device='cpu')
    base = policy.base
    net = base.model
    paths.verify_net(net, old.G)
    image, state = old.p.prepare('gr1', obs, text, 'cpu')
    print('E verified, encoding engineering instruction', flush=True)
    ctx, mask = base.text(old.DEFAULT_PROMPT.format(task=text))
    base.text.memo.clear()
    print('encoding engineering frame', flush=True)
    sample = dict(first_frame_latents=net.parent.encode_image(image[None].float()),
                  proprio=base.normalizer['state'].forward(torch.as_tensor(state)).reshape(1, 1, 29),
                  context=ctx[None].float(), context_mask=mask[None].bool())
    cache, cond, x = traced_prefill(net, sample)
    d = old.load_router(ROUTER).details(x)
    noise = old.fixed_noise()
    print('testing eager traversal and static references', flush=True)
    from checkmodel22 import per_path, enumerate_paths
    spec = enumerate_paths()
    # This CPU harness deliberately omits the CUDA-only constructor. Test the actual
    # eager capture and online path on the very same E weights and observed tensors.
    engine = Engine.__new__(Engine)
    engine.net, engine.cache, engine.cond, engine.z = net, cache, cond, noise
    engine.graphs, engine.reads = {}, {}
    engine.compact, engine.admitted = True, False
    proof = dict(scope='CPU eager FP32 E, native BF16 T5, archived engineering frame only',
                 scored=False, gpu_admission=False, pins=binding, archive=archive, scene=sig(scene),
                 image=paths.describe(image), state=paths.describe(state), features=paths.describe(x),
                 router={k: v.tolist() for k, v in d.items()}, noise=paths.describe(noise), paths={})
    for i in range(61):
        if i:
            result = engine.capture(i)
            reads = engine.reads[i]
        else:
            reads = []
            result = traced_action(net, i, cache, cond, noise, reads)
        proof['paths'][str(i)] = per_path(base, sample, cache, cond, noise, scene, i, reads, result, spec[i])
        if (i + 1) % 10 == 0:
            print('checked', i + 1, flush=True)
    proof['status'] = 'PASS'
    put('checks/model_cpu_eager.json', proof, True)
    print('PASS CPU diagnostic, 61 paths', sig(proof), flush=True)
    from checkmodel22 import action_summary
    engine.admitted = True
    for i in range(60, 0, -1):
        runner = engine.graphs[i]
        result = runner.run()
        check(runner.count == 2 and runner.out is result and runner.kind == 'eager', 'eager counters')
        report = action_summary(base, scene, result)
        check(report == {k:proof['paths'][str(i)][k] for k in report}, 'compact online output mismatch')
    doc = dict(scope='CPU FP32 engineering diagnostic. Eager operators 1..60 only',
               gpu_admission=False, status='PASS', evidence=sha('checks/model_cpu_eager.json'),
               counts=dict(warmup=60, checked=60, graph_replays=0), physical=sum(
                   proof['paths'][str(i)]['budget'] for i in range(1,61)))
    put('checks/model_cpu_compact.json', doc, True)
    check(read('checks/model_cpu_compact.json') == doc, 'CPU check receipt')
    print('PASS online eager checks', sig(doc), flush=True)


if __name__ == '__main__':
    main()
