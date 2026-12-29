"""Exercise all paths against an explicit R23 engineering planning boundary."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
import torch
from policy_r23 import Policy, WORK, _hash
from policy_routes import ROUTES, verify


def verify_input(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(WORK):
        raise ValueError('expected this run only')
    meta = json.loads((folder/'policy.json').read_text())
    if meta['run_id'] != os.environ['RUN_ID'] or meta['route'] != 'F60':
        raise ValueError('expected an R23 F60 observation')
    with np.load(folder/'obs.npz', allow_pickle=False) as data:
        obs = {key:data[key] for key in data.files}
    obs['instruction'] = str(obs['instruction'].item())
    assert obs['instruction'] == meta['instruction']
    for k in ('head','left','right','state'):
        x = obs[k] if k != 'state' else obs[k].astype(np.float32)
        assert _hash(x) == meta['sha256'][k]
    return obs, meta


def exercise(policy, folder, output):
    obs, meta = verify_input(folder)
    assert policy.router is None
    expected = torch.load(Path(folder)/'policy.pt', map_location='cpu', weights_only=True)
    reference, repeat = policy.predict(obs, obs['instruction'])
    for key in meta['sha256']:
        if meta['sha256'][key] != repeat['sha256'][key]:
            raise RuntimeError(f'repeated F60 mismatch in {key}')
    prepared = policy.prepare(obs, obs['instruction'])
    trace = []
    names = ('F60', *ROUTES, 'BS2-42')
    actions = policy.evaluate_routes(prepared, names, trace)
    assert torch.equal(expected['normalized_actions'][0], actions[0])
    assert torch.equal(policy.denormalize_action(actions[0]), torch.from_numpy(reference))
    assert torch.equal(actions[-1], actions[names.index('S123')])
    assert [row['route'] for row in trace] == list(names)
    plans = verify()
    for name, row, act in zip(names, trace, actions):
        if name in plans:
            assert tuple(map(tuple, row['slots'])) == plans[name]
        row['normalized_sha256'] = _hash(act)
    output = Path(output).resolve()
    if not output.is_relative_to(WORK):
        raise ValueError('expected WORK output')
    output.mkdir(exist_ok=False, parents=True)
    with (output/'validation.json').open('x') as f:
        json.dump(dict(run_id=os.environ['RUN_ID'], input=str(folder), source=policy.info, routes=trace,
                       normalized_equal=True, repeat_input_equal=True, bs2_equal=True,
                       feature_dim=prepared.feature.numel(), feature_digest=_hash(prepared.feature)), f, indent=2)
    torch.save(dict(feature=prepared.feature, normalized=actions, names=names), output/'validation.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--plan-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.run_id != os.environ['RUN_ID'] or args.work.resolve() != WORK:
        raise SystemExit('wrong run')
    from router import digest, fingerprint, sources, check_path
    folder, dest = check_path(args.plan_dir), check_path(args.output)
    verify_input(folder)
    sig = fingerprint(dict(run_id=args.run_id,source=sources(),script=digest(Path(__file__).resolve()),
                           plan=str(folder),inputs={k:digest(folder/k) for k in ('policy.json','policy.pt','obs.npz')}))
    if dest.exists():
        manifest = json.loads((dest/'seal.json').read_text())
        if manifest['run_id']!=args.run_id or manifest['signature']!=sig:
            raise ValueError('executor check signature mismatch')
        if any(manifest[k]!=digest(dest/k) for k in ('validation.json','validation.pt')):
            raise ValueError('executor evidence changed')
        print('R23_VALIDATED_RESUME',sig)
    else:
        tmp = dest.with_name(f'.{dest.name}.partial.{os.getpid()}')
        exercise(Policy(action_loops=4,steps=2), folder, tmp)
        manifest = {k:digest(tmp/k) for k in ('validation.json','validation.pt')}
        with (tmp/'seal.json').open('x') as f:
            json.dump(dict(**manifest,run_id=args.run_id,signature=sig),f)
        os.rename(tmp,dest)
        print('R23_VALIDATED',sig)
