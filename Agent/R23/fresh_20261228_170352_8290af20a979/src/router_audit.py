"""Independent CPU recomputation of R23 prefix labels from raw demonstration qpos.

Reads an explicit manifest and checksummed per-trajectory packets. No model,
policy, router or training code is imported and no action is inferred here.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os

import h5py
import numpy as np
import torch


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def expected(name):
    included = set() if name=='P42' else set(map(int,name[1:]))
    if name!='P42':
        assert name[0] in 'SFL' and len(included)==3 and included <= set(range(1,7))
    first = [s for s in range(30) if s<3 or s>=21 or (name[0]!='F' and s-2 in included)]
    second = [s for s in range(30) if name[0]=='L' or s-2 not in included]
    return [first,second]


def main(args):
    torch.set_num_threads(2)
    root = args.work.resolve()
    rid = args.run_id
    assert root==Path(os.environ['WORK'])==Path(__file__).resolve().parents[1]
    assert rid==os.environ['RUN_ID']=='R23_'+root.name.removeprefix('fresh_')
    for p in (args.output,args.manifest):
        assert p.is_absolute() and p.resolve().is_relative_to(root)
    folder = root/'router'/args.phase
    stage = json.loads((folder/'stage.json').read_text())
    assert stage['run_id']==rid and stage['settings']['manifest_sha256']==digest(args.manifest)
    stats = json.loads((root/'weights/robotwin50/LoopedWAM-E/dataset_stats.json').read_text())['action']['default']
    scale = 1./(torch.tensor(stats['global_std'],dtype=torch.float32)+1e-8)
    offset = -torch.tensor(stats['global_mean'],dtype=torch.float32)/(torch.tensor(stats['global_std'],dtype=torch.float32)+1e-8)
    noise = torch.randn(1,32,14,generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32)
    noise_sha = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    seen,train_features = set(),[]
    windows,trajectories,routes,depths,cells = [Counter() for _ in range(5)]
    valid_steps = padded = 0
    errors = []
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        trajectory = row['trajectory']
        assert row['run_id']==rid and trajectory not in seen
        assert row['split']==('cal' if row['rank']%5==1 else 'train')
        seen.add(trajectory)
        name = hashlib.sha256(json.dumps([rid,trajectory],ensure_ascii=False).encode()).hexdigest()
        p = folder/(name+'.pt')
        seal = json.loads(p.with_suffix('.json').read_text())
        assert seal['run_id']==rid and seal['signature']==stage['signature'] and seal['sha256']==digest(p)
        saved = torch.load(p,map_location='cpu',weights_only=True)
        assert saved['row']==row and saved['signature']==stage['signature'] and saved['run_id']==rid
        raw = Path(row['path'])
        assert raw.resolve().is_relative_to(root) and digest(raw)==row['hdf5']['sha256']
        with h5py.File(raw,'r') as h5:
            q = torch.tensor(h5['joint_action/vector'][:],dtype=torch.float32)
            parts = [h5['joint_action/'+k][:].reshape(len(q),-1) for k in
                     ('left_arm','left_gripper','right_arm','right_gripper')]
            assert np.array_equal(np.concatenate(parts,axis=1).astype(np.float32),q.numpy())
        split = row['split']
        cells[(row['task'],row['setting'],split)]+=1
        trajectories[split]+=1
        times = list(range(0,len(q)-1,stage['settings']['stride']))
        if args.phase=='pilot':
            times = sorted(set((times[0],times[-1])))
        assert times==[w['t'] for w in saved['windows']]
        for w in saved['windows']:
            t = w['t']
            windows[split]+=1
            assert torch.equal(w['state'],q[t]) and w['instruction']==row['instruction']
            idx = torch.arange(1,33)+t
            target = q[idx.clamp_max(len(q)-1)]
            mask = (idx<len(q)) & (idx<=t+24)
            assert torch.equal(target,w['raw']) and torch.equal(mask,w['mask'])
            assert torch.equal(idx<len(q),w['valid'])
            valid_steps += int(mask.sum())
            padded += int(not w['valid'].all())
            assert w['noise_sha256']==noise_sha and w['feature'].numel()==5646
            if split=='train':
                train_features.append(w['feature'])
            z = (target*scale+offset).clamp(-5,5)
            assert torch.equal(z,w['target'])
            err = (w['pred'][:,mask].double()-z[mask].double()).square().mean((1,2))
            torch.testing.assert_close(err,w['mse'].double(),rtol=1e-5,atol=1e-8)
            errors.append((err-w['mse'].double()).abs().max().item())
            assert len(w['actual'])==len(w['routes'])==len(err)
            if args.phase=='budget_labels':
                d = w['decision']
                assert w['routes']==[d['fixed_route'],'F'+d['U'],'L'+d['U']]
            else:
                assert w['routes'][0]=='P42'
                assert len(set(w['routes']))==(21 if args.phase=='labels' and split=='cal' else 1+stage['settings']['subsets'])
            for tag,trace in zip(w['routes'],w['actual']):
                slots = expected(tag)
                depth = sum(map(len,slots))
                assert trace['route']==tag and trace['calls']==depth and trace['d']==[.5,.5] and trace['slots']==slots
                physical = [[s if s<3 else 3+(s-3)%6 if s<27 else s-18 for s in step] for step in slots]
                assert trace['physical']==physical
                routes[tag]+=1
                depths[depth]+=1
    fit = 'pilot_fit' if args.phase=='pilot' else 'fixed'
    x = torch.stack(train_features)
    saved_stats = torch.load(root/'router'/fit/'stats.pt',map_location='cpu',weights_only=True)
    assert saved_stats['run_id']==rid
    assert torch.equal(saved_stats['mean'],x.mean(0)) and torch.equal(saved_stats['std'],x.std(0,unbiased=False).clamp_min(1e-5))
    report = dict(run_id=rid,phase=args.phase,manifest_sha256=digest(args.manifest),stage_signature=stage['signature'],
                  script_sha256=digest(Path(__file__)),trajectories=dict(trajectories),cells_x_splits=len(cells),
                  windows=dict(windows),routes=dict(routes),depths=dict(depths),valid_prefix_steps=valid_steps,
                  padded_windows=padded,train_only_stats=True,max_abs_mse_roundoff=max(errors))
    with args.output.open('x') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--run-id',required=True)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--phase',required=True,choices=('pilot','labels','budget_labels'))
    p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())
