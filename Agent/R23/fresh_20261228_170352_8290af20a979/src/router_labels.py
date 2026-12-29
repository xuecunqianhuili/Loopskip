"""Signed, trajectory-isolated labels for R23. No episode results enter this module."""
from __future__ import annotations

from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import random
import time
import uuid

import torch

from router import WORK, RID, digest, fingerprint, sources, check_path, load_router
from policy_routes import U

ROOT = WORK/'router'


def read_json(path):
    return json.loads(check_path(path).read_text())


def lines(path):
    return [json.loads(s) for s in check_path(path).read_text().splitlines() if s.strip()]


def save(path, data):
    path = check_path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.part')
    if path.suffix == '.pt':
        torch.save(data,tmp)
    else:
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,path)


def lock(path,blocking=False):
    path = check_path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    f = path.open('a')
    fcntl.flock(f,fcntl.LOCK_EX if blocking else fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def stage(path, config):
    check_path(path)
    path.mkdir(parents=True,exist_ok=True)
    payload = dict(run_id=RID, settings=config)
    signature = fingerprint(payload)
    seal = path/'stage.json'
    with lock(path/'signature.lock',blocking=True):
        if seal.exists():
            if read_json(seal) != dict(**payload,signature=signature):
                raise RuntimeError(f'incompatible stage {path}')
        else:
            save(seal,dict(**payload,signature=signature))
    return signature


def sealed(path, signature, **extra):
    return dict(run_id=RID,signature=signature,sha256=digest(path),**extra)


def read_sealed(path, signature):
    seal = read_json(path.with_suffix('.json'))
    if seal['run_id'] != RID or seal['signature'] != signature or seal['sha256'] != digest(path):
        raise ValueError(f'input signature mismatch {path}')
    obj = torch.load(path,map_location='cpu',weights_only=True)
    if obj['run_id'] != RID or obj['signature'] != signature:
        raise ValueError(f'checkpoint provenance mismatch {path}')
    return obj


def validate_manifest(args):
    import demos
    rows = demos.rows(args.manifest)
    if not rows:
        raise ValueError('empty dataset')
    if len(rows)!=len({r['trajectory'] for r in rows}):
        raise ValueError('duplicate trajectory')
    if len(rows)!=len({check_path(r['path']) for r in rows}):
        raise ValueError('reused raw trajectory')
    for r in rows:
        if (r['run_id']!=RID or r['split'] not in ('train','cal') or r['instruction_type']!='seen'
                or r['setting'] not in ('clean','randomized') or r['task'] not in demos.TASKS
                or r['split'] != ('cal' if r['rank']%5==1 else 'train')):
            raise ValueError('unknown trajectory source or split')
    strata = Counter((r['task'],r['setting'],r['split']) for r in rows)
    if args.command == 'pilot':
        if len(rows)>8 or not {'train','cal'} <= {r['split'] for r in rows}:
            raise ValueError('pilot requires small, trajectory-isolated data')
    else:
        expected = {(t,s,p) for t in demos.TASKS for s in ('clean','randomized') for p in ('train','cal')}
        if set(strata) != expected or len(demos.TASKS)!=50:
            raise ValueError('expected all 50 x 2 cells represented in both splits')
        done = read_json(ROOT/'pilot'/'done.json')
        if done['run_id'] != RID or done['updates']!=1 or done['change_l2']<=0:
            raise ValueError('real gradient pilot must pass before expansion')
    return rows


def label_signature(args, phase):
    path = ROOT/phase
    cfg = dict(phase=phase,manifest=str(args.manifest), manifest_sha256=digest(args.manifest),
               sources=sources(),labels=digest(Path(__file__).resolve()), demos=digest(WORK/'src/demos.py'),
               stride=args.stride, subsets=args.subsets, seed=args.seed, window=32, executed_prefix=24,
               noise_seed=42, batch=1)
    if phase == 'budget_labels':
        cfg.update(fixed=digest(ROOT/'Fixed42.pt'))
    return stage(path,cfg)


def choose_names(args, phase, row, sample, prepared, controller):
    if phase == 'budget_labels':
        fixed, d = controller(prepared.feature)
        return [fixed,'F'+d['U'],'L'+d['U']],d
    k = 20 if phase=='labels' and row['split']=='cal' else args.subsets
    seed = fingerprint([RID,args.seed,row['trajectory'],int(sample['t'])])
    names = ['P42']+['S'+u for u in random.Random(seed).sample(U,k)]
    return names,None


def label_window(policy, args, phase, row, sample, controller):
    from policy_r23 import _hash
    obs = sample['obs']
    valid = torch.as_tensor(sample['valid'],dtype=torch.bool)
    raw = torch.as_tensor(sample['action'],dtype=torch.float32)
    t = int(sample['t'])
    expected = torch.arange(32)+t < row['transitions']
    if (not torch.equal(valid,expected) or not valid[0] or raw.shape!=(32,14)
            or sample['trajectory']!=row['trajectory'] or obs['instruction']!=row['instruction']):
        raise RuntimeError('bad demo window')
    if not valid.all() and not torch.all(raw[~valid]==raw[valid][-1]):
        raise RuntimeError('padding changed the tail action')
    target = policy.normalize_action(raw)
    unclipped = target.abs()<5
    roundtrip = (policy.denormalize_action(target)-raw).abs()[unclipped].max().item()
    if roundtrip>1e-5:
        raise RuntimeError(f'unclipped action inverse mismatch {roundtrip}')
    prepared = policy.prepare(obs,obs['instruction'])
    names,decision = choose_names(args,phase,row,sample,prepared,controller)
    trace = []
    pred = policy.evaluate_routes(prepared,names,trace=trace)
    # Keep the raw and normalized references and every prediction, including
    # unexecuted tails. Only non-padding timesteps 0..23 contribute to loss.
    mask = valid & (torch.arange(32)<24)
    errors = (pred[:,mask]-target[mask]).square().mean((1,2))
    if not torch.isfinite(errors).all():
        raise RuntimeError('nonfinite label error')
    return dict(t=t,feature=prepared.feature, sha256={k:_hash(obs[k]) for k in ('head','left','right','state')},
                state=torch.as_tensor(obs['state'],dtype=torch.float32),instruction=obs['instruction'],
                noise_sha256=_hash(prepared.noise), valid=valid,mask=mask,target=target,raw=raw,pred=pred,
                routes=names,actual=trace,mse=errors, decision=decision,clipped=int((~unclipped).sum()),
                roundtrip_max=roundtrip)


def label_path(phase,row):
    return ROOT/phase/(fingerprint([RID,row['trajectory']])+'.pt')


def assignments(args, rows, phase):
    # Train and held-out trajectories alternate in the raw manifest. Splitting
    # by parity would send all 21-path windows to one worker.
    loads = [0]*args.num_shards
    result = {}
    def cost(row):
        n = (row['transitions']+args.stride-1)//args.stride
        k = 20 if phase=='labels' and row['split']=='cal' else args.subsets
        if phase=='budget_labels':
            k = 2
        return 1+n*(2+k)
    for i in sorted(range(len(rows)),key=lambda i:-cost(rows[i])):
        worker = min(range(len(loads)),key=loads.__getitem__)
        loads[worker] += cost(rows[i])
        result[i] = worker
    return result


def label(args,rows,phase):
    import demos
    from policy_r23 import Policy
    sig = label_signature(args,phase)
    controller = load_router(ROOT/'Fixed42.pt') if phase=='budget_labels' else None
    policy = None
    count = 0
    assignment = assignments(args,rows,phase)
    for i,row in enumerate(rows):
        if assignment[i] != args.shard_id:
            continue
        path = label_path(phase,row)
        with lock(path.with_suffix('.lock')):
            if path.with_suffix('.json').exists():
                count += len(read_sealed(path,sig)['windows'])
                continue
            start = time.time()
            if (digest(check_path(row['path'])) != row['hdf5']['sha256']
                    or digest(check_path(row['instruction_path'])) != row['prompts']['sha256']):
                raise ValueError('demo file changed')
            if policy is None:
                policy = Policy(action_loops=4,steps=2)
            samples = demos.iter_samples([row],stride=args.stride)
            if phase == 'pilot':
                full = list(samples)
                samples = [full[j] for j in sorted({0,len(full)-1})]
            windows = [label_window(policy,args,phase,row,s,controller) for s in samples]
            if not windows:
                raise RuntimeError('empty trajectory')
            save(path,dict(run_id=RID,signature=sig,row=row,windows=windows))
            count += len(windows)
            stamp = sealed(path,sig,trajectory=row['trajectory'],split=row['split'],windows=len(windows),
                           elapsed=time.time()-start,pid=os.getpid(),gpu=policy.info['gpu_uuid'],
                           time=time.time(),shard=args.shard_id,shards=args.num_shards)
            save(path.with_suffix('.json'),stamp)
            print('R23_LABELS',json.dumps(stamp),flush=True)
    print('R23_SHARD_DONE',json.dumps(dict(phase=phase,shard=args.shard_id,windows=count,signature=sig)))


def load_labels(args,rows,phase):
    sig = label_signature(args,phase)
    out = {split:[] for split in ('train','cal')}
    for row in rows:
        entry = read_sealed(label_path(phase,row),sig)
        if entry['row']!=row:
            raise RuntimeError(f'wrong label source {row["trajectory"]}')
        for w in entry['windows']:
            out[row['split']].append(dict(**w,trajectory=row['trajectory'],task=row['task'],setting=row['setting']))
    if not out['train'] or not out['cal']:
        raise ValueError('missing train or calibration samples')
    return sig,out
