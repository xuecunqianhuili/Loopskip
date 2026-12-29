"""Explicitly staged CLI, taking an R23 run ID, work path and raw manifest."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import torch

from router import (RID, WORK, calibrate, check_path, digest, fingerprint, load_router,
                    scores_to_budget,sources)
from router_labels import (ROOT, label, lines, lock, read_json, save, sealed, stage,
                           validate_manifest)
from router_fit import train_budget, train_fixed


def cal_scores(manifest, controller):
    from policy_r23 import _hash
    gains = []
    seen = set()
    for r in lines(manifest):
        p = check_path(r['plan_dir'])
        if r['run_id'] != RID or r['split']!='cal' or p in seen:
            raise ValueError('invalid calibration request')
        seen.add(p)
        meta = read_json(p/'policy.json')
        tensors = torch.load(p/'policy.pt',map_location='cpu',weights_only=True)
        if meta['run_id']!=RID or _hash(tensors['feature'])!=meta['sha256']['feature']:
            raise ValueError('bad planning record')
        _,dec = controller(tensors['feature'])
        if dec['U']!=meta['decision']['U'] or dec['fixed_route']!=meta['decision']['fixed_route']:
            raise ValueError('different frozen selector in calibration')
        if meta['decision']['force_budget'] is not None:
            raise ValueError('intervention is not a calibration request')
        gains.append(dec['gains'])
    if not gains:
        raise ValueError('empty calibration')
    return torch.tensor(gains,dtype=torch.float32)


def freeze(args):
    from policy_validate import verify_input
    from policy_r23 import Policy
    folder = ROOT/'frozen'
    kinds = ('Fixed42','Adaptive')
    check_path(args.plan_dir)
    obs,_ = verify_input(args.plan_dir)
    if args.command=='freeze':
        if not args.calibration:
            raise ValueError('expected independent whole-episode calibration records')
        src = {k:digest(ROOT/(k+'.pt')) for k in kinds}
        sig = stage(folder,dict(sources=sources(),input_models=src,manifest=digest(args.manifest),
                              calibration=digest(check_path(args.calibration)),plan_dir=str(args.plan_dir),
                              probe=digest(args.plan_dir/'policy.json'), code=digest(Path(__file__).resolve())))
        if (folder/'frozen.json').exists():
            old = read_json(folder/'frozen.json')
            if old['run_id']!=RID or old['signature']!=sig:
                raise ValueError('frozen state mismatch')
            return old
        initial = load_router(ROOT/'Adaptive.pt')
        scores = cal_scores(args.calibration,initial)
        price = calibrate(scores)
        actual = scores_to_budget(scores,price)
        summary = dict(run_id=RID,signature=sig,initial_price=initial.cost,price=price,n=len(scores),
                       initial_projected_mean=scores_to_budget(scores,initial.cost).double().mean().item(),
                       final_projected_mean=actual.double().mean().item(),
                       collapsed=(len(actual.unique())==1),calibration=str(args.calibration))
        for k in kinds:
            load_router(ROOT/(k+'.pt'))
            obj = torch.load(ROOT/(k+'.pt'),weights_only=True,map_location='cpu')
            if k=='Adaptive':
                obj['cost'] = price
            obj['train_signature'] = obj['signature']
            obj['signature'] = sig
            dst = folder/(k+'.pt')
            save(dst,obj)
            save(dst.with_suffix('.json'),sealed(dst,sig,kind=k,source_sha256=src[k]))
        record = dict(**summary,probes={},pid=os.getpid(),plan_dir=str(args.plan_dir))
    else:
        record = read_json(folder/'frozen.json')
        if (record['run_id']!=RID or str(args.plan_dir)!=record['plan_dir'] or
                record['pid']==os.getpid() or record['signature']!=read_json(folder/'stage.json')['signature']):
            raise ValueError('clean-process verification mismatch')
        if (folder/'verified.json').exists():
            verified = read_json(folder/'verified.json')
            if verified['signature']!=record['signature'] or verified['run_id']!=RID:
                raise ValueError('invalid verification')
            for k in kinds:
                load_router(folder/(k+'.pt'))
            return verified
    policy = Policy(action_loops=4,steps=2)
    measurements = {}
    for k in kinds:
        model = folder/(k+'.pt')
        policy.router = load_router(model)
        _,meta = policy.predict(obs,obs['instruction'],record_dir=folder/f'{args.command}_{os.getpid()}'/k)
        measurements[k] = dict(weights=digest(model),slots=meta['slots'],calls=meta['calls'],
                               route=meta['route'],sha256=meta['sha256'],decision=meta['decision'])
        if meta['calls']!=meta['decision']['budget']:
            raise RuntimeError('controller/executor disagreement')
    f,a = [measurements[k] for k in kinds]
    if (f['calls']!=42 or f['sha256']['feature']!=a['sha256']['feature'] or
            any(f['decision'][k]!=a['decision'][k] for k in ('U','gate','fixed_route','gate_score'))):
        raise RuntimeError('fixed selector or rule changed')
    if args.command=='freeze':
        record['probes'] = measurements
        save(folder/'frozen.json',record)
    else:
        if measurements!=record['probes']:
            raise RuntimeError('fresh-process action or actual-call mismatch')
        record['verification_pid'] = os.getpid()
        save(folder/'verified.json',record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=('pilot','labels','fixed','budget_labels','adaptive','freeze','verify'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--branches',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--plan-dir',type=Path)
    p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--seed',type=int,default=23021)
    p.add_argument('--stride',type=int,default=24)
    p.add_argument('--subsets',type=int,default=3)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    args = p.parse_args()
    if (args.run_id!=RID or args.work.resolve()!=WORK or not 0<=args.shard_id<args.num_shards
            or not 1<=args.subsets<=20 or not 1<=args.stride<=24 or args.batch<=0 or args.epochs<=0):
        p.error('wrong run, work path or training arguments')
    if args.command not in ('labels','budget_labels') and args.num_shards!=1:
        p.error('sharding applies to label generation only')
    if args.command in ('freeze','verify') and not args.plan_dir:
        p.error('an explicit F60 engineering plan is required')
    check_path(args.manifest)
    torch.set_num_threads(2)
    rows = validate_manifest(args)
    print('R23_STAGE',json.dumps(dict(run_id=RID,phase=args.command,manifest=str(args.manifest),
                                      trajectories=len(rows),pid=os.getpid())),flush=True)
    with lock(ROOT/'locks'/f'{args.command}_{args.shard_id}.lock'):
        if args.command=='pilot':
            label(args,rows,'pilot')
            train_fixed(args,rows,pilot=True)
        elif args.command in ('labels','budget_labels'):
            label(args,rows,args.command)
        elif args.command=='fixed':
            train_fixed(args,rows)
        elif args.command=='adaptive':
            train_budget(args,rows)
        else:
            print('R23_FROZEN',json.dumps(freeze(args)),flush=True)


if __name__=='__main__':
    main()
