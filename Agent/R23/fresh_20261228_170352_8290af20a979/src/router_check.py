"""Verify signed Router weights and replay every held-out demonstration decision."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from router import RID,WORK,digest,check_path,load_router
from router_labels import ROOT,read_json,lines,label_path,read_sealed,save


def check(args):
    split,phase = {'Fixed42':('labels','fixed'),'Adaptive':('budget_labels','adaptive')}[args.kind]
    label = read_json(ROOT/split/'stage.json')
    fit = read_json(ROOT/phase/'stage.json')
    report = read_json(ROOT/phase/'done.json')
    if (any(r['run_id']!=RID for r in (label,fit,report))
            or label['settings']['manifest_sha256']!=digest(args.manifest)
            or fit['settings']['label_signature']!=label['signature']
            or fit['signature']!=report['signature'] or not report['updates']):
        raise RuntimeError('wrong labels or fit provenance')
    checkpoint = ROOT/(args.kind+'.pt')
    proof = read_sealed(checkpoint,fit['signature'])
    reference = read_json(ROOT/phase/'calibration.json')
    if reference['run_id']!=RID or reference['signature']!=fit['signature']:
        raise ValueError('wrong held-out reference')
    controller = load_router(checkpoint)
    fixed = load_router(ROOT/'Fixed42.pt')
    if args.kind=='Adaptive':
        assert controller.threshold==fixed.threshold
        assert all(torch.equal(p,q) for p,q in zip(controller.selector.parameters(),fixed.selector.parameters(),strict=True))
        assert all(torch.equal(controller.stats[k],fixed.stats[k]) for k in ('mean','std'))
    if not all(torch.isfinite(p).all() for p in controller.selector.parameters()):
        raise RuntimeError('nonfinite weights')
    if controller.budget is not None and not all(torch.isfinite(p).all() for p in controller.budget.parameters()):
        raise RuntimeError('nonfinite budget weights')
    logs = reference['windows']
    n = 0
    counts,chosen,gate = Counter(),Counter(),Counter()
    overrides = 0
    for row in lines(args.manifest):
        if row['split']!='cal':
            continue
        pkt = read_sealed(label_path(split,row),label['signature'])
        assert pkt['row']==row
        for w in pkt['windows']:
            route,d = controller(w['feature'])
            entry = logs[n]
            assert entry['trajectory']==row['trajectory'] and entry['t']==w['t'] and entry['route']==route
            prior,d0 = fixed(w['feature'])
            assert prior==d['fixed_route'] and d['U']==d0['U'] and d['gate']==d0['gate']
            assert w['mse'][w['routes'].index(route)].item()==entry['mse']
            if args.kind=='Fixed42':
                assert d['budget']==42 and entry['score']==d['gate_score'] and d['force_budget'] is None
                if n<4:
                    for b in (39,42,45):
                        controller.force_budget=b
                        name,info = controller(w['feature'])
                        assert name=={39:'F'+d['U'],42:route,45:'L'+d['U']}[b]
                        assert info['force_budget']==b and controller.force_budget is None
                        assert controller(w['feature'])==(route,d)
                        overrides+=1
            else:
                assert entry['budget']==d['budget'] and entry['gains']==d['gains']
            counts[d['budget']]+=1
            chosen[d['U']]+=1
            gate[str(d['gate'])]+=1
            n+=1
    if n!=report['cal_windows'] or n!=len(logs):
        raise RuntimeError('calibration count mismatch')
    if args.kind=='Fixed42':
        assert gate['True']==report['accepted']
    out = dict(run_id=RID,kind=args.kind,signature=proof['signature'],updates=report['updates'],
               model_sha256=digest(checkpoint),script_sha256=digest(Path(__file__).resolve()),
               cal_windows=n, proposals=dict(chosen),gate=dict(gate),budget=dict(counts),
               one_shot_cpu_checks=overrides,all_cal_decisions_equal=True)
    save(ROOT/phase/'checked.json',out)
    print('R23_RELOAD_CHECK',json.dumps(out))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--kind',choices=('Fixed42','Adaptive'),required=True)
    p.add_argument('--manifest',type=Path,required=True)
    a = p.parse_args()
    if a.run_id!=RID or a.work.resolve()!=WORK:
        p.error('unexpected run')
    check_path(a.manifest)
    torch.set_num_threads(2)
    check(a)
