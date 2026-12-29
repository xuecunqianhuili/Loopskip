"""Training and held-out checks for the R23 selector and budget head."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F

from policy_routes import U, plan
from router import (RID, WORK, Budget, Selector, budget_inputs, calibrate, check_path,
                    digest, load_router, normalize, proposal, scores_to_budget, sources)
from router_labels import (ROOT, lines, load_labels, read_json, read_sealed, save,
                           sealed, stage)


def train_config(args,label_sig,phase):
    cfg = dict(phase=phase, label_signature=label_sig, seed=args.seed, batch=args.batch, epochs=args.epochs,
               fit_sha=digest(Path(__file__).resolve()), train_sha=digest(WORK/'src/router_train.py'))
    if phase=='adaptive':
        cfg.update(fixed=digest(ROOT/'Fixed42.pt'), branches=digest(check_path(args.branches)) if args.branches else None)
    return cfg


def tensors(samples):
    return torch.stack([w['feature'] for w in samples])


def subset_targets(samples):
    # Natural log loss ratios put high- and low-MSE windows on a comparable scale.
    y = torch.zeros(len(samples),20)
    known = torch.zeros_like(y,dtype=torch.bool)
    for i,w in enumerate(samples):
        assert w['routes'][0]=='P42'
        for j,name in enumerate(w['routes'][1:],1):
            assert name.startswith('S')
            col = U.index(name[1:])
            y[i,col] = (w['mse'][0]+1e-7).log()-(w['mse'][j]+1e-7).log()
            known[i,col] = True
    return y,known


def _fit(args,phase,sig,model,n,loss,pilot=False):
    # The only restart point is the explicit stage checkpoint. No globbing.
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-2)
    folder = ROOT/phase
    resume = folder/'resume.pt'
    start,updates,history = 0,0,[]
    if resume.exists():
        st = torch.load(resume,map_location='cpu',weights_only=True)
        if st['run_id']!=RID or st['signature']!=sig:
            raise ValueError('foreign optimizer state')
        model.load_state_dict(st['model'],strict=True)
        opt.load_state_dict(st['optimizer'])
        torch.set_rng_state(st['rng'])
        start,updates,history = st['epoch'],st['updates'],st['history']
    model.train()
    for epoch in range(start,1 if pilot else args.epochs):
        losses = []
        for idx in torch.randperm(n).split(n if pilot else args.batch):
            opt.zero_grad(set_to_none=True)
            obj = loss(model,idx)
            if not torch.isfinite(obj):
                raise RuntimeError('nonfinite training objective')
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(obj.item())
            updates += 1
        info = dict(run_id=RID,phase=phase,signature=sig,epoch=epoch+1,updates=updates,
                    loss=sum(losses)/len(losses),time=time.time())
        history.append(info)
        save(resume,dict(run_id=RID,signature=sig,epoch=epoch+1,updates=updates,history=history,
                         rng=torch.get_rng_state(),model=model.state_dict(),optimizer=opt.state_dict()))
        save(folder/'progress.json',info)
        print('R23_OPT',json.dumps(info),flush=True)
    model.eval().requires_grad_(False)
    return updates,history


def _save_weights(name,payload,summary):
    path = ROOT/(name+'.pt')
    save(path,payload)
    save(path.with_suffix('.json'),sealed(path,payload['signature'],kind=name,report=summary))
    return path


def _calibrate_gate(scores, realized):
    # Rank the whole calibration split once; identical scores stay together.
    order = scores.argsort(descending=True)
    s = scores[order]
    cumulative = torch.cat((torch.zeros(1),realized[order].cumsum(0)))
    valid = torch.cat((torch.ones(1,dtype=torch.bool),s[1:]!=s[:-1],torch.ones(1,dtype=torch.bool)))
    pos = cumulative.masked_fill(~valid,-torch.inf).argmax().item()
    if pos==len(s):
        return float(s[-1])-1.
    return float(s[pos])


def train_fixed(args,rows,pilot=False):
    phase = 'pilot_fit' if pilot else 'fixed'
    lsig,data = load_labels(args,rows,'pilot' if pilot else 'labels')
    sig = stage(ROOT/phase,train_config(args,lsig,phase))
    stamp = ROOT/('pilot' if pilot else phase)/'done.json'
    if stamp.exists():
        old = read_json(stamp)
        if old['signature']!=sig or old['run_id']!=RID:
            raise ValueError('wrong fit stage')
        if not pilot:
            read_sealed(ROOT/'Fixed42.pt',sig)
        return old
    train,cal = data['train'],data['cal']
    raw = tensors(train)
    stats = dict(mean=raw.mean(0),std=raw.std(0,unbiased=False).clamp_min(1e-5))
    x = normalize(raw,stats)
    targets,known = subset_targets(train)
    scale = targets[known].abs().median().clamp_min(.001).item()
    y = (targets/scale).clamp(-6,6)
    def loss(net,idx):
        fit,win = net(x[idx])
        m = known[idx]
        reg = F.smooth_l1_loss(fit[m],y[idx][m])
        gate = F.binary_cross_entropy_with_logits(win[m],(targets[idx][m]>0).float())
        return reg+.35*gate
    torch.manual_seed(args.seed+(1 if pilot else 2))
    net = Selector()
    before = torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    updates,history = _fit(args,phase,sig,net,len(x),loss,pilot=pilot)
    delta = torch.linalg.vector_norm(torch.nn.utils.parameters_to_vector(net.parameters()).detach()-before).item()
    if not math.isfinite(delta) or delta<=0:
        raise RuntimeError('no selector parameter change')
    report = dict(run_id=RID,signature=sig,stage=phase,updates=updates,change_l2=delta,
                  train_windows=len(train),cal_windows=len(cal),fit_trajectories=len({w['trajectory'] for w in train}),
                  cal_trajectories=len({w['trajectory'] for w in cal}),loss_scale=scale,
                  train_supervision=known.sum(0).tolist(),loss='masked SmoothL1(log MSE ratio) + 0.35 BCE(win)',
                  optimizer='AdamW lr=0.001 wd=0.01, grad clip=1',history=history)
    save(ROOT/phase/'stats.pt',dict(run_id=RID,signature=sig,**stats))
    if pilot:
        report.update(roundtrip_max=max(w['roundtrip_max'] for w in train+cal),
                      padded_windows=sum(int(not w['valid'].all()) for w in train+cal),
                      valid_prefix_actions=sum(w['mask'].sum().item() for w in train+cal),
                      ordering='L6,Lgrip,R6,Rgrip',action='vector[t+i+1]',prefix=24)
        if not report['padded_windows'] or updates!=1:
            raise RuntimeError('pilot must include padding and one update')
    else:
        if not known.any(0).all():
            raise RuntimeError('some U has no train examples')
        z = normalize(tensors(cal),stats)
        truth,all_seen = subset_targets(cal)
        if not all_seen.all():
            raise RuntimeError('complete per-window calibration grid required')
        decisions = [proposal(net,i[None]) for i in z]
        idx,scores = [torch.cat(v) for v in list(zip(*decisions))[:2]]
        realized = truth[torch.arange(len(cal)),idx]
        threshold = _calibrate_gate(scores,realized)
        accepted = scores>threshold
        logs = []
        for i,w in enumerate(cal):
            u = U[idx[i].item()]
            name = 'S'+u if accepted[i] else 'P42'
            logs.append(dict(trajectory=w['trajectory'],t=w['t'],U=u,score=scores[i].item(),route=name,
                             mse=w['mse'][w['routes'].index(name)].item(),p42_mse=w['mse'][0].item()))
        report.update(threshold=threshold,accepted=accepted.sum().item(),
                      heldout_log_gain=(realized*accepted.float()).mean().item(),
                      heldout_mse=sum(a['mse'] for a in logs)/len(logs),
                      heldout_baseline=sum(a['p42_mse'] for a in logs)/len(logs))
        save(ROOT/phase/'calibration.json',dict(run_id=RID,signature=sig,windows=logs))
        payload = dict(run_id=RID,kind='Fixed42',signature=sig,sources=sources(),
                       selector=net.state_dict(),threshold=threshold,stats=stats)
        _save_weights('Fixed42',payload,report)
    save(stamp,report)
    print('R23_FIT_DONE',json.dumps(report),flush=True)
    return report


def _replay(path,controller):
    """Reject unpaired labels and overrides outside the designated planning boundary."""
    from policy_r23 import _hash
    observations, outcomes, parents, prefixes = [],[],[],set()
    for row in lines(path):
        if (row['run_id']!=RID or row['split']!='train' or row['replay_verified'] is not True
                or not re.fullmatch('[0-9a-f]{64}',row['prefix_sha256'])):
            raise ValueError('unverified training fork')
        parent = str(row['parent_id'])
        key = (parent,row['prefix_sha256'],row.get('plan_idx'))
        if key in prefixes:
            raise ValueError('duplicate intervention')
        prefixes.add(key)
        checks = []
        wins = []
        for b in (39,42,45):
            branch = row['branches'][str(b)]
            folder = check_path(branch['plan_dir'])
            meta = read_json(folder/'policy.json')
            details = meta['decision']
            feat = torch.load(folder/'policy.pt',map_location='cpu',weights_only=True)['feature']
            fixed,d = controller(feat)
            expected = {39:'F'+d['U'],42:fixed,45:'L'+d['U']}[b]
            if (meta['run_id']!=RID or details['kind']!='Fixed42' or details['U']!=d['U']
                    or details['budget']!=b or details['fixed_route']!=fixed or meta['route']!=expected
                    or meta['calls']!=b or tuple(map(tuple,meta['slots']))!=plan(expected)
                    or _hash(feat)!=meta['sha256']['feature'] or branch['success'] not in (0,1)):
                raise RuntimeError('bad fork action or outcome')
            hashes = {k:v for k,v in meta['sha256'].items() if k not in ('actions','normalized_actions')}
            checks.append((hashes,meta['instruction'],meta['prompt']))
            wins.append(float(branch['success']))
        if checks[0]!=checks[1] or checks[1]!=checks[2]:
            raise RuntimeError('fork conditioning mismatch')
        parents.append(parent)
        observations.append(feat)
        outcomes.append([wins[0]-wins[1],wins[2]-wins[1]])
    if not outcomes:
        raise ValueError('empty replay manifest')
    y = torch.tensor(outcomes,dtype=torch.float32)
    effect = y.abs().sum(-1)>0
    counts = Counter(parents)
    weights = torch.tensor([1./counts[p] for p in parents],dtype=torch.float32)
    info = dict(rows=len(outcomes),parents=len(counts),effective_rows=int(effect.sum()),
                effective_parents=len({p for p,b in zip(parents,effect.tolist()) if b}),
                fast_discordant=int((y[:,0]!=0).sum()),slow_discordant=int((y[:,1]!=0).sum()))
    return torch.stack(observations),y,weights,info


def train_budget(args,rows):
    lsig,data = load_labels(args,rows,'budget_labels')
    sig = stage(ROOT/'adaptive',train_config(args,lsig,'adaptive'))
    stamp = ROOT/'adaptive/done.json'
    if stamp.exists():
        old = read_json(stamp)
        if old['signature']!=sig or old['run_id']!=RID:
            raise ValueError('wrong adaptive stage')
        read_sealed(ROOT/'Adaptive.pt',sig)
        return old
    train,cal = data['train'],data['cal']
    controller = load_router(ROOT/'Fixed42.pt')
    threshold,selector,stats = controller.threshold,controller.selector,controller.stats
    for w in train+cal:
        fixed,d = controller(w['feature'])
        if w['routes']!=[fixed,'F'+d['U'],'L'+d['U']]:
            raise RuntimeError('budget labels do not match frozen selector')
    x = normalize(tensors(train),stats)
    aux = budget_inputs(selector,x,threshold)[3]
    mse = torch.stack([w['mse'] for w in train])
    raw = (mse[:,0:1]+1e-7).log()-(mse[:,1:]+1e-7).log()
    scale = raw.abs().median().clamp_min(.001).item()
    y = (raw/scale).clamp(-6,6)
    replay = dict(rows=0,parents=0,effective_rows=0,effective_parents=0)
    mix = 0.
    if args.branches:
        xf,yf,wf,replay = _replay(args.branches,controller)
        xf = normalize(xf,stats)
        af = budget_inputs(selector,xf,threshold)[3]
        # Bound the influence of dependent or sparse terminal supervision.
        mix = min(.35,replay['effective_parents']/100.)
    def loss(net,idx):
        demo = F.smooth_l1_loss(net(x[idx],aux[idx]),y[idx])
        if not mix:
            return demo
        j = torch.multinomial(wf,len(idx),replacement=True)
        return (1-mix)*demo + mix*F.smooth_l1_loss(net(xf[j],af[j]),yf[j])
    torch.manual_seed(args.seed+3)
    net = Budget()
    updates,history = _fit(args,'adaptive',sig,net,len(x),loss)
    z = normalize(tensors(cal),stats)
    g = torch.cat([net(r[None],budget_inputs(selector,r[None],threshold)[3]) for r in z])
    cost = calibrate(g)
    budgets = scores_to_budget(g,cost)
    logs = []
    for w,b,p in zip(cal,budgets.tolist(),g.tolist()):
        j = {42:0,39:1,45:2}[b]
        logs.append(dict(trajectory=w['trajectory'],t=w['t'],gains=p,budget=b,
                         route=w['routes'][j],mse=w['mse'][j].item(),fixed_mse=w['mse'][0].item()))
    report = dict(run_id=RID,signature=sig,updates=updates,history=history,train_windows=len(x),cal_windows=len(z),
                  fixed_sha256=digest(ROOT/'Fixed42.pt'),loss_scale=scale,branch_summary=replay,
                  terminal_weight=mix,cost=cost,active_mean=budgets.double().mean().item(),
                  budgets=dict(Counter(budgets.tolist())),collapsed=bool(budgets.unique().numel()==1),
                  demo_mse=sum(a['mse'] for a in logs)/len(logs),demo_fixed_mse=sum(a['fixed_mse'] for a in logs)/len(logs))
    save(ROOT/'adaptive/calibration.json',dict(run_id=RID,signature=sig,windows=logs))
    payload = dict(run_id=RID,kind='Adaptive',signature=sig,sources=sources(),selector=selector.state_dict(),
                   threshold=threshold,stats=stats,budget=net.state_dict(),cost=cost)
    _save_weights('Adaptive',payload,report)
    save(stamp,report)
    print('R23_BUDGET_DONE',json.dumps(report),flush=True)
    return report
