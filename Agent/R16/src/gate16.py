"""OOF-only Gate fitting, dev error selection and the immutable R16 model bundle."""
import csv
import io
import math
from pathlib import Path
import numpy as np
import torch
import train16 as T
import model16 as M
from diagnosis16 import decompose


def join(d,o):
    rec=T.read('checks/fill.json')
    assert rec['status']=='PASS' and rec['sha256']==T.filehash('results/filled.npz')
    assert rec['joined_sha256']==T.filehash('cache/gate_labels.npz')
    ii,jj=np.where(d['u']==o['u'][:,None])
    assert len(set(ii))==len(ii)==rec['reused'] and (jj>0).all()
    reused=np.zeros(len(d['key']),dtype=bool)
    reused[ii]=True
    with np.load('results/filled.npz') as r:
        j=r['index']
        assert np.array_equal(np.sort(j),np.flatnonzero(~reused))
        assert np.array_equal(d['key'][j],r['key']) and np.array_equal(o['u'][j],r['u'])
        e=np.full(len(reused),np.nan)
        e[ii]=d['E'][ii,jj]
        e[j]=r['E']
    with np.load('cache/gate_labels.npz') as labels:
        for k,v in dict(key=d['key'],u=o['u'],E=e,E0=d['E'][:,0],reused=reused).items():
            assert np.array_equal(labels[k],v)
    assert len(e)==rec['total']==30598 and (e>=0).all() and np.isfinite(e).all()
    delta=d['E'][:,0]-e
    w=d['E'][:,0]+e+1.e-6
    target=delta/w
    weight=w/w.mean()
    assert target.min()<0<target.max() and np.all(weight>0)
    assert np.allclose(target*w,delta,rtol=1e-14,atol=1e-15)
    return target,weight,float(w.mean())


def selector():
    rec=T.read('checks/final.json')
    assert rec['status']=='PASS' and rec['sha256']==T.filehash(rec['path'])
    ck=T.read_pt(rec['path'])
    assert ck['signature']==rec['signature'] and ck['epoch']==4 and ck['cursor']==30598
    assert ck['config']['tag']=='final' and not ck['sandbox']
    model=M.selector(ck['config']['pair'])
    model.load_state_dict(ck['model'])
    return model.eval().requires_grad_(False),ck


def input16(x,proposal,stats):
    u,score,gap=proposal
    z=(torch.from_numpy(x)-stats['mean'])/stats['std']
    return M.gate_input(z,torch.from_numpy(u),torch.from_numpy(score),torch.from_numpy(gap),
                        M.tables()[0],stats['mu'],stats['sd'])


def stats_for(ck,o,mean_weight):
    scalar=np.column_stack([o['score'],o['gap']]).astype('float64')
    return dict(**ck['stats'],mu=torch.tensor(scalar.mean(0),dtype=torch.float32),
        sd=torch.tensor(scalar.std(0).clip(1e-6),dtype=torch.float32),mean_weight=mean_weight)


def gate_stage():
    d=T.data('train')
    o=T.verified_oof(d)
    target,weight,mean_weight=join(d,o)
    model,ck=selector()
    stats=stats_for(ck,o,mean_weight)
    x=input16(d['x'],(o['u'],o['score'],o['gap']),stats)
    assert x.shape==(30598,7184) and torch.isfinite(x).all()
    assert torch.all(x[:,7176:7182].sum(1)==3)
    assert torch.equal(x[:,7176:7182],M.tables()[0][o['u']-1])
    # Save the blind dev tensor as a consistency check for every pass.
    dev=T.data('dev')
    proposal=T.predict(model,stats,dev['x'])
    sample=dict(keys=d['key'].astype(str).tolist(),x=x,y=torch.tensor(target,dtype=torch.float32),
        weight=torch.tensor(weight,dtype=torch.float32),
        dev=dict(x=input16(dev['x'],proposal,stats),u=torch.from_numpy(proposal[0]),E=dev['E']))
    extra={p:T.filehash(p) for p in ('src/gate16.py','checks/final.json','checks/fill.json',
        'plans/oof.json','plans/oof.npz','cache/dev.npz','results/filled.npz','cache/gate_labels.npz')}
    cfg=T.configuration('gate',d['key'],extra)
    T.sandbox(cfg,sample,stats)
    class GateFit(T.Fit):
        @torch.no_grad()
        def validate(self):
            replay=T.predict(model,stats,dev['x'])
            assert all(np.array_equal(a,b) for a,b in zip(proposal,replay))
            fresh=input16(dev['x'],replay,stats)
            assert torch.equal(fresh,self.d['dev']['x'])
            self.d['dev'].update(x=fresh,u=torch.from_numpy(replay[0]))
            return super().validate()
    t=GateFit(cfg,sample,stats).train()
    best=t.path/'best.pt'
    assert t.receipt(best)
    winner=min(t.s['history'],key=lambda a:a['error'])
    assert winner['epoch']==t.s['best_epoch'] and winner['error']==t.s['best_error']
    summary=dict(status='PASS',signature=t.sig,n=t.n,path=str(best.relative_to(T.ROOT)),
        sha256=T.filehash(best),latest_sha256=T.filehash(t.latest),mean_weight=mean_weight,
        epoch=t.s['epoch'],step=t.s['step'],best_epoch=t.s['best_epoch'],best_error=t.s['best_error'],
        history=t.s['history'],dev_proposals_recomputed_each_epoch=True,
        positive=int((target>0).sum()),negative=int((target<0).sum()),zero=int((target==0).sum()))
    T.lockjson('checks/gate.json',summary)
    print('TRAIN_GATE',summary,flush=True)


def methods(dev,r,u):
    i=np.arange(len(r))
    E=dev['E']
    ids={'P42':np.zeros_like(r),'BS2-42':np.ones_like(r),'R15':dev['r15'],'R16':r,
         'Selector':u,'perfect_switch':np.where(E[i,u]<E[:,0],u,0),'dev_oracle':E.argmin(1)}
    rows={}
    for k,a in ids.items():
        rows[k]=dict(n=len(a),split=int(np.count_nonzero(a)),split_rate=float((a!=0).mean()),
                     **{j:float(dev[j][i,a].mean()) for j in ('E','E6','Eg')})
    return rows


def subset(delta,a):
    d=delta[a]
    return dict(n=len(d),mean_delta=float(d.mean()) if len(d) else None,
        win=int((d>0).sum()),tie=int((d==0).sum()),loss=int((d<0).sum()))


def distribution(values):
    def stats(v):
        return dict(mean=float(v.astype('float64').mean()),std=float(v.astype('float64').std()),
                    p05_p50_p95=np.quantile(v,[.05,.5,.95]).tolist())
    u,score,gap=values
    c=np.bincount(u,minlength=21)
    return dict(counts=c.tolist(),frequencies=(c/len(u)).tolist(),score=stats(score),gap=stats(gap))


def save_csv(path,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    T.atomic(path,f.getvalue().encode('utf-8'))


def tensorhash(a):
    return T.sha(a.contiguous().numpy().tobytes())


def package(ck,best,rec):
    audit=T.read('checks/audit.json')
    src='../R15/plans/deployment.json'
    assert T.filehash(src)==audit['files'][src]
    old=T.read(src)['spec']
    protocol={k:v for k,v in old.items() if k not in ('router_sha256','signature_sha256','case','code_sha256')}
    protocol.update(case='R16',harness_commit='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8',
                    dtype='F5 FP32 BF16 autocast, pooled features and both heads FP32',
                    threshold=0.,rule=M.RULE,feature='R15 V4, V4-V3, text, state',
                    selector_score='centered six main effects plus intercept and optional orthogonal pair residual')
    X,P=M.tables()
    arrays={k:best['stats'][k] for k in ('mean','std','mu','sd')}
    arrays.update(X=X,P=P)
    source={p:T.filehash(p) for p in ('checks/audit.json','plans/selector_choice.json','plans/folds.json',
         'plans/oof.json','plans/oof.npz','plans/missing_pairs.jsonl','checks/propose.json',
         'checks/final.json','checks/gate.json','checks/fill.json','checks/restart_selector.json',
         'checks/restart_gate.json','src/model16.py','src/train16.py','src/gate16.py',
         'src/diagnosis16.py','../R15/src/labels_features.py','../R15/plans/deployment.json')}
    spec=dict(pair=ck['config']['pair'],selector_sha256=T.read('checks/final.json')['sha256'],
        gate_sha256=rec['sha256'],selector_epoch=4,gate_epoch=best['epoch'],source=source,
        protocol=protocol,array_sha256={k:tensorhash(v) for k,v in arrays.items()},paths=M.PATHS,pairs=M.PAIRS)
    signature=T.sha(T.canonical(spec))
    pkg=dict(signature=signature,step=best['step'],epoch=best['epoch'],paths=M.PATHS,pairs=M.PAIRS,
        pair=spec['pair'],selector=ck['model'],gate=best['model'],rule=M.RULE,protocol=protocol,**arrays)
    path=Path('weights/router.pt')
    if path.exists():
        T.equal_state(pkg,T.read_pt(path))
    else:T.dump(path,pkg,True)
    h=T.filehash(path)
    T.lockjson('weights/router.json',dict(sha256=h,router_code=source['src/model16.py'],
        signature=signature,pair=spec['pair'],rule=M.RULE,epoch=best['epoch']))
    return dict(signature=signature,router_sha256=h,**spec)


@torch.inference_mode()
def freeze_stage():
    rec=T.read('checks/gate.json')
    assert rec['status']=='PASS' and rec['sha256']==T.filehash(rec['path'])
    assert rec['latest_sha256']==T.filehash('checkpoints/gate/latest.pt')
    best=T.read_pt(rec['path'])
    assert not best['sandbox'] and best['epoch']==rec['best_epoch']
    assert best['signature']==rec['signature'] and best['cursor']==30598
    assert all(T.filehash(k)==v for k,v in best['config']['extra'].items())
    final,ck=selector()
    gate=M.gate()
    gate.load_state_dict(best['model'])
    gate.eval().requires_grad_(False)
    d=T.data('train')
    o=T.verified_oof(d)
    _,_,mean_weight=join(d,o)
    stats=stats_for(ck,o,mean_weight)
    T.equal_state(stats,best['stats'])
    dev=T.data('dev')
    proposal=T.predict(final,stats,dev['x'])
    u,score,gap=proposal
    dx=input16(dev['x'],proposal,stats)
    raw=torch.cat([gate(t)[:,0] for t in dx.split(256)])
    r=M.decide(torch.from_numpy(u),raw).numpy()
    rows=methods(dev,r,u)
    assert rows['R16']['E']==rec['best_error']==min(k['error'] for k in rec['history'])
    deploy=package(ck,best,rec)
    online=M.load_router('weights/router.pt','cpu')
    got=torch.cat([online(torch.from_numpy(x)) for x in np.array_split(dev['x'],math.ceil(len(r)/256))])
    assert np.array_equal(got.numpy(),r)
    i=np.arange(len(r))
    delta=dev['E'][:,0]-dev['E'][i,u]
    actual=(r>0)*delta
    potential=np.maximum(delta,0.)
    assert abs(rows['P42']['E']-rows['R16']['E']-actual.mean())<1e-14
    assert abs(rows['P42']['E']-rows['perfect_switch']['E']-potential.mean())<1e-14
    counts=[dict(u=k,mask=''.join(map(str,M.PATHS[k])),proposed=int((u==k).sum()),
             accepted=int((r==k).sum()),**subset(delta,u==k)) for k in range(1,21)]
    details=decompose(dev['E'],dev['E6'],dev['Eg'],dev['task'],r,u)
    distributions=dict(oof=distribution((o['u'],o['score'],o['gap'])),
        final_train=distribution(T.predict(final,stats,d['x'])),final_dev=distribution(proposal))
    shift={}
    for name in ('final_train','final_dev'):
        a,b=distributions['oof'],distributions[name]
        shift[name]=dict(total_variation=float(np.abs(np.subtract(a['frequencies'],b['frequencies'])).sum()/2),
            score_mean_shift=b['score']['mean']-a['score']['mean'],gap_mean_shift=b['gap']['mean']-a['gap']['mean'])
    fill=T.read('checks/fill.json')
    report=dict(status='PASS',signature=deploy['signature'],router_sha256=deploy['router_sha256'],
        dev_only=True,n=len(i),methods=rows,proposal_ids=u.tolist(),dev_ids=r.tolist(),
        best_epoch=rec['best_epoch'],best_error=rec['best_error'],history=rec['history'],pair=deploy['pair'],
        distributions=distributions,shift=shift,decomposition=details,accepted=subset(delta,r>0),
        rejected=subset(delta,r==0),counts=counts,actual_gain=float(actual.mean()),
        available_gain=float(potential.mean()),missing=fill['missing'],reused=fill['reused'],
        independent_actions=fill['verified_from_actions'],beats_P42=rows['P42']['E']>rows['R16']['E'],
        beats_R15=rows['R15']['E']>rows['R16']['E'],gate_min=float(raw.min()),gate_max=float(raw.max()),
        all_P42=bool(np.all(r==0)),clean_reload_equal=True,distinct_paths=int(len(np.unique(r))))
    T.lockjson('results/offline.json',report)
    T.locknpz('results/offline_dev.npz',key=dev['key'],decision=r,proposal=u,score=score,
              gap=gap,gate=raw.numpy(),delta=delta,actual=actual,available=potential)
    save_csv('results/offline.csv',[dict(method=k,**v) for k,v in rows.items()])
    save_csv('results/offline_masks.csv',counts)
    T.lockjson('plans/deployment.json',deploy)
    print('FREEZE',rows,details['all'],shift,'locked',deploy['signature'],flush=True)
