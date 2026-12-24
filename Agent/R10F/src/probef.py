"""Fixed R09 training probes. The action view uses EMA. Loss, change prediction and derivatives use online weights."""
from coref import *
from gates09 import deriv,reduce
from model08 import F,masked_action_loss
def gradient(net,s,rank,world,t,micro=16):
    n,nf=s.counts(t)
    gm=gf=None
    for lane in range(rank,8,world):
        for b in split(s.batch(t,lane),micro):
            with amp(s.dev):a,z,_=Experiment.forward(net,b,'F',1.)
            ps=list(net.lora.values())
            m=deriv(a*(world/n),ps);f=deriv(z*(world/nf),ps)
            gm=m if gm is None else gm+m;gf=f if gf is None else gf+f
    gm=reduce(gm,world);gf=reduce(gf,world)
    x=gm.norm().item();y=gf.norm().item()
    assert math.isfinite(x) and math.isfinite(y)
    return dict(step=t,n=n,nf=nf,g_main=x,g_future=y,weighted_future=y*LAM,weighted_ratio=LAM*y/x if x else None,
        cosine=torch.nn.functional.cosine_similarity(gm,gf,dim=0).item() if x and y else None,
        main_hash=hashstate(gm),future_hash=hashstate(gf)),gm,gf
def value_probe(net,opt,s,ep):
    ids=read(C/'windows.json')['indices']
    assert len(ids)==80 and ids==read(R9/'checks/windows.json')['indices']
    dev=s.dev
    noise=torch.randn((1,8,7),generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous().to(dev)
    choices=torch.randint(4,(20,1),generator=torch.Generator().manual_seed(42))
    batches=[]
    values=[];losses=[]
    for j in range(20):
        sel=ids[j*4:j*4+4]
        b=transfer(s.ds[0,sel],s.text,dev)
        y,mask=s.future.targets(sel)
        b['choice']=choices[j].to(dev)
        assert mask.all() and not b['pad'].any()
        tr={}
        net.train()
        with torch.no_grad(),amp(dev):cond,link=net.policy.prefill(b)
        with amp(dev):loss,parts=net.policy.main_loss(b,cond,link,tr)
        with torch.no_grad():
            d=tr['d'][:,None,None];pad=b['pad'][:1];a=b['action'][:1]
            endpoint=tr['z'][:1]-d*tr['v'][:1]
            last=(tr['tau'][:1]==tr['d']).float()
            local=masked_action_loss(tr['v'][:1],tr['sc'],pad)
            end=masked_action_loss(endpoint,a,pad)*last
            grip=F.softplus(-5*a[:,:,6].sign()*endpoint[:,:,6]).mean(1)*last
            values.append(torch.cat([parts,local,end,grip]))
            b['noise']=noise
            net.eval()
            with amp(dev):
                cond,_=net.policy.prefill(b)
                h=net.policy.h4(noise,cond,1.)
                pred=net.head(h.mean(1)).float().reshape_as(y).cpu()
            losses.append(((pred-y).square().flatten(1).mean(1),y.square().flatten(1).mean(1)))
            batches.append(b)
        del tr,loss,cond,parts
    total,fm,sc,nfm,nsc,local,end,grip=torch.stack(values).sum(0).tolist()
    assert (nfm,nsc)==(60,20) and math.isclose(sc,local+.5*end+.1*grip,rel_tol=2e-5)
    main=dict(main=total/80,fm=fm/60,sc=sc/20,local=local/20,end_last=end/20,grip_last=grip/20)
    changes,baseline=[torch.cat(x).mean().item() for x in zip(*losses)]
    initial=origin();raw=clone(net.lora)
    def distance(left,right):
        return math.sqrt(sum((v.detach().cpu().double()-right[k].double()).square().sum().item() for k,v in left.items()))
    delta=dict(online=distance(raw,initial['lora']),ema=distance(opt.ema,initial['ema']),head=distance(net.head.state_dict(),initial['head']))
    with torch.no_grad():
        assign(net.lora,opt.ema)
        actions=[]
        for b in batches:
            with amp(dev):out=net.policy.rollout(b,5)
            actions.append((s.ds.a.backward(out),s.ds.a.backward(b['action'])))
        p,t=(torch.cat(v) for v in zip(*actions))
        diff=(p-t).double()
        action=dict(first6_l1=diff[:,:,:6].abs().mean().item(),first6_mse=diff[:,:,:6].square().mean().item(),
            grip_l1=diff[:,:,6].abs().mean().item(),grip_command_errors=int(((1-2*p[...,6]).sign()!=(1-2*t[...,6]).sign()).sum()),grip_commands=640,
            errors=diff.cpu().tolist())
        assign(net.lora,raw)
    assert hashstate(raw)==hashstate(net.lora)
    net.train()
    return dict(kind='training only',epoch=ep,step=opt.cursor,indices=ids,online_loss=main,train_future_mse=changes,
        zero_mse=baseline,ema_N5=action,distance_from_F3=delta,head=hashstate(net.head.state_dict()),online=hashstate(raw),ema=hashstate(opt.ema))
def probe(net,opt,s,ep,rank,world,path):
    old=rng();before=hashstate(opt.dump())
    net.train()
    micro=read(P/'manifest.json')['micro'] if world==8 else 16
    g,_,_=gradient(net,s,rank,world,s.info['gradient_probe'],micro)
    g['micro']=micro
    if rank==0:
        q=value_probe(net,opt,s,ep)
        q.update(gradient=g,world=world)
        if ep==3:
            prev=read(R9/'checks/probe_F_ep3.json')
            assert prev['ema_actions']['N5']['error']==q['ema_N5']['errors']
            print('F3 probe', [(k,prev[k],q[k]) for k in ('train_future_mse','zero_mse')],prev['gradient'],g,flush=True)
            assert prev['train_future_mse']==q['train_future_mse'] and prev['zero_mse']==q['zero_mse']
            for k in ('g_main','g_future','weighted_ratio'):
                if micro==16:assert math.isclose(prev['gradient'][k],g[k],rel_tol=2.e-5)
                else:g['change_vs_16_'+k]=g[k]-prev['gradient'][k]
            assert all(q[k]==read(C/'G0_assets.json')['hashes'][a] for k,a in [('online','lora'),('ema','ema'),('head','head')])
        save(path,q)
    if world>1:dist.barrier()
    restore_rng(old)
    assert hashstate(rng())==hashstate(old) and hashstate(opt.dump())==before
    assert all(p.grad is None for p in net.parameters())
