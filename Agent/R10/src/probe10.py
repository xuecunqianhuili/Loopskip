"""Fixed 80 training windows. The action path uses EMA; the loss probe uses online factors."""
from core10 import *
from data08 import transfer
from model08 import F,masked_action_loss
def probe(net,opt,stream,ep):
    device=stream.dev
    old=rng();online=clone(net.lora)
    ids=read(C/'windows.json')['indices']
    assert len(ids)==80 and ids==read(R9/'checks/windows.json')['indices']
    noise=torch.randn((1,8,7),generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous().to(device)
    probe_choices=torch.randint(4,(20,1),generator=torch.Generator().manual_seed(42))
    grad=[torch.zeros_like(p) for p in net.lora.values()]
    accum=torch.zeros(8,device=device)
    batches=[]
    net.train()
    for j in range(20):
        b=transfer(stream.ds[0,ids[j*4:j*4+4]],stream.text,device)
        assert b['valid'].all() and not b['pad'].any()
        b['choice']=probe_choices[j].to(device)
        tr={}
        with torch.no_grad(),amp(device):cond,link=net.policy.prefill(b)
        with amp(device):loss,parts=net.policy.main_loss(b,cond,link,tr)
        g=torch.autograd.grad(loss/80,list(net.lora.values()))
        with torch.no_grad():
            accum[:5]+=parts
            torch._foreach_add_(grad,g)
            d=tr['d'][:,None,None];clean=b['action'][:1]
            pad=b['pad'][:1]
            point=tr['z'][:1]-d*tr['v'][:1]
            last=(tr['tau'][:1]==tr['d']).float()
            accum[5]+=(masked_action_loss(tr['v'][:1],tr['sc'],pad)).sum()
            accum[6]+=(masked_action_loss(point,clean,pad)*last).sum()
            accum[7]+=(F.softplus(-5*clean[:,:,6].sign()*point[:,:,6]).mean(1)*last).sum()
        b['noise']=noise;batches.append(b)
        del loss,parts,tr,g,cond
    total,fm,sc,nfm,nsc,local,end,grip=accum.tolist()
    assert nfm==60 and nsc==20 and math.isclose(sc,local+.5*end+.1*grip,rel_tol=2e-5,abs_tol=1e-8)
    diag=dict(main=total/80,fm=fm/60,sc=sc/20,local=local/20,end_last=end/20,grip_last=grip/20,
              gradient=torch.cat([v.flatten() for v in grad]).norm().item())
    initial=origin()
    def distance(a,b):
        return math.sqrt(sum((v.detach().cpu().double()-b[k].double()).square().sum().item() for k,v in a.items()))
    distances=dict(online=distance(net.lora,initial['lora']),ema=distance(opt.ema,initial['ema']))
    with torch.no_grad():
        assign(net.lora,opt.ema)
        net.eval();actions=[]
        for b in batches:
            with amp(device):out=net.policy.rollout(b,5)
            actions.append((stream.ds.a.backward(out),stream.ds.a.backward(b['action'])))
        p,t=(torch.cat(v) for v in zip(*actions))
        diff=(p-t).double()
        action=dict(first6_l1=diff[:,:,:6].abs().mean().item(),first6_mse=diff[:,:,:6].square().mean().item(),
                    grip_l1=diff[:,:,6].abs().mean().item(),grip_command_errors=int(((1-2*p[...,6]).sign()!=(1-2*t[...,6]).sign()).sum()),grip_commands=640,
                    errors=diff.cpu().tolist())
        assign(net.lora,online);net.train()
    restore_rng(old)
    assert hashstate(net.lora)==hashstate(online) and hashstate(old)==hashstate(rng())
    if ep==3:
        prior=read(R9/'checks/probe_C_ep3.json')['ema_actions']['N5']
        assert prior['error']==action['errors'] and prior['grip_command_errors']==action['grip_command_errors']
    save(C/f'probe_ep{ep}.json',dict(kind='training only',epoch=ep,step=opt.t,indices=ids,online_loss=diag,ema_N5=action,distance_from_C3=distances))
