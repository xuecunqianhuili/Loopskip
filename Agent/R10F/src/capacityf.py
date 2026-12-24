"""Memory and gradient checks for the two permitted accumulation schedules. Discard all updates."""
from gatesf import *
def measure(s,micro):
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    x=origin();net=FullF(x).to(s.dev).train();o=State(net,x)
    restore_rng(x['rng_states'][0])
    t=6511;n,nf=s.counts(t)
    ps=list(net.lora.values());gs=[torch.zeros(1572864,device=s.dev) for i in range(2)]
    tot=torch.zeros(2,device=s.dev)
    for r in range(8):
        b=s.batch(t,r)
        for z in split(b,micro):
            with amp(s.dev):m,f,_=Experiment.forward(net,z,'F',1.)
            gs[0]+=deriv(m/n,ps);gs[1]+=deriv(f/nf,ps)
            del m,f
            with amp(s.dev):m,f,_=net(z)
            (m*(1/n)+f*(1/nf)).backward()
            tot+=torch.stack((m.detach()/n,f.detach()/nf))
            del m,f
    g=flat([p.grad for p in ps])
    e=(g-gs[0]-LAM*gs[1]).norm()/(LAM*gs[1].norm())
    assert e.item()<=1.e-4 and all(v.norm()>1.e-10 for v in gs)
    norm=o.update(t)
    rec=dict(status='PASS',micro=micro,accum=16//micro,step=t,losses=tot.tolist(),norm=norm,relative_recomposition=e.item(),
        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        gpu=int(os.environ['R08_GPU']),sample=s.meta['step_sha256'][0],aux=s.aux['aux_steps'][0],utc=now())
    print(rec,flush=True)
    return rec,[q.cpu() for q in [*gs,g,flat(net.lora.values()),flat(o.ema.values())]]
if __name__=='__main__':
    dev=backend(int(os.environ['R08_GPU']),0);s=Stream(dev)
    base,ref=measure(s,16)
    for m in [8,4]:
        p=C/f'accum_{m}.json'
        q,x=measure(s,m)
        q['relative_L2_vs_m16']={k:float((l-r).norm()/r.norm()) for k,l,r in zip(('g_main','g_future','g_total','after','ema'),x,ref)}
        q['baseline']=base
        if not p.exists():save(p,q)
