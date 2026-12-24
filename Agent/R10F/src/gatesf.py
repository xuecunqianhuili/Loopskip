from probef import *
from gates09 import isolation,flat
from devices import require
import gc,datetime
def backend(gpu,rank):
    require(gpu,rank)
    dev=torch.device('cuda',rank)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    torch.manual_seed(42)
    return dev
def prepare():
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['RANK'])==rank and int(os.environ['WORLD_SIZE'])==8
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in range(8)]
    dev=backend(rank,rank)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=45))
    return rank,dev
def gather(x):
    xs=[None]*8;dist.all_gather_object(xs,x);return xs
def original(s):
    x=origin();net=Experiment(init=False).to(s.dev).train()
    opt=Optim(net);opt.restore(x)
    restore_rng(x['rng_states'][0])
    assert hashstate(opt.dump()['head'])==hashstate(x['head'])
    assert hashstate(opt.dump()['optimizers'])==hashstate(x['optimizers'])
    before=frozen_hash(net)
    iso=isolation(net,s,s.dev)
    assert iso['arms']['C']['future_gradient']==0 and iso['arms']['F']['future_gradient']>0
    out=update_trial(s,net,opt,16,True)
    assert frozen_hash(net)==before
    return iso,out
def update_trial(s,net,opt,micro,old=False):
    t=6511;n,nf=s.counts(t);ps=list(net.lora.values());hs=list(net.head.parameters())
    g,gm,gf=gradient(net,s,0,1,t)
    assert g['g_main']>1e-10 and g['g_future']>1e-10
    parts=[];traces=[];tot=[]
    for lane in range(8):
        b=s.batch(t,lane)
        for z in split(b,micro):
            tr={}
            with amp(s.dev):m,f,r=net(z,'F',LAM,tr)
            assert tr['h4'].requires_grad and tr['h4'].shape==(micro,8,512)
            (m*(1/n)+f*(1/nf)).backward()
            traces.append({k:hashstate(tr[k]) for k in ('h4','pred','d','tau','fm','sc')})
            tot.append([m.item(),f.item()]);parts.append(r)
    grad=flat([p.grad for p in ps])
    gh=flat([p.grad for p in hs])
    assert grad.isfinite().all() and gh.isfinite().all() and gh.norm()>0
    assert all(p.requires_grad==(p.grad is not None) for p in net.parameters())
    relative=((grad-gm)-gf*LAM).norm().item()/(LAM*gf.norm().item())
    if micro==16:assert relative<=1e-4,relative
    if old:
        prior=state09.lr
        try:
            state09.lr=lambda t:list(RATES)
            _,norms=opt.update(t,LAM,True)
        finally:state09.lr=prior
    else:norms=opt.update(t)
    state=opt.dump()
    rec=dict(t=t,gradient=g,relative_recomposition=relative,grad_lora=hashstate(grad),unweighted_head_grad=hashstate(gh),
        trace=traces,loss_sums=tot,main=sum(x[0] for x in tot)/n,future=sum(x[1] for x in tot)/nf,
        stats=torch.stack(parts).sum(0).tolist(),norms=norms,lr=RATES,
        after={k:hashstate(state[k]) for k in ('lora','ema','head','optimizers')},rng=hashstate(rng()))
    return rec,grad.cpu(),gh.cpu()
def run(gpu):
    dev=backend(gpu,0);s=Stream(dev)
    iso,ref=original(s)
    print(now(),'R09 reference and detach tests passed',ref[0]['relative_recomposition'])
    gc.collect();torch.cuda.empty_cache()
    x=origin();net=FullF(x).to(dev);opt=State(net,x)
    restore_rng(x['rng_states'][0])
    f=frozen_hash(net)
    assert f==read(C/'G0_assets.json')['frozen']
    probe(net,opt,s,3,0,1,C/'probe_reference_F3.json')
    print(now(),'F3 fixed 80 pass')
    q=update_trial(s,net,opt,16)
    assert q[0]==ref[0] and torch.equal(q[1],ref[1]) and torch.equal(q[2],ref[2])
    assert f==frozen_hash(net)
    assert read(C/'merge_F3.json')['status']=='PASS' and read(C/'merge_F3.json')['hashes']==read(R9/'checks/merge_F.json')['hashes']
    save(C/'G0.json',dict(status='PASS',assets=digest(C/'G0_assets.json'),probe=digest(C/'probe_reference_F3.json'),
        sample=digest(C/'sample_audit.json'),reencode=digest(C/'future_reencode.json'),utc=now()))
    save(C/'G1.json',dict(status='PASS',deployment=digest(C/'merge_F3.json'),original=ref[0],extension=q[0],exact=True,gpu=gpu,utc=now()))
    save(C/'G2.json',dict(status='PASS',isolation=iso,global_gradient=q[0]['gradient'],relative_recomposition=q[0]['relative_recomposition'],
        limit=1e-4,frozen=f,gpu=gpu,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,peak_GiB=torch.cuda.max_memory_allocated()/2**30,utc=now()))
    print(now(),'G0 G1 G2 PASS')
if __name__=='__main__':run(int(os.environ['R08_GPU']))
