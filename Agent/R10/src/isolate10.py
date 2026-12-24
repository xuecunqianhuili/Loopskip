"""G2. Replay identical global batches with original C and restored headless C3, discarding all updates."""
from core10 import *
from stream10 import Stream,split
import state09,gc,datetime
from devices import require
def prepare():
    r=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['RANK'])==r and int(os.environ['WORLD_SIZE'])==8
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in range(8)]
    require(r,r);dev=torch.device('cuda',r)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=30))
    return r,dev
def gather(obj):
    out=[None]*8;dist.all_gather_object(out,obj);return out
def average(ps):
    flat=torch.cat([p.grad.flatten() for p in ps])
    dist.all_reduce(flat);flat.div_(8)
    torch.nn.utils.vector_to_parameters(flat,[p.grad for p in ps])
    return flat
def replay(old,stream,rank,dev,micro):
    x=origin()
    if old:
        net=Experiment(init=False).to(dev).train()
        opt=state09.Optim(net);opt.restore(x)
        policyopt=opt.opt[0]
        rates=[v['lr'] for v in x['schedulers']]
        state09.lr=lambda t:rates
        head=list(net.head.parameters())
    else:
        net=Continuation(x).to(dev).train()
        opt=State(net,x);policyopt=opt.opt
    ps=list(net.lora.values())
    restore_rng(x['rng_states'][rank])
    assert hashstate(rng())==hashstate(x['rng_states'][rank])
    assert hashstate(net.lora)==hashstate(x['lora'])
    assert hashstate(policyopt.state_dict())==hashstate(x['optimizers'][0])
    frozen=frozen_hash(net)
    assert frozen==read(C/'G0.json')['frozen']
    torch.cuda.reset_peak_memory_stats();records=[]
    for t in [6511,6512,6513]:
        b=stream.batch(t,rank,aux=old)
        n=stream.count(t)
        if old:
            nf=torch.tensor(b['future_mask'].sum().item(),device=dev);dist.all_reduce(nf)
            assert nf.item()>0
        for layer in adapters(net.policy.action).values():layer.count=0
        loss=torch.zeros(5,device=dev)
        for z in split(b,micro):
            with amp(dev):
                if old:
                    main,aux,parts=net(z,'C',x['contract']['lam'])
                    disconnected=torch.autograd.grad(aux,ps,allow_unused=True,retain_graph=True)
                    assert all(a is None for a in disconnected)
                    objective=main*(8/n)+aux*(8/int(nf))
                else:
                    main,parts=net(z)
                    objective=main*(8/n)
            objective.backward()
            loss+=parts
            del main,parts,objective,z
        calls=set(m.count for m in adapters(net.policy.action).values())
        assert calls=={(16 if old else 12)*(16//micro)}
        assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
        local=hashstate([p.grad for p in ps])
        dist.all_reduce(loss)
        flat=average(ps);grad=hashstate(flat)
        assert flat.norm()>0
        if old:
            assert average(head).norm()>0
            _,norms=opt.update(t,x['contract']['lam'],True)
            gn=norms[0]
        else:gn=opt.update(t)
        assert math.isfinite(gn) and gn>0
        records.append(dict(t=t,input=stream.meta['lanes'][t-START-1][rank],rng=hashstate(rng()),parts=loss.tolist(),loss=loss[0].item()/n,
            local_lora=local,average_lora=grad,preclip=gn,clip=min(1.,1./(gn+1e-6)),lr=policyopt.param_groups[0]['lr'],
            online=hashstate(net.lora),optimizer=hashstate(policyopt.state_dict()),ema=hashstate(opt.ema)))
    assert frozen_hash(net)==frozen
    return records,torch.cuda.max_memory_reserved()/2**30
def run(rank,dev,micro):
    s=Stream(dev,gate=True)
    old,peakold=replay(True,s,rank,dev,micro)
    gc.collect();torch.cuda.empty_cache()
    pure,peakpure=replay(False,s,rank,dev,micro)
    report=gather(dict(rank=rank,old=old,pure=pure,peak_reserved_original=peakold,peak_reserved_pure=peakpure))
    if rank==0:
        save(C/f'isolation_{micro}_{time.time_ns()}.json',report)
        assert all(y['old']==y['pure'] for y in report)
        assert all(len(set(row['pure'][j][field] for row in report))==1 for field in ['average_lora','online','optimizer','ema'] for j in range(3))
        evidence=dict(status='PASS',utc=now(),micro=micro,accumulation=16//micro,world=8,records=report,actual_future_lora=0,
            reduction='local gradients then explicit equal global rank averages for each collection',unchanged_frozen=True,
            initial=ROOTID['checkpoint'],counterfactual='R09 probes run ratio using arm F outside the optimizer, original C detaches h4',
            peak_reserved_GiB=max(y['peak_reserved_pure'] for y in report))
        save(C/'G2.json',evidence)
        print('G2 PASS',micro,evidence['peak_reserved_GiB'])
    dist.barrier()
if __name__=='__main__':
    r,dev=prepare()
    try:run(r,dev,int(sys.argv[1]))
    finally:dist.destroy_process_group()
