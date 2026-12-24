"""Every worker admits one GPU by UUID, then claims entire B4 train batches."""
from offmatrix import *
import argparse, traceback
from devices import env_for, occupancy, MAP, require
def scene(i):
    load=occupancy(i)
    if 'error' in load:raise RuntimeError(str(load))
    return load
def backend(torch):
    c=torch.backends.cuda
    return dict(flash=c.flash_sdp_enabled(),mem_efficient=c.mem_efficient_sdp_enabled(),
        math=c.math_sdp_enabled(),matmul_tf32=c.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'))
def run(i,group,pilot):
    plan,batch=inputmeta();r=labels(plan,group)
    pending=[j for j in range(240) if not filename(group,j).exists()]
    if group=='core' and not pending and not pilot:lock_candidates();return
    if group=='extra':
        assert completed('core',240) and len(r)==82 and not set(r)&set(labels(plan,'core'))
        if not pending:return
    start=scene(i);event('admission',group=group,load=start,pilot=pilot)
    if start['available_mib']<8200:raise SystemExit(75)
    os.environ.update(env_for([i]))
    import torch, paths14
    require(i)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(6600/81920)
    assert paths14.WEIGHT==FWEIGHT and digest(FWEIGHT)==F5SHA
    protocol=read('checks/protocol.json')
    assert protocol['status']=='PASS' and protocol['sdpa']==backend(torch)
    assert batch['noise']==protocol['spec']['noise_sha256'] and protocol['spec']['model_sha256']==F5SHA
    assert plan['stats']==protocol['stats_sha256']
    if not pilot:
        gate=read('checks/step0.json')
        assert gate['status']=='PASS' and gate['paths_sha256']==digest(paths14.__file__) and gate['model']==F5SHA
    p=paths14.Resident()
    assert not p.net.training and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    prompts=read(ROOT/'data/prepared/libero/prompts.json')
    def getargs(j):
        path=Path(f'cache/off/{j:03d}.npz')
        assert digest(path)==batch['batches'][j]['sha256']
        a=arrays(path)
        args=p.inputs(torch.from_numpy(a['image']),torch.from_numpy(a['state']),[prompts[k] for k in a['prompt']])
        arr=[v.cpu().numpy() for v in args]
        assert [sha(b''.join(t.tobytes() for t in row)) for row in zip(*arr)]==batch['batches'][j]['inputs']
        assert all(sha(x.tobytes())==batch['noise'] for x in arr[-1])
        assert np.array_equal(p.action.forward(torch.tensor(a['gt_raw'],device=p.device)).cpu().numpy(),a['gt'])
        return a,args
    def equal(x,y):
        return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    @torch.inference_mode()
    def test():
        t=time.perf_counter();a,args=getargs(0)
        frame=p.prefill(args,features=True);pooled=paths14.pool(frame)
        assert equal(pooled[:,-8:],p.state.forward(args[1]))
        check=['F36','X30_123','R30_123','F150','X138_123','R138_123'] if group=='core' else r[:3]+r[-3:]
        out=p.many(frame,check)
        alt=p.prefill(args)
        for k in check:
            assert equal(out[k],p.act(alt,k,normalized=True)),k
            assert equal(p.action.backward(out[k]),p.act(frame,k)),k
        torch.cuda.synchronize()
        measured=dict(s=time.perf_counter()-t,paths=check,peak_MiB=torch.cuda.max_memory_reserved()/2**20,load=scene(i),
                      same_as_individual=True,features=pooled.shape,group=group,paths14_sha=digest(paths14.__file__))
        print('Offline device check',measured);event('device_verified',**measured)
    @torch.inference_mode()
    def compute(j):
        t=time.perf_counter();a,args=getargs(j)
        frame=p.prefill(args,features=group=='core')
        extra={} if group!='core' else dict(features=paths14.pool(frame).cpu().numpy())
        torch.cuda.synchronize();t1=time.perf_counter()
        predictions=p.many(frame,r)
        u=torch.stack([predictions[k] for k in r],dim=1)
        physical=p.action.backward(u)
        cmd=torch.sign(1-2*physical[...,6]).to(torch.int8)
        assert torch.isfinite(u).all() and torch.isfinite(physical).all()
        assert sha(frame.z[0].cpu().numpy().tobytes())==batch['noise']
        assert u.dtype==physical.dtype==torch.float32
        fields={k:a[k] for k in ('key','input_sha256','gt','gt_cmd','gt_raw')}
        fields.update(extra,run=manifest,noise=batch['noise'],batch=j,route=r,
            physical=physical.cpu().numpy(),u=u.cpu().numpy(),cmd=cmd.cpu().numpy(),evaluations=p.prefix_evals)
        torch.cuda.synchronize()
        info=dict(batch=j,s=time.perf_counter()-t,preparation_s=t1-t,evals=p.prefix_evals,peak_MiB=torch.cuda.max_memory_reserved()/2**20,
                  free_MiB=torch.cuda.mem_get_info()[0]//2**20,gpu=i,uuid=MAP[i]['visible'],egl=None,group=group)
        if group=='core':assert p.prefix_evals==60+8+140+5,p.prefix_evals
        if pilot:event('pilot',**info)
        else:
            h=writer(group,j,**fields)
            event('committed',sha256=h,**info)
        print(now(),info,flush=True)
    test()
    if pilot:
        manifest='pilot'
        compute(0)
        return
    config=dict(paths14=digest(paths14.__file__),runner=digest(__file__),base=digest('src/offbase.py'),matrix=digest('src/offmatrix.py'),
        inputs=digest('plans/offinputs.json'),f5=F5SHA,noise=batch['noise'],torch=str(torch.__version__),protocol=protocol['spec'],
        routes=r,backend=backend(torch),group=group,steps={k:paths14.plan_for(k) for k in r})
    manifest=seal(f'plans/off_{group}.json',config)
    for j in range(240):
        if filename(group,j).exists():load(group,j,plan,batch,manifest)
    if group=='core' and completed(group,120):lock_candidates()
    for j in pending:
        try:
            with mutex(f'cache/off/{group}_{j}.lock'):
                if filename(group,j).exists():continue
                if Path(f'cache/offstop_{i}').exists():return
                if j%4==0:
                    cur=scene(i)
                    event('load',batch=j,load=cur)
                    if cur['available_mib']<1200:raise SystemExit(75)
                compute(j)
                if group=='core' and j<120 and completed(group,120):lock_candidates()
        except BlockingIOError:continue
    event('worker_done',gpu=i,group=group)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('gpu',type=int)
    ap.add_argument('--extra',action='store_true')
    ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    try:
        with mutex(f'runtime/gpu{args.gpu}.lock'):
            run(args.gpu,'extra' if args.extra else 'core',args.pilot)
    except BaseException:
        event('worker_exception',gpu=args.gpu,detail=traceback.format_exc());raise
