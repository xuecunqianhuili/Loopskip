from engine13 import *
from frames13 import reverify
import signal

def ensure_data():
    require(read(C/'g0_data.json')['passed'] is True and read(C/'scale.json')['signature']==key() and read(C/'gate_inputs.json')['signature']==key(),'incomplete signed inputs')
    for p in (C/'inspect.ok',OUT/'shared/checks/inspect.ok'):
        require(p.read_text().strip()=='OK','asset verification')
    for name,h in spec()['sha256'].items():require(sha(P/name)==h,name)
    require(sha(P/'index.json')==spec()['index'],'changed schedule')
    for name,w in [('text_order.npy','order'),('text_offsets.npy','offsets'),('prompt_id.npy','input')]:
        require(sha(P/name)==read(P/'text.json')[w],'changed language mapping')
    for k in gate_batches():
        d=raw_cache(k)
        assert 'signature' in d
    write(C/'G0.json',dict(status='PASS',data=sha(C/'g0_data.json'),scale=sha(C/'scale.json'),model=sha(C/'expected.sha256'),reencode=[read(C/(p+'_reencode.json')) for p in ['current','rms']],text=read(C/'text_reference.json'),plan=sha(P/'schedule.json')),True)
def sample_sub(b,n=4):
    count=len(b['sc'])
    chosen=torch.where(b['future_mask'])[0][:n].tolist()
    if not any(bool(b['sc'][i]) for i in chosen):chosen[-1]=int(torch.where(b['sc'])[0][0])
    assert sum(bool(b['future_mask'][i]) for i in chosen)>=2
    return {k:x[chosen] for k,x in b.items()}
def save_one(r,name,x):
    if r.rank==0:
        write(C/(name+'.json'),x,True)
        print('verified',name,stamp(),str(x)[:135])
    barrier()
def g12(r):
    b=sample_sub(r.batch(0))
    # One reference pair per domain on rank 0. Other ranks participate in the distributed stages.
    if r.rank==0:
        for fn,name in [(policy.g1,'G1'),(policy.g2,'G2')]:
            path=C/(name+'.json')
            if path.exists():
                require(read(path)['status']=='PASS' and read(path)['contract']==sig(signature()),'prior gate conflict')
                continue
            result=fn(r.net,b)
            assert result['status']=='PASS'
            result.update(gpu=gpu_meta(),contract=sig(signature()),input=hashstate(b),base=r.initial)
            write(path,result,True);print('verified',name,stamp())
    barrier()
def calibrate(r):
    rows=[]
    for k in calib_ids():
        if broadcast_flag():raise SystemExit(75)
        x=r.batch(k)
        t,gm,gf,row=r.accumulate(x)
        require(row['n']==GB and row['n_sc']==32 and 0<row['n_future']<=GB and min(row['g_main'],row['g_future'],row['g_head'])>1e-12,'bad calibration')
        row.update(batch=k,ratio=row['g_main']/row['g_future'])
        rows.append(row)
        if r.rank==0:print('calibration',len(rows),k,row['ratio'],stamp())
        del x,t,gm,gf
    lam=.10*statistics.median(v['ratio'] for v in rows)
    require(lam>0 and math.isfinite(lam),'lambda')
    save_one(r,'calibration',{'status':'PASS','lambda':lam,'batches':rows,'init':r.initial,'topology':identity(r)})
    return lam
def g3(r,lam):
    k=calib_ids()[0];sample=r.batch(k)
    # An unequal case with a complete empty local rank (or empty micro in single-GPU mode).
    flags=sample['future_mask'].clone()
    if r.world>1 and r.rank==0:flags.zero_()
    else:flags[:min(r.micro,len(flags)//2)]=False
    sample['future_mask']=flags
    saved=rng()
    actual,_,_,record=r.accumulate(sample,lam)
    restore_rng(saved)
    _,gm,gf,ind=r.accumulate(sample,lam,separate=True)
    expected=gf*lam;expected[:r.nl]+=gm
    rel=float((actual-expected).norm()/expected.norm())
    counts=gather(int(flags.sum()))
    require(rel<=1.e-4 and sum(counts)==record['n_future'] and record['n_future'] and all(record[k]==ind[k] for k in ['main','future','n','n_future','loss']),'G3 FP32 accumulation')
    sample['future_mask']=torch.zeros_like(flags)
    no_future,gm,gf,empty=r.accumulate(sample,lam)
    require(torch.equal(no_future[:r.nl],gm) and not gf.count_nonzero() and empty['n_future']==0,'global empty')
    save_one(r,'G3',dict(status='PASS',threshold=1e-4,relative_L2=rel,rank_counts=counts,empty_local=True,
            empty_global=True,record=record,lora_factors=48,registered=24,combined_sha256=tensor_hash(actual),
            init=r.initial,micro=r.micro,world=r.world,independent_graphs=True))
def activation_mode(r):
    if (C/'calibration.json').exists():
        r.recompute=read(C/'calibration.json')['topology']['recompute']
        return
    budget=int(os.environ['R13B_LIMIT'])
    if budget<19500 or r.micro<4:
        r.recompute=True
        if not r.rank:write(C/'activation.json',dict(reason='shared memory reserve',limit_mib=budget,recompute=True))
        return
    inputs={k:t[:r.micro] for k,t in r.batch(0).items()}
    states=rng();results=[]
    prior=gpu_meta()
    # Only feasibility and compute cost, no loss-based model selection.
    for flag in (True,False):
        r.recompute=flag
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        barrier();torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(2):
            row=r.accumulate(inputs)
            del row
        torch.cuda.synchronize()
        points=gather(dict(seconds_per_micro=(time.perf_counter()-start)/2,**gpu_meta()))
        results.append(dict(recompute=flag,ranks=points,worst_s=max(p['seconds_per_micro'] for p in points),
                            peak_mib=max(p['reserved_mib'] for p in points)))
        if flag and results[-1]['peak_mib']+6000>budget:break
    torch.cuda.reset_peak_memory_stats()
    possible=[q for q in results if q['peak_mib']+2500<budget]
    r.recompute=min(possible,key=lambda q:q['worst_s'])['recompute'] if possible else True
    if not r.rank:write(C/'activation.json',dict(limit_mib=budget,prior=prior,tests=results,recompute=r.recompute))
    restore_rng(states)
    barrier()
def gates(r):
    t0=time.monotonic()
    if r.rank==0:ensure_data()
    barrier()
    snap=rng()
    if r.rank==0:
        init=P/'initial.pt'
        if not init.with_suffix('.ok').exists():
            publish(init,dict(lora=r.lora,head=r.net.head.state_dict(),init=r.initial,assets=signature()))
        require(checked(init,True)['init']==r.initial,'nonreproducible init')
    barrier()
    r.net.check_trainable()
    reg=gather([dict(path=key,module=id(mod),A=id(mod.A),B=id(mod.B),shape_A=list(mod.A.shape),shape_B=list(mod.B.shape)) for key,mod in zip(policy.TARGETS,r.net.adapters(),strict=True)])
    if not r.rank:write(C/'registration.json',dict(ids=reg,physical_blocks=6,projections=24,lora=r.nl,head=sum(r.sizes[48:]),rank=32,alpha=32,dropout=0))
    g12(r)
    if r.rank==0:
        r.v=vae(r.dev)
        reverify(r.v,r.dev)
    barrier()
    activation_mode(r)
    if not (C/'calibration.json').exists():
        lam=calibrate(r)
    else:
        rec=read(C/'calibration.json');require(rec['topology']==identity(r),'calibration topology mismatch');lam=rec['lambda']
    if not (C/'G3.json').exists():g3(r,lam)
    require(hashstate(r.leaves)==r.initial,'initialization changed')
    restore_rng(snap)
    metrics=gather(gpu_meta())
    if r.rank==0:
        write(C/'preflight.json',dict(status='PASS',gpus=metrics,seconds=time.monotonic()-t0,identity=identity(r),lam=lam,step=0,initial_restored=True))
        print('calibrated',lam,time.monotonic()-t0,metrics)

def sandbox(r,mode):
    assert mode in ('all','first','second')
    cfg=read(C/'preflight.json'); require(cfg['identity']==identity(r),'g4 signature')
    lam=cfg['lam'];sbox=D/'sandbox'/sig([identity(r),os.environ['CUDA_VISIBLE_DEVICES']]);sbox.mkdir(parents=True,exist_ok=True)
    opt=Optim(r)
    if mode=='second':
        reload_state(sbox,r,opt,lam)
        assert opt.step==6
    for i in range(opt.step,6 if mode=='first' else 12):
        if broadcast_flag():raise SystemExit(75)
        batch=r.batch(i)
        gradient,gm,gf,losses=r.accumulate(batch,lam)
        update=opt.update(gradient,losses['n_future'])
        q=opt.snap()
        stamp0=dict(trajectory={k:hashstate(v) for k,v in q.items()},batch=hashstate(batch),sample=hashstate(windows()[packet_positions(i)].tobytes()),
                    rank=r.rank,main_sha=tensor_hash(gm),aux_sha=tensor_hash(gf),losses=losses,update=update,cursor=(i+1)*GB,rng=hashstate(rng()))
        rows=gather(stamp0)
        if r.rank==0:
            prefix='straight' if mode=='all' else 'split'
            write(sbox/f'{prefix}-{i+1:02}.json',rows,True)
            if mode!='all':require(sig(rows)==sig(read(sbox/f'straight-{i+1:02}.json')),f'G4 mismatch at step {i+1}')
            print('sandbox',mode,i+1,stamp(),update['delta_l2'])
        barrier()
    if mode=='first':
        save_state(sbox,r,opt,lam)
        if r.rank==0:
            p=sbox/'latest.json';before=sha(p)
            code=subprocess.call([sys.executable,S/'crash13.py',sbox])
            require(not (sbox/'interrupt-test.pt').exists() and not (sbox/'interrupt-test.ok').exists(),'leaked uncommitted checkpoint')
            require(code==-signal.SIGKILL and before==sha(p),'interrupted save')
            require(checked(sbox/read(p)['file'],True)['step']==6,'rollback')
            write(sbox/'partial.json',dict(latest=before,process_signal=code,still_readable=True),True)
    pids=gather(os.getpid())
    if r.rank==0:
        write(sbox/f'{mode}-pid.json',pids)
        if mode=='second':
            allp=[read(sbox/f'{phase}-pid.json') for phase in ('all','first','second')]
            require(all(set(a).isdisjoint(b) for a,b in zip(allp,allp[1:])),'process was not destroyed')
            values=[]
            for i in range(1,13):
                h=sha(sbox/f'straight-{i:02}.json')
                require(h==sha(sbox/f'split-{i:02}.json'),i);values.append(h)
            write(C/'G4.json',dict(status='PASS',steps=12,identical=values,sandbox=str(sbox),pids=allp,
                    interruption=read(sbox/'partial.json'),identity=identity(r),counted=0),True)
    barrier()
if __name__=='__main__':
    mode=sys.argv[1]
    r=Runtime(int(sys.argv[2]),bool(int(sys.argv[3])))
    if mode=='gates':gates(r)
    else:sandbox(r,mode)
    r.close()
