"""One continuous trajectory per domain. The signed plan is indexed by completed global updates."""
from engine13 import *
from pack13 import packet_file,promptmap
from text13 import offsets,textfile
from frames13 import saved
from gates13 import ensure_data
import signal

def terminate(*args):
    (R/'release').touch()

def check_ready(k):
    if not saved(k).with_suffix('.ok').exists() and not packet_file(k).with_suffix('.json').exists():return False
    ids=promptmap()[packet_positions(k)]
    return all(textfile(i).with_suffix('.ok').exists() for i in np.unique(offsets()[ids]//128))
def train(r):
    if r.rank==0:ensure_data()
    barrier()
    ident=identity(r)
    for gate in range(5):
        receipt=read(C/f'G{gate}.json')
        require(receipt['status']=='PASS','gates failed')
    require(receipt['identity']==ident and receipt['counted']==0,'different topology or assets')
    init=checked(P/'initial.pt',True)
    require(init['assets']==ident['contract'] and init['init']==hashstate(r.leaves),'initial state differs')
    cal=read(C/'calibration.json');lam=cal['lambda']
    require(cal['topology']==ident and len(cal['batches'])==16 and lam>0,'calibration mismatch')
    opt=Optim(r)
    if (CK/'latest.json').exists():reload_state(CK,r,opt,lam)
    started,first=time.monotonic(),opt.step
    runid=read(R/'job.json')['job']
    while opt.step<END:
        k=opt.step
        t=time.monotonic()
        while not check_ready(k):
            if interrupted() or time.monotonic()-t>75:break
            time.sleep(1)
        if global_sum(torch.tensor(int(interrupted() or not check_ready(k)),device=r.dev)).item()>0:
            if k and maybe(CK/'latest.json',{}).get('step')!=k:save_state(CK,r,opt,lam,True)
            if r.rank==0:write(R/'waiting.json',dict(time=stamp(),step=k,reason='resource/data',boundary=True))
            return 75
        b=r.batch(k)
        if k+1<END and check_ready(k+1):r.prefetch(k+1)
        wait=time.monotonic()-t
        total,gm,gf,row=r.accumulate(b,lam)
        require(row['n']==GB and row['n_sc']==32 and row['g_main']>1.e-12 and (not row['n_future'] or min(row['g_future'],row['g_head'])>1.e-12),'gradient/batch contract')
        update=opt.update(total,row['n_future'])
        n=opt.step
        peak=gather(gpu_meta())
        del b,total,gm,gf
        stop=broadcast_flag()
        checkpoint=n==1 or n%500==0 or n in MILESTONES or stop
        if checkpoint:save_state(CK,r,opt,lam,True)
        if n%500==0 or n==END:
            state=rng()
            _,_,_,diag=r.accumulate(r.batch(calib_ids()[0]),lam,probe=True)
            restore_rng(state)
            if not r.rank:write(C/f'probe_{n:05}.json',dict(step=n,batch=calib_ids()[0],lambda_value=lam,**diag),True)
        if not r.rank:
            elapsed=time.monotonic()-started
            speed=(n-first)*GB/elapsed
            eta=(END-n)*GB/speed
            rec=dict(beijing=stamp(),job=runid,global_step=n,positions=GB*n,devices=peak,wall_s=elapsed,
                gpu_hours=elapsed*r.world/3600,step_s=time.monotonic()-t,wait_and_encode_s=wait,samples_s=speed,eta_s=eta,
                eta_bjt=(datetime.datetime.fromisoformat(stamp())+datetime.timedelta(seconds=eta)).isoformat(timespec='seconds'),
                batch_plan=spec()['sha256']['windows.npy'],sample_key=sig(packet_positions(k).tolist()),
                checkpoint=read(CK/'latest.json') if checkpoint else None,**{'lambda':lam},**row,**update)
            write(R/'progress.json',rec)
            with (D/'logs/updates.jsonl').open('a') as f:print(canonical(rec),file=f,flush=True)
            if n in MILESTONES or n%500==0 or n==1 or n==first+1:
                event('TRAINING',step=n,first_update_verified=True,training=rec,blocker=None)
                if n==1 or n in MILESTONES:write(C/f'update_{n:05}.json',rec)
            if not n%10:print(stamp(),n,row['main'],row['future'],speed,step_eta(eta),flush=True)
        barrier()
        if stop:return 75
    return 0
def step_eta(seconds):return round(seconds/3600,3)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,terminate)
    with locked(R/'formal.lock',False) if topology()[0]==0 else contextlib.nullcontext():
        r=Runtime(int(sys.argv[1]),bool(int(sys.argv[2])))
        code=train(r)
        if code==75:
            if not r.rank:write(R/'yield.json',dict(job=read(R/'job.json')['job'],latest=maybe(CK/'latest.json'),time=stamp()))
            barrier();code=0
        r.close()
        sys.exit(code)
