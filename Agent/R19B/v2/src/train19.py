"""GPU restore gate, formal updates and optional signed VAE lookahead, isolated by BENCH."""
from state19 import *
from base19 import owner,held
import signal
f=bind_frames()
e.R=R
def publish_frame(path,payload,**kwargs):
    assert path.parent.parent==D/'cache/visual'
    with locked(R/f'frame-{int(path.stem)%64}.lock'):
        return publish(path,payload,**kwargs)
f.publish=publish_frame
def ready(k):
    return k<END and prepared(k)
def assert_batch(r,b,k):
    idx=pk.packet_positions(k)[r.slice]
    w=pk.windows()[idx]
    assert np.array_equal(b['future_mask'].cpu().numpy(),w['future'])
    assert np.array_equal(b['sc'].cpu().numpy(),w['sc'])
    assert torch.equal(b['noise'].cpu(),f.noise(w['main_seed']))
    assert torch.equal(b['aux_noise'].cpu(),f.noise(w['aux_seed']))
    parts=e.gather(idx.tolist())
    assert [t for part in parts for t in part]==pk.packet_positions(k).tolist()
    return e.gather(hashstate(b))
def restore(r,opt,x):
    old=x['rng']
    # R13 uses independent generators seeded in windows.npy. No rank consumes ambient randomness.
    # Expansion is valid only if every stored rank has the same ambient state.
    assert len(set(map(hashstate,old)))==1
    opt.restore(x)
    e.restore_rng(old[r.rank%len(old)])
    assert hashstate(e.rng())==hashstate(old[0])
    assert len(set(e.gather(hashstate(opt.snap()))))==1
    assert opt.step*128==x['cursor']
def validate_grad(row,k):
    win=pk.windows()[pk.packet_positions(k)]
    assert row['n']==GB and row['n_sc']==32 and 0<row['n_future']==int(win['future'].sum())
    require(min(row[t] for t in ('g_main','g_head','g_future'))>1e-12,'gradient disconnection')
    require(all(math.isfinite(v) for v in row.values() if isinstance(v,float)),'nonfinite metrics')
def encode_test(dev,v):
    old=checked(SOURCE/'cache/visual'/SW['signature']/f'{PROBE:06}.pt')
    with locked(R/'probe_vae.lock'):
        now=f.vision(v,dev,PROBE,pk.readpacket(PROBE),again=True)
        for name in ('positions','first_frame_latents','action_raw','state','prompt_id','diff'):
            require(hashstate(now[name])==hashstate(old[name]),f'historical label mismatch {name}')
        if not f.saved(PROBE).with_suffix('.ok').exists():publish(f.saved(PROBE),now,verify=False)
        assert hashstate(f.raw_cache(PROBE))==hashstate(now)
    return dict(key=now['signature'],parent=old['signature'],diff=tensor_hash(now['diff']),batch=PROBE,identical=True)
def gate(r,opt,x):
    k=opt.step
    assert ready(k) and prepared(PROBE)
    r.net.check_trainable()
    frozen=e.policy.frozen_hash(r.net)
    if not r.rank:
        r.v=f.vae(r.dev)
        vf=encode_test(r.dev,r.v)
    e.barrier()
    restore(r,opt,x)
    before=hashstate(opt.snap())
    b=r.batch(k)
    shards=assert_batch(r,b,k)
    from topology19 import verify_topology
    total,gm,gf,row=r.accumulate(b,x['lam'],probe=True)
    topology=verify_topology(r,b,x,k,total,gm,gf,row)
    del gm,gf
    validate_grad(row,k)
    update=opt.update(total,row['n_future'])
    after=hashstate(opt.snap())
    assert len(set(e.gather(after)))==1 and frozen==e.policy.frozen_hash(r.net)
    assert hashstate(opt.ema)!=hashstate(x['ema'])
    assert hashstate(r.net.head.state_dict())!=hashstate(x['head'])
    assert update['lr']==rates(k+1)
    tmp=D/'tmp'/f"gate-{os.environ['R19_JOB']}.pt"
    if not r.rank:publish(tmp,opt.snap())
    e.barrier()
    scratch=Continuation(r);scratch.restore(checked(tmp,True))
    assert hashstate(scratch.snap())==after
    del scratch,b,total
    restore(r,opt,x)
    assert hashstate(opt.snap())==before
    e.barrier()
    if not r.rank:
        tmp.unlink();tmp.with_suffix('.ok').unlink()
        write(C/f"gate-{os.environ['R19_JOB']}.json",dict(status='PASS',date=stamp(),origin=k,formal_updates=0,world=r.world,
           topology=topology,old_world=len(x['rng']),GBS=GB,micro=r.micro,shards=shards,vae=vf,frozen=frozen,update=update,probe=row,
           before=before,after=after,restored=True,cursor=cursor(k),next_cursor=cursor(k+1),rng=hashstate(x['rng'])))
        print(stamp(),'GATE PASS',k,r.world,update,flush=True)
    e.barrier()
    return after
def train(r):
    opt=Continuation(r)
    n=done()
    x=origin() if n==SWITCH else load_pointer(read(CK/'latest.json'))
    assert r.initial==SW['contract']['init']
    restore(r,opt,x)
    if e.broadcast_flag() or not ready(n):return
    after=gate(r,opt,x)
    started=time.monotonic();first=n
    history=[]
    while n<END:
        k=n;t=time.monotonic()
        while not ready(k) and not e.interrupted() and time.monotonic()-t<120:time.sleep(1)
        pause=e.global_sum(torch.tensor(int(e.interrupted() or not ready(k)),device=r.dev)).item()
        if pause:
            if n>done():checkpoint(r,opt)
            return
        raw_wait=time.monotonic()-t
        cached=f.saved(k).with_suffix('.ok').exists()
        b=r.batch(k)
        if ready(k+1):r.prefetch(k+1)
        torch.cuda.synchronize()
        wait=time.monotonic()-t
        total,gm,gf,row=r.accumulate(b,x['lam'])
        validate_grad(row,k)
        update=opt.update(total,row['n_future'])
        n=opt.step
        if k==first:
            assert hashstate(opt.snap())==after,'first update did not match isolated replay'
        del b,total,gm,gf
        peak=e.gather(e.gpu_meta())
        stop=e.broadcast_flag()
        save=n%500==0 or n in MILESTONES or n in (SWITCH+1,SWITCH+100) or stop
        if n%500==0 or n in MILESTONES:
            state=e.rng()
            _,_,_,probe=r.accumulate(r.batch(PROBE),x['lam'],probe=True)
            validate_grad(probe,PROBE)
            e.restore_rng(state)
            if not r.rank:write(C/f'probe_{n:06}.json',dict(step=n,batch=PROBE,training_only=True,**probe))
        if not r.rank:
            dt=time.monotonic()-t
            history=(history+[(dt,wait,int(cached))])[-100:]
            elapsed=time.monotonic()-started
            speed=(n-first)*GB/elapsed;rolling=len(history)*GB/sum(q[0] for q in history)
            eta=(END-n)*GB/speed
            rec=dict(beijing=stamp(),job=os.environ['R19_JOB'],global_step=n,positions=n*128,epochs=n*128/CFG['windows'],
              devices=peak,world=r.world,step_s=dt,wall_s=elapsed,samples_s=speed,last_100_samples_s=rolling,
              eta_s=eta,eta_bjt=(datetime.datetime.fromisoformat(stamp())+datetime.timedelta(seconds=eta)).isoformat(timespec='seconds'),
              gpu_hours=elapsed*r.world/3600,raw_wait_s=raw_wait,wait_and_encode_s=wait,vae_cached=cached,
              last_100_wait_fraction=sum(q[1] for q in history)/sum(q[0] for q in history),
              last_100_cached=sum(q[2] for q in history)/len(history),batch_plan=CFG['sha256']['windows.npy'],
              sample_key=hashlib.sha256(pk.windows()[pk.packet_positions(k)].tobytes()).hexdigest(),
              lambda_value=x['lam'],checkpoint_scheduled=save,**row,**update)
            with (D/'logs/updates.jsonl').open('a') as file:
                print(canonical(rec),file=file,flush=True)
                if save:os.fsync(file.fileno())
        if save:checkpoint(r,opt)
        if not r.rank:
            if save:rec.update(checkpoint=read(CK/'latest.json'))
            write(R/'progress.json',rec)
            if save or n==first+1:
                write(C/f'update_{n:06}.json',rec)
                print(stamp(),n,'main/future',row['main'],row['future'],'samples/s',speed,'ETA',rec['eta_bjt'],flush=True)
        e.barrier()
        if stop:return
def ahead():
    dev=e.configure();v=f.vae(dev)
    result=encode_test(dev,v)
    write(C/f"ahead-{os.environ['R19_JOB']}.json",result)
    k=position()+4;count=0;start=time.monotonic()
    last=position();moved=time.monotonic()
    while not (R/'ahead.release').exists() and position()<END:
        p=position();k=max(k,p+4)
        if p!=last:last=p;moved=time.monotonic()
        if time.monotonic()-moved>240 or not owner(R/'formal.lock',held()):return
        if k>=END:break
        if f.saved(k).with_suffix('.ok').exists():k+=1;continue
        if k>p+32 or not packet(k).exists():time.sleep(2);continue
        raw=pk.readpacket(k)
        if k<=position()+2:continue
        t=time.monotonic()
        # If a slow lookahead races rank zero, only the bit-identical payload may be accepted.
        obj=f.vision(v,dev,k,raw,again=True)
        with locked(R/f'frame-{k%64}.lock'):
            publish(f.saved(k),obj,verify=False)
        count+=1
        write(R/'ahead.json',dict(index=k,count=count,samples_s=count*GB/(time.monotonic()-start),time=stamp(),
            encode_s=time.monotonic()-t,**e.gpu_meta()))
        k+=1
def main():
    assert os.environ.get('R19_JOB') and os.environ.get('R19B_GPU_LOCK_FD')
    if 'ahead' in sys.argv:
        with locked(R/'ahead.lock',False):ahead()
        return
    signal.signal(signal.SIGTERM,lambda *args:(R/'release').touch())
    rank,world=e.topology()
    with locked(R/'formal.lock',False) if not rank else contextlib.nullcontext():
        if not rank:
            verify_source()
            repair()
        r=e.Runtime(SW['contract']['micro'],SW['contract']['recompute'])
        try:
            e.barrier()
            train(r)
        finally:r.close()
if __name__=='__main__':main()
