"""Optional exact single-frame prefetch. Ranks retain their original on-demand loader as the fallback."""
from resources13 import *
def ordered():
    active=maybe(R/'job.json',{})
    return (maybe(R/'stage.json',{}).get('stage')=='TRAINING' and active.get('kind')=='train'
            and 'rc' not in active and Path('/proc',str(active.get('pid'))).exists()
            and not (R/'stop').exists() and not (R/'release').exists()
            and not any((OUT/b/'run/training_wait').exists() for b in DOMAINS))
def current():return maybe(R/'progress.json',{}).get('step',0)
def work():
    from frames13 import configure,vae,reverify,key,vision,raw_cache,saved,packet_file,gate_batches,hashstate,gpu_meta,torch
    dev=configure();v=vae(dev)
    equal=reverify(v,dev)
    assert equal==hashstate(raw_cache(gate_batches()[0]))
    peer=raw_cache(0)
    assert hashstate(peer)==hashstate(vision(v,dev,0,again=True))
    assert read(C/'scale.json')['signature']==key()
    evidence=dict(gate=equal,first=hashstate(peer),byte_identical=True,key=key(),beijing=stamp(),**gpu_meta())
    write(C/('ahead-'+str(os.getpid())+'.json'),evidence,True)
    print('reencode',canonical(evidence),flush=True)
    k=current()+8;count=0;started=time.time();last=started
    while ordered() and current()<END-8:
        step=current()
        k=max(k,step+8)
        if k>=END:break
        if time.time()-last>180:break
        if k>step+48 or not packet_file(k).with_suffix('.json').exists():time.sleep(3);continue
        if saved(k).with_suffix('.ok').exists():k+=1;continue
        if shutil.disk_usage(D).free<500*2**30:break
        data=raw_cache(k)
        if not ordered() or k<current()+5:continue
        begin=time.monotonic()
        rec=vision(v,dev,k,data)
        torch.cuda.synchronize()
        assert key()==rec['signature']
        count+=1;last=time.time()
        note=dict(beijing=stamp(),step=current(),index=k,count=count,elapsed=last-started,seconds=time.monotonic()-begin,**gpu_meta())
        write(R/'ahead.json',note)
        if count%100==1:print('precomputed',canonical(note),flush=True)
        k+=1
        del data,rec
def serve():
    with locked(R/'ahead.lock',False):
        (R/'ahead.pid').write_text(str(os.getpid()))
        while current()<END-8 and not (R/'stop').exists():
            if maybe(R/'stage.json',{}).get('stage') in ['BLOCKED','EVAL','DONE']:return
            if not ordered():time.sleep(60);continue
            with acquire(10000) as dev:
                if dev:
                    g=dev[0];uid=g['uuid']
                    cmd=[sys.executable,'-u',str(S/'ahead13.py'),'work']
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,R13B_LIMIT='6200',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                    child=subprocess.Popen(cmd,env=env,pass_fds=(g['lock'].fileno(),),start_new_session=True)
                    job=dict(pid=child.pid,device=public(dev),cmd=cmd,start=stamp(),limit_mib=6200)
                    write(R/'ahead_job.json',job)
                    print(canonical(job),flush=True)
                    start=time.time();reason=None;peak=0
                    while child.poll() is None:
                        try:child.wait(timeout=8);break
                        except subprocess.TimeoutExpired:pass
                        obs=cuda_query()[g['id']]
                        peak=max(peak,max([int(m) for pid,m,label in obs['jobs'] if pid==child.pid and m.isdigit()]+[0]))
                        if obs['free_mib']<2400 or obs['r14c'] or not ordered():
                            reason='headroom or training boundary'
                            child.terminate();child.wait(timeout=45);break
                    job.update(seconds=time.time()-start,peak_mib=peak,end=stamp(),rc=child.returncode,release=reason)
                    write(R/'ahead_job.json',job)
                    with (D/'logs/ahead_jobs.jsonl').open('a') as f:print(canonical(job),file=f)
                    if child.returncode and not reason:raise RuntimeError('optional prefetch stopped without changing training')
            time.sleep(90)
if __name__=='__main__':
    if 'work' in sys.argv:work()
    else:serve()
