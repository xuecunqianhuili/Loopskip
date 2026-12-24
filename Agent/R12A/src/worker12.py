"""One resident per physical UUID. No global RNG, prefetcher, socket, DDP or retained vision cache."""
from base12 import *
from pair12 import *
from protocol12 import get_spec,state11
from resources12 import guard
from shards12 import *
from gates12 import gate_dir, fingerprints
import signal,sys
def read_ctl(spec,routes,i):
    reason=guard(i)
    if reason:return reason
    s=state11()
    if s.get('pending') or s.get('stop') or s['model']!=spec['model']:return 'selection or repair changed'
    if s['routes']!=routes:return 'routes changed'
    return ''
def initial(runner):
    return [runner.obs.batches['dev'][i] for i in (0,1)]
def replay(spec,routes,runner,i,mode):
    d=gate_dir(spec,routes,'initial')
    assert read(d/'G1.json')['status']==read(d/'G2.json')['status']=='PASS'
    base=tree(spec['version'],routes)
    start=time.time()
    records_out=[]
    for j,rows in enumerate(initial(runner)):
        check(i)
        st=time.time()
        out=runner.batch(rows,routes,additional=True)
        records_out.append(fingerprints(out))
        if mode=='crash':
            for part in (['continuous','interrupted'] if j==0 else ['continuous']):
                fpath=catalogue(spec['version'],routes+'/'+part)/f'dev-{j:05d}-{j+1:05d}.json'
                if not fpath.exists():commit(spec,'dev',j,[(rows,out)],routes,i,st,routes+'/'+part)
            if j==1:
                assert os.getenv('R12A_CRASH_TEST_CHILD')==str(os.getppid()) and Path(sys.argv[0]).resolve()==OUT/'src/worker12.py'
                assert base.is_relative_to(OUT/'checks')
                p=local(base/'interrupted/pending.npz.tmp')
                with p.open('wb') as f:
                    f.write(out['features']['V4'].tobytes()[:97]);f.flush();os.fsync(f.fileno())
                done=table(spec,test=routes+'/interrupted')
                assert set(done)=={('dev',0)}
                save(base/'before.json',dict(files=done['dev',0]['files'],pending=digest(p),data=records_out))
                print(now(),'G3 self SIGKILL in isolated child',os.getpid(),flush=True)
                os.kill(os.getpid(),signal.SIGKILL)
        elif mode=='restart':
            if ('dev',j) not in table(spec,test=routes+'/interrupted'):
                commit(spec,'dev',j,[(rows,out)],routes,i,st,routes+'/interrupted')
    if mode=='restart':
        before=read(base/'before.json')
        full=table(spec,test=routes+'/continuous')
        resumed=table(spec,test=routes+'/interrupted')
        assert set(full)==set(resumed)=={('dev',0),('dev',1)}
        assert before['files']==resumed['dev',0]['files'] and before['data']==records_out
        assert before['pending']==digest(base/'interrupted/pending.npz.tmp')
        for k in full:
            assert {t:r['sha256'] for t,r in full[k]['files'].items()}=={t:r['sha256'] for t,r in resumed[k]['files'].items()}
        save(d/'G3.json',dict(status='PASS',bitwise=True,interrupted=True,batches=[0,1],split='dev',test_gpu=i,
            reference=records_out,before_sha256=digest(base/'before.json')))
    expected=read(d/'G3.json')
    assert expected['reference']==records_out,'B4 replay drift on '+str(i)
    row=dict(gpu=i,uuid=spec['devices'][i]['uuid'],status='PASS',backend=backend(),hash=sig(records_out),reference_sha256=digest(d/'G3.json'))
    save(d/f'replay-{i}.json',row)
    log('logs/replays.jsonl',dict(**row,pid=os.getpid(),seconds=time.time()-start))
    print(now(),'cross-device replay PASS',i)
def production(spec,routes,runner,i):
    version=spec['version']
    runtime=OUT/'runtime'/version
    live=runtime/f'live-{os.getpid()}.json'
    start=time.time()
    count=0
    while True:
        reason=read_ctl(spec,routes,i)
        if reason:
            log('logs/yields.jsonl',dict(gpu=i,pid=os.getpid(),reason=reason,committed=count))
            return 75
        job=runtime/'queue'
        claimed=False
        for file in sorted(job.glob('*.json')):
            try:
                with lock(file.with_suffix('.lock')):
                    if not file.exists():continue
                    item=read(file)
                    assert item['version']==version and item['routes']==routes
                    split,a,b=item['split'],item['first'],item['end']
                    claimed=True
                    outputs=[];st=time.time()
                    for j in range(a,b):
                        reason=read_ctl(spec,routes,i)
                        if reason:break
                        rows=runner.obs.batches[split][j]
                        try:
                            out=runner.batch(rows,routes,additional=(split=='dev'))
                        except torch.cuda.OutOfMemoryError:
                            reason='own CUDA allocator limit';break
                        outputs.append((rows,out))
                        if j==a:
                            save(live,dict(phase='generating',pid=os.getpid(),gpu=i,split=split,first=a,end=b,at=now(),request_s=out['timing']['request_s'],
                                   reserved_MiB=torch.cuda.max_memory_reserved()/2**20,allocated_MiB=torch.cuda.max_memory_allocated()/2**20),True)
                    if outputs:
                        m=commit(spec,split,a,outputs,routes,i,st)
                        count+=m['count']
                        print(now(),i,split,a,m['end'],count,count/(time.time()-start),flush=True)
                    stop=a+len(outputs)
                    if stop<b:
                        save(file,dict(item,first=stop),True)
                    else:
                        file.unlink();fsdir(file.parent)
                    if reason:
                        log('logs/yields.jsonl',dict(gpu=i,pid=os.getpid(),reason=reason,committed=count,next_batch=stop))
                        return 75
                    break
            except BlockingIOError:continue
            except FileNotFoundError:
                if claimed:raise
        if not claimed:return 0
def main(version,routes,i,mode):
    spec=get_spec(version)
    assert mode in ('crash','restart','generate','replay')
    assert routes in ('SAB','SA','SB')
    with lock(f'runtime/gpu-{i}.lock'):
        check(i,True)
        if read_ctl(spec,routes,i):return 75
        runner=Runner(make_policy(spec,i),Input())
        replay(spec,routes,runner,i,mode)
        if mode=='generate':return production(spec,routes,runner,i)
    return 0
if __name__=='__main__':
    raise SystemExit(main(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]))
