"""Admission-only variant for UUID lease scheduling. All inference and output checks are shared."""
from evalb import *
import signal,traceback,sys

def run(stage,attempt,parent,fd,initial_case=None):
    from multiprocessing.connection import Connection
    assert stage in STAGES
    signal.signal(signal.SIGTERM,controlled_exit)
    follow_parent(int(parent))
    g=int(os.environ['R08_GPU'])
    control=Connection(int(fd))
    journal=Journal(LOGS/'R21B'/stage/attempt/str(os.getpid()),g)
    physical=P['topology'][g]
    before=occupancy(g)
    gpus=render_gpus(g)
    placements=[P['topology'][i] for i in gpus]
    journal.event('admission',placement=physical,before=before,render_cards=placements)
    if before.get('available_mib',0)<(6300+1350*gpus.count(g)+1920):raise SystemExit(75)
    import torch
    require(g)
    rendering()
    from dynamicb import Dynamic
    from checkb import certify
    from paths14b import WEIGHT
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    initial_case=initial_case or ('R17' if stage in ('dev','independent') else 'Adaptive')
    ref=signature(initial_case,stage)
    if stage=='formal':
        repeat=read(D/'checks/repeat.json')
        assert repeat['status']=='PASS' and repeat['deployment']=={k:signature(k,'formal')['deployment'] for k in CASES}
        assert all(item['files']==[digest(target(st,item['case'],item['wave'])) for st in ('repeatA','repeatB')] for item in repeat['waves'])
    assert digest(WEIGHT)==ref['model_sha256'] and digest(STATS)==ref['stats_sha256']
    assert noise_hash(42)==ref['noise_sha256'] and torch.cuda.device_count()==1
    assert not torch.backends.cuda.matmul.allow_tf32
    policy=Dynamic(initial_case)
    signatures={};certs={}
    def activate(case):
        if policy.case!=case:policy.switch(case)
        assert policy.case==case
        m=signature(case,stage)
        if case not in signatures:
            card=certify(policy,stage,g)
            assert read(card)['signature']==m['deployment']
            certs[case]=digest(card)
            signatures[case]=m
        assert signatures[case]==m and policy.force is None and policy.override is None
        return m
    activate(initial_case)
    server=make_server(policy)
    with clients(journal,stage in NATIVE,gpus) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),attempt=attempt,stage=stage,physical=physical,
                  clients=[proc.pid for proc in procs],render_cards=placements,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  started=now(),before=before)
        control.send(-2)
        while True:
            job=control.recv()
            if job==-1:break
            case,w=job
            path=target(stage,case,w)
            assert not path.exists()
            meta=activate(case)
            wave=wave_at(stage,w)
            top=P['topology'][wave['worker']]
            journal.state.update(case=case)
            journal.event('wave_start',wave=w,logical=top,physical=physical)
            start=time.time_ns()
            rows=execute(server,meta,top,wave,pipes,None,torch.cuda.synchronize,journal)
            for row in rows:row['physical']=physical
            finish=time.time_ns()
            x=dict(rows=rows,sha256=canonical(rows),execution=dict(info,topology=top,signature=meta,cross_sha256=certs[case]),end=now(),
              start_unix_ns=start,end_unix_ns=finish,wave_s=(finish-start)*1.e-9,
              peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
              memory_free_MiB=torch.cuda.mem_get_info()[0]//2**20)
            atomic(path,x)
            checked(stage,case,w,meta)
            print(now(),'committed',stage,case,w,x['sha256'],x['wave_s'],'seconds',flush=True)
            journal.event('committed',wave=w,sha256=x['sha256'],free=x['memory_free_MiB'])
            control.send((case,w))
    control.close()

if __name__=='__main__':
    if sys.argv[1]=='audit_repeat':
        audit_repeat('--readonly' in sys.argv)
        sys.exit(0)
    try:run(*sys.argv[1:])
    except (BlockingIOError,TimeoutError):
        traceback.print_exc()
        raise SystemExit(75)
    except RuntimeError as e:
        if any(k in str(e).lower() for k in ('out of memory','egl_bad_alloc','egl_not_initialized')):
            traceback.print_exc()
            raise SystemExit(75)
        raise
