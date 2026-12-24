"""Only the signed dual failure of C3 A42 and B42 can enter this one-epoch job."""
from protocol11 import *
from decision11 import DEC,decide
from devices import env_for
import fcntl,socket,shlex,math
EA=os.environ['EASY'];TR=os.environ['TRAIN']
RUN=OUT/'runtime'
def invoke(cmd,stage,env,fd):
    output=LOG/f'm1_{stage}_{time.time_ns()}.log'
    with output.open('xb') as f:
        proc=subprocess.Popen(cmd,env=env,start_new_session=True,pass_fds=(fd,),stdout=f,stderr=f)
        entry=dict(stage=stage,pid=proc.pid,pgid=proc.pid,started=now(),command=shlex.join(cmd),log=str(output),
            env={k:env.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','NCCL_RAS_ADDR','NCCL_ALGO','R11_TRAIN_CAP_MIB']})
        log(LOG/'commands.jsonl',entry);save(LOG/'training_stage.json',entry)
        rc=proc.wait()
    log(LOG/'execution.jsonl',dict(**entry,ended=now(),rc=rc))
    if not rc:return 'OK'
    msg=output.read_text(errors='replace')
    if 'CUDA out of memory' in msg or 'OutOfMemoryError' in msg:return 'OOM'
    if rc==75 or rc<0 or any(t in msg for t in ['Address already in use','EADDRINUSE','exitcode  : 75','SIGKILL','CUDA error: device is busy']):return 'RETRY'
    raise RuntimeError(f'{cmd} rc {rc} log {output}')
def wait(label,need):
    save(LOG/'train_live.json',dict(mode='WAIT_'+label,utc=now(),need_MiB=need,step=0,eta_s=None,
        checkpoint=str(max((OUT/'checkpoints/M1').glob('step_*.json'),default=model_path('C3')))))
    time.sleep(90)
def single(stage,cmd,fd):
    while True:
        available=[x['i'] for x in resources()['devices'] if x['free_MiB']>=8000]
        if available and invoke(cmd,stage,env_for(available[:1]),fd)=='OK':return
        wait(stage,8000)
def ddp(mode,micro,folder,fd,required):
    cfg=resources()
    log(LOG/'admission_train.jsonl',dict(mode=mode,micro=micro,required_MiB=required,resources=cfg))
    free=min(x['free_MiB'] for x in cfg['devices'])
    if free<required:return 'DEFER'
    env=env_for(list(range(8)))
    with socket.socket() as s,socket.socket() as b:
        for v in (s,b):v.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
        env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',NCCL_RAS_ADDR=f'127.0.0.1:{b.getsockname()[1]}',NCCL_DEBUG='WARN',
            NCCL_ALGO='Ring',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1',
            R11_TRAIN_CAP_MIB=str(min(20480,free-2048)))
        log(LOG/'ports.jsonl',dict(utc=now(),mode=mode,port=port,ras=env['NCCL_RAS_ADDR']))
    cmd=[TR,'-m','torch.distributed.run','--nproc_per_node=8','--master_addr=127.0.0.1',f'--master_port={port}',
        '--max_restarts=0','src/train11.py',mode,str(micro),str(folder)]
    return invoke(cmd,'TRAIN_'+mode,env,fd)
def main(fd):
    assert locked(DEC)['trigger'] and locked(DEC)==decide()
    assert not SEL.exists()
    verified()
    if not (C/'zero_deployment.json').exists():single('ZERO',[EA,'src/student11.py','deployment'],fd)
    assert read(C/'zero_deployment.json')['status']=='PASS'
    sizes={16:14336,8:11600,4:9700}
    floor={i:0 for i in sizes}
    verified_gates=C/'regression11.json'
    while True:
        if verified_gates.exists():
            m=read(verified_gates)['micro']
        else:
            free=min(d['free_MiB'] for d in resources()['devices'])
            m=next((i for i in sizes if free>=sizes[i]),None)
            if m is None:wait('GRADIENT',min(sizes.values()));continue
        sandbox=C/f'restart_m{m}'
        sandbox.mkdir(exist_ok=True)
        retry=False
        for mode in ('gradient','continuous','half','interrupt','reload','verify','formal'):
            marker=C/'train_M1.json' if mode=='formal' else sandbox/f'{mode}.json'
            if not marker.exists() or (mode=='verify' and not verified_gates.exists()):
                if mode in ('interrupt','verify'):
                    outcome=invoke([TR,'src/train11.py',mode,str(m),str(sandbox)],mode,os.environ.copy(),fd)
                else:
                    if mode=='formal':assert read(verified_gates)['status']=='PASS' and read(verified_gates)['micro']==m
                    observed=[math.ceil(read(file)['reserved_GiB']*1024) for file in (sandbox/'gradient.json',sandbox/'continuous.json',sandbox/'reload.json') if file.exists()]
                    required=max(floor[m],max(observed)+3584 if observed else sizes[m])
                    outcome=ddp(mode,m,sandbox,fd,required)
                if outcome!='OK':
                    if outcome=='OOM':
                        if mode=='formal' or m==4:
                            floor[m]=max(required+1024,min(d['free_MiB'] for d in resources()['devices'])+512)
                            sizes[m]=floor[m]
                        else:sizes[m]=max(sizes[m]+2048,min(d['free_MiB'] for d in resources()['devices'])+512)
                    wait(mode,sizes[m]);retry=True;break
            assert read(marker)['status']=='PASS' and read(marker)['micro']==m
        if not retry:break
    if not (C/'matrices_M1.json').is_file():assert invoke([TR,'src/merge11.py','export'],'EXPORT',os.environ.copy(),fd)=='OK'
    if not (C/'merge_M1.json').is_file():single('MERGE',[EA,'src/merge11.py','verify'],fd)
    sha=digest(model_path('M1'))
    assert sha==read(C/'merge_M1.json')['sha256']
    p=OUT/'weights.sha256'
    value=f"{C3_SHA}  {model_path('C3')}\n{sha}  {model_path('M1')}\n"
    if p.read_text()!=value:
        assert p.read_text()==value.splitlines(keepends=True)[0]
        tmp=p.with_suffix('.tmp')
        with tmp.open('w') as f:
            f.write(value);f.flush();os.fsync(f.fileno())
        tmp.replace(p)
if __name__=='__main__':
    with (RUN/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (C/'merge_M1.json').exists() and SEL.exists():
            assert locked(DEC)['trigger'] and digest(model_path('M1'))==read(C/'merge_M1.json')['sha256']
        else:main(f.fileno())
