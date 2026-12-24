"""R10F local ranks, resource admission, private ports and durable launch records."""
from common import *
from devices import now,MAP,env_for,check_proc
import socket,time,subprocess,fcntl,shlex,datetime
RUN=OUT/'runtime'
def log(name,rec):
    with (LOG/name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);print(json.dumps(rec,ensure_ascii=False),file=f,flush=True)
def resources():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    devices=[]
    for i,l in enumerate(raw.splitlines()):
        idx,u,free,used,util=l.split(', ')
        check_proc(i)
        assert int(idx)==i and u==MAP[i]['visible']
        devices.append(dict(gpu=i,uuid=u,free_MiB=int(free),used_MiB=int(used),util=int(util)))
    assert len(devices)==8
    return devices
def minimum(micro):
    # For each new process, budget allocator peak, 160 MiB for DDP buckets, 1.5 GiB for runtime and 5 GiB reserve.
    if micro==16:
        peak=read(C/'G2.json')['peak_reserved_GiB']
        if (C/'accum_8.json').exists():peak=read(C/'accum_8.json')['baseline']['peak_reserved_GiB']
    else:
        record=read(C/f'accum_{micro}.json')
        assert record['status']=='PASS' and record['relative_recomposition']<=1.e-4
        peak=record['peak_reserved_GiB']
    return int((peak+6.5)*1024+160+.999)
def ddp(micro,script,args,tag,lockfd):
    devs=resources();threshold=minimum(micro)
    log('admission.jsonl',dict(utc=now(),label=tag,micro=micro,minimum=threshold,devices=devs))
    if min(d['free_MiB'] for d in devs)<threshold:return 75
    env=env_for(list(range(8)))
    with socket.socket() as a,socket.socket() as b:
        for sock in (a,b):sock.bind(('127.0.0.1',0))
        port=a.getsockname()[1]
        env.update(NCCL_RAS_ADDR=f'127.0.0.1:{b.getsockname()[1]}',NCCL_DEBUG='WARN',NCCL_ALGO='Ring',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    prog=[os.environ['TRAIN'],'-m','torch.distributed.run','--nproc_per_node=8','--master_addr=127.0.0.1',f'--master_port={port}','--max_restarts=0','src/'+script,*args]
    return invoke(prog,env,tag,lockfd)
def invoke(prog,env,tag,lockfd):
    path=LOG/f'{tag}_{time.time_ns()}.log'
    start=time.monotonic()
    with path.open('xb') as f:
        proc=subprocess.Popen(prog,env=env,start_new_session=True,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lockfd,))
        rec=dict(label=tag,command=shlex.join(prog),program=prog,cwd=str(OUT),pid=proc.pid,pgid=proc.pid,started=now(),output=str(path),
            env={k:env.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','NCCL_RAS_ADDR','NCCL_ALGO','OMP_NUM_THREADS']})
        log('commands.jsonl',rec);save(LOG/'active.json',rec)
        print('LAUNCH',now(),tag,path,flush=True)
        rc=proc.wait()
    log('execution.jsonl',dict(**rec,elapsed=time.monotonic()-start,ended=now(),rc=rc))
    if rc and any(k in path.read_text(errors='replace')[-90000:] for k in ('CUDA out of memory','OutOfMemoryError','assert free > 6 * 2**30','insufficient memory')):return 75
    return rc
