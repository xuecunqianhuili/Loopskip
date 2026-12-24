"""G3 subprocesses, resume handoff and admission for one F trajectory."""
from launch10 import *
from sealf import check,seal,M
def stage(label,next_,**record):
    prev=read(LOG/'stagef.json') if (LOG/'stagef.json').exists() else {}
    x=dict(stage=label,next=next_,driver=os.getpid(),**record)
    if all(prev.get(k)==x.get(k) for k in prev.keys()|x.keys() if k!='utc'):return
    x['utc']=now()
    save(LOG/'stagef.json',x);log('stages.jsonl',x)
    print(now(),label,next_,flush=True)
def choose():
    if M.exists():return check()['micro']
    while True:
        devs=resources()
        thresholds={m:minimum(m) for m in (16,8,4) if m==16 or (C/f'accum_{m}.json').exists()}
        size=next((m for m,limit in thresholds.items() if all(d['free_MiB']>=limit for d in devs)),None)
        log('admission.jsonl',dict(utc=now(),label='choose',devices=devs,thresholds=thresholds,micro=size))
        if size:
            seal(size)
            return size
        stage('WAIT_G3','八卡容量满足后自动锁定负载可承受的最大微批并启动恢复门禁',min_free_MiB=min(thresholds.values()),thresholds=thresholds)
        time.sleep(78)
def ready(size,label):
    lim=minimum(size)
    while True:
        devs=resources()
        if min(x['free_MiB'] for x in devs)>=lim:return
        stage('WAIT_'+label,'恢复同一八卡拓扑并继续执行',min_free_MiB=lim,micro=size)
        log('admission.jsonl',dict(utc=now(),label=label,devices=devs,threshold=lim,micro=size))
        time.sleep(78)
def execute(fd):
    for i in range(3):assert read(C/f'G{i}.json')['status']=='PASS'
    size=choose()
    assert digest(BASE)==BASE_SHA
    while not (C/'G3.json').exists():
        sandbox=C/f'restart_{time.time_ns()}'
        for mode in ['continuous','half','interrupt','reload','verify']:
            label='G3_'+mode
            if mode in ('interrupt','verify'):
                stage(label,'检查旧断点可恢复性及逐步哈希',micro=size)
                code=invoke([sys.executable,'src/restartf.py',mode,str(sandbox)],os.environ.copy(),label,fd)
            else:
                ready(size,label)
                stage(label,'比对连续 12 步与断点恢复后的 6 加 6 步',micro=size)
                code=ddp(size,'trainf.py',[mode,str(sandbox)],label,fd)
            if code==75:
                stage('WAIT_'+label,'保留沙箱并重新测试',reason='运行时容量不足',min_free_MiB=minimum(size))
                time.sleep(88);break
            if code:raise RuntimeError(f'{label} rc {code}')
    check()
    assert read(C/'G3.json')['status']=='PASS' and read(C/'G3.json')['manifest']==digest(M)
    while not (C/'train.json').exists():
        ready(size,'TRAIN')
        stage('TRAIN','固定末端学习率续训至 10850 步，校验 F5 部署',micro=size)
        code=ddp(size,'trainf.py',['formal',str(OUT)],'TRAIN',fd)
        if code==75:
            stage('WAIT_TRAIN','从最新已提交断点恢复',reason='运行时容量不足',min_free_MiB=minimum(size))
            time.sleep(88);continue
        if code:raise RuntimeError(f'TRAIN rc {code}')
    assert read(C/'train.json')['step']==10850 and read(C/'first12.json')['status']=='PASS'
    stage('TRAIN_DONE','部署 F5 并完成历史复核')
if __name__=='__main__':
    with (RUN/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:execute(lock.fileno())
        except Exception as e:
            stage('BLOCKED','检查异常并重试',reason=repr(e));raise
