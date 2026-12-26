import sys,os,time,datetime as dt,json,subprocess as sp,threading,traceback,signal,hashlib,contextlib
from pathlib import Path
from common import digest,read,save
R=Path.cwd()
assert R==Path('/home/jmguo/code/LooSkip/Agent/R16') and __debug__
os.set_inheritable(9,False)
os.set_inheritable(7,False)
BJ=dt.timezone(dt.timedelta(hours=8))
def now(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,BJ).isoformat(timespec='seconds')
S=dict(stage='AUDIT',pid=os.getpid(),started=now(),active={},train=0,dev=0,shards=0,step=0,best_epoch=None,waves=0,error=None,eta=None,progress_at=None,wait_s=0)
halt=threading.Event();lock=threading.RLock()
def atomic(file,text):
    p=Path(file);t=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with t.open('w') as f:f.write(text);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def log(file,x):
    with open(file,'a') as f:print(json.dumps(x,ensure_ascii=False),file=f)
def update(**kw):
    with lock:S.update(kw)
def progress(**kw):update(progress_at=now(),**kw)
def phase(stage,detail):
    print(now(),stage,detail);update(stage=stage,detail=detail);beat()
def snapshot():
    typ=S['stage']
    return f"""# R16 两级路由 · {typ}

北京时间 {now()}，{S.get('detail','')}。正式训练 {S['step']} 步，最佳轮 {S['best_epoch']}。已提交 {S['waves']*4}/2000 局，剩余 {2000-S['waves']*4} 局。预计完成 {S.get('eta') or '尚无足够吞吐数据'}。

训练集 {S['train']}/30598 窗，开发集 {S['dev']}/3372 窗，已提交 {S['shards']} 片。最近进展 {S.get('progress_at')}。活跃设备 {S['active']}。

{S.get('error') or '运行记录见 STATUS.json 和 logs/supervisor.log。'}

仅异常中断后在 {R} 运行 `bash launch.sh` 复核并续接。
"""
def beat():
    with lock:
        update(heartbeat=now())
        atomic('STATUS.json',json.dumps(S,ensure_ascii=False,indent=2)+'\n')
        log('logs/heartbeat.jsonl',S)
        print(now(),'heartbeat',S['stage'],S['detail'],S['shards'],S['step'],S['waves'],S['active'])
        if S["stage"] not in ("VERIFY","DONE") and not Path('DONE').exists():atomic('RETURN.md',snapshot())
def pulse():
    while not halt.wait(30):
        try:beat()
        except Exception:traceback.print_exc()
def release(unit):
    p=Path('plans')/(unit+'.release')
    print(now(),'checking publication',unit)
    while not p.exists():
        if halt.wait(2):raise InterruptedError(unit)
    d=read(p)
    assert d and all(digest(k)==v for k,v in d.items()),unit
    print(now(),'release verified',unit,d)
def stop(*a):raise InterruptedError('termination requested')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGHUP,stop)
def main():
    import pipeline as c
    s=sys.modules[__name__];c.sup=s
    if Path('BLOCKED').exists():Path('BLOCKED').replace('review/'+str(time.time_ns())+'-BLOCKED')
    try:
        release('base')
        phase('AUDIT','F5、历史资产与真实数据核验')
        c.scan()
        c.run('precheck',['src/precheck16.py'])
        sp.run(['sha256sum','-c','--quiet','DONE'],cwd='../R15',check=True)
        progress(detail='F5 与 R15 回执已核验');beat()
        def probe():
            release('probe')
            receipt=Path('checks/probe16.json')
            if receipt.exists():
                assert digest(receipt)=='abbf7e381e0cf17f26c2279450dc325eba74b543e5ee03c5ae2e3bcf5da6d505' and read(receipt)['script']==digest('src/probe16.py')
                print(now(),'probe receipt verified')
            else:c.run('probe',['src/probe16.py'],True)
            progress(probe='PASS');beat()
        import concurrent.futures
        ex=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future=ex.submit(probe)
        release('diagnosis')
        if Path('plans/deployment.json').exists():
            audit=read('checks/audit.json')
            assert all(digest(k)==h for k,h in audit['files'].items())
            print(now(),'signed development diagnostics found')
        else:c.run('diagnosis',['src/diagnosis16.py'])
        assert read('checks/audit.json')['status']=='PASS'
        progress(train=30598,dev=3372,detail='R15 误差分解与结构选择已完成');beat()
        release('stages')
        import stages16
        stages16.main(s,c,future)
    finally:
        halt.set()
        for p in list(c.procs.values()):
            try:c.terminate(p)
            except Exception:traceback.print_exc()
if __name__=='__main__':
    t=threading.Thread(target=pulse,daemon=True);t.start()
    try:main()
    except BaseException as e:
        traceback.print_exc()
        update(stage='BLOCKED',error=str(e) or repr(e));atomic('BLOCKED',snapshot());beat();sys.exit(1)
    finally:halt.set();t.join(2)
