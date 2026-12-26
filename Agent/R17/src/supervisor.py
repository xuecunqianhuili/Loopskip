import sys,os,time,datetime as dt,json,subprocess as sp,threading,traceback,signal,hashlib,contextlib
from pathlib import Path
from common import digest,read,save
R=Path.cwd()
assert R==Path('/home/jmguo/code/LooSkip/Agent/R17') and __debug__
os.set_inheritable(9,False)
os.set_inheritable(7,False)
BJ=dt.timezone(dt.timedelta(hours=8))
def now(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,BJ).isoformat(timespec='seconds')
S=dict(stage='AUDIT',pid=os.getpid(),started=now(),active={},roots=0,root_total=2560,mothers=0,anchors=0,anchor_total=None,
       branches=0,branch_total=None,suffix_steps=0,suffix_steps_per_s=0,waves=0,error=None,eta=None,progress_at=None,wait_s=0,retries=0)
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
    return f"""# R17 真实闭环分叉 · {typ}

北京时间 {now()}，{S.get('detail','')}。已锁定 {S['roots']} / 2560 根，母轨迹 {S['mothers']}，锚点 {S['anchors']}，已提交分支 {S['branches']}。闭环已提交 {S['waves']*4}/2000 局。
预计结束 {S.get('eta') or '暂无足够实测数据'}，{S.get('eta_basis','按阶段记录')}。最近提交 {S.get('progress_at')}。

{S.get('error') or '运行记录见 STATUS.json 和 logs/supervisor.log。'}

仅异常中断后在 {R} 运行 `bash launch.sh` 复核并续接。
"""
def beat():
    with lock:
        update(heartbeat=now(),episodes=4*S['waves'])
        atomic('STATUS.json',json.dumps(S,ensure_ascii=False,indent=2)+'\n')
        log('logs/heartbeat.jsonl',S)
        print(now(),'heartbeat',S['stage'],S['detail'],S['mothers'],S['branches'],S['waves'],S['active'])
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
        phase('AUDIT','F5、R16 最终包、Min-Max 与原槽核验')
        c.scan()
        c.run('precheck',['src/precheck17.py'])
        assert read('checks/assets.json')['status']=='PASS'
        progress()
        phase('STEP0','R16 冻结特征、原槽等价及随机初始化')
        import concurrent.futures
        def model():
            release('model')
            if not Path('checks/model_step0.json').is_file():
                c.run('model_step0',['src/model_step0.py'],True)
            assert read('checks/model_step0.json')['status']=='PASS'
            progress(model_step0='PASS');beat()
        worker=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future=worker.submit(model)
        release('prepare')
        import prepare17
        prepare17.main(c,future)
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
        update(blocked_stage=S['stage'],stage='BLOCKED',error=str(e) or repr(e));atomic('BLOCKED',snapshot());beat();sys.exit(1)
    finally:halt.set();t.join(2)
