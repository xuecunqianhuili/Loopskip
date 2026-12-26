import sys,os,time,datetime as dt,json,threading,traceback,signal,contextlib
from pathlib import Path
from common import digest,read
R=Path.cwd()
assert R==Path('/home/jmguo/code/LooSkip/Agent/R18B') and __debug__
for fd in [7,9]:os.set_inheritable(fd,False)
BJ=dt.timezone(dt.timedelta(hours=8))
def now(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,BJ).isoformat(timespec='seconds')
prev=read('STATUS.json') if Path('STATUS.json').exists() else {}
S=dict(stage='AUDIT',pid=os.getpid(),started=prev.get('started',now()),restart=now(),active={},waves=prev.get('waves',0),total_waves=500,error=None,eta=None,progress_at=prev.get('progress_at'),wait_s=prev.get('wait_s',0),retries=prev.get('retries',0),last_submission=prev.get('last_submission'),detail='正式来源检查',recovery='cd '+str(R)+' && bash launch.sh')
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
    log('logs/stages.jsonl',dict(stage=stage,time=now(),unix=time.time(),pid=os.getpid()))
    print(now(),stage,detail);update(stage=stage,detail=detail,stage_started=now());beat()
def beat():
    with lock:
        update(heartbeat=now(),episodes=4*S['waves'])
        if S['stage']=='B1':
            update(raw_round_counts={x.name:len(list(x.glob('plain_*.json'))) for x in Path('results/latency_raw').glob('*') if x.is_dir()})
        atomic('STATUS.json',json.dumps(S,ensure_ascii=False,indent=2)+'\n')
        log('logs/heartbeat.jsonl',S)
        print(now(),'heartbeat',S['stage'],S['detail'],S['waves'],S['active'],S['eta'])
def pulse():
    while not halt.wait(30):
        try:beat()
        except Exception:traceback.print_exc()
def release(unit):
    p=Path('plans')/(unit+'.release')
    while not p.exists():
        update(detail='等待自检并原子发布 '+unit)
        if halt.wait(2):raise InterruptedError(unit)
    d=read(p)
    for k,h in d.items():assert digest(k)==h,('code signature',unit,k)
    assert d
    print(now(),'release verified',unit,d)
def stop(*a):raise InterruptedError('termination requested')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGHUP,stop)
def main():
    import pipeline18 as c
    s=sys.modules[__name__];c.sup=s
    if Path('BLOCKED').exists():Path('BLOCKED').replace('review/'+str(time.time_ns())+'-BLOCKED')
    try:
        release('base')
        phase('AUDIT','R17、R18A、F5、Min-Max、环境版本与原槽验签')
        c.scan()
        hist=c.spawn('history',['src/stats18.py','--history'])
        c.run('assets',['src/audit18.py'])
        assert read('checks/assets.json')['status']=='PASS'
        progress(assets='PASS')
        c.run('prepare_b1',['src/latency18.py','--prepare'])
        progress(b1_inputs=digest('plans/b1.json'))
        release('model')
        phase('STEP0','B1 与 B4 的 R17 原提案、开关、静态动作和混合槽位等价检查')
        if not Path('checks/model_step0.json').exists():c.run('step0',['src/step18.py'],True)
        assert read('checks/model_step0.json')['status']=='PASS'
        c.finish(hist);progress(step0='PASS',history=digest('checks/history18.json'));beat()
        release('eval')
        phase('FREEZE','冻结唯一部署包、波槽计划及干预规则')
        c.run('freeze',['src/freeze18.py'])
        from fleet18 import main as fleet
        fleet(c)
        assert Path('DONE').is_file()
        progress(waves=500,eta=None,active={},children={},error=None,report=str(R/'RETURN.md'))
        phase('DONE','完整 2000 局、B1、首差与独立复算通过')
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
        update(blocked_stage=S['stage'],stage='BLOCKED',error=str(e) or repr(e),traceback=traceback.format_exc(),eta=None)
        atomic('BLOCKED',json.dumps(S,ensure_ascii=False,indent=2)+'\n');beat();sys.exit(1)
    finally:halt.set();t.join(2)
