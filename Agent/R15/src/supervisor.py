import sys,os,time,datetime as dt,json,subprocess as sp,threading,traceback,signal,hashlib,contextlib
from pathlib import Path
from common import digest,read,save
R=Path.cwd()
assert R==Path('/home/jmguo/code/LooSkip/Agent/R15') and __debug__
os.set_inheritable(9,False)
os.set_inheritable(7,False)
BJ=dt.timezone(dt.timedelta(hours=8))
def now(t=None):return dt.datetime.fromtimestamp(time.time() if t is None else t,BJ).isoformat(timespec='seconds')
due=dt.datetime(2026,12,25,10,tzinfo=BJ).timestamp()
S=dict(stage='PREFLIGHT',pid=os.getpid(),started=now(),active={},train=0,dev=0,shards=0,step=0,best_epoch=None,waves=0,error=None,eta=None,progress_at=None,wait_s=0)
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
    return f"""# R15 夜间任务 · {typ}

北京时间 {now()}，{S.get('detail','')}。正式训练 {S['step']} 步，最佳轮 {S['best_epoch']}。已提交 {S['waves']*4}/2000 局，剩余 {2000-S['waves']*4} 局。预计完成 {S.get('eta') or '尚无足够吞吐数据'}。

训练集 {S['train']}/30598 窗，开发集 {S['dev']}/3372 窗，已提交 {S['shards']} 片。最近进展 {S.get('progress_at')}。活跃设备 {S['active']}。

{S.get('error') or '运行记录见 STATUS.json 和 logs/supervisor.log。'}

仅异常中断后在 {R} 运行 `bash launch.sh` 复核并续接。
"""
def beat():
    with lock:
        if Path('run/train.json').exists():
            d=read('run/train.json')
            if d.get('step',0)>S['step']:progress()
            update(step=d.get('step',0),best_epoch=d.get('best_epoch'),training=d)
        update(heartbeat=now())
        atomic('STATUS.json',json.dumps(S,ensure_ascii=False,indent=2)+'\n')
        log('logs/heartbeat.jsonl',S)
        print(now(),'heartbeat',S['stage'],S['detail'],S['shards'],S['step'],S['waves'],S['active'])
        if S['stage']!='DONE' and not Path('DONE').exists():atomic('RETURN.md',snapshot())
        if (time.time()>=due or S['stage'] in ('BLOCKED','DONE')) and not Path('MORNING.md').exists():atomic('MORNING.md',Path('RETURN.md').read_text())
def pulse():
    while not halt.wait(min(30,max(0.25,due-time.time())) if time.time()<due else 30):
        try:beat()
        except Exception:traceback.print_exc()
def release(unit):
    p=Path('plans')/(unit+'.release')
    print(now(),'checking publication',unit)
    while not p.exists():time.sleep(2)
    d=read(p)
    assert d and all(digest(k)==v for k,v in d.items()),unit
    print(now(),'release verified',unit,d)
def stop(*a):raise InterruptedError('termination requested')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGHUP,stop)
def main():
    phase('PREFLIGHT','资产与轨迹核验')
    for unit,script in [('precheck','precheck'),('index','labels_index')]:
        release(unit)
        with open('logs/'+unit+'.log','a') as f:
            p=sp.Popen([sys.executable,'src/'+script+'.py'],stdout=f,stderr=sp.STDOUT)
            try:
                if p.wait():raise RuntimeError(Path(f.name).read_text()[-1600:])
            finally:
                if p.poll() is None:p.terminate();p.wait()
        progress(detail=unit+' PASS');beat()
    release('pipeline')
    import pipeline
    pipeline.main(sys.modules[__name__])
if __name__=='__main__':
    t=threading.Thread(target=pulse,daemon=True);t.start()
    try:main()
    except BaseException as e:
        traceback.print_exc()
        update(stage='BLOCKED',error=str(e) or repr(e));atomic('BLOCKED',snapshot());beat();sys.exit(1)
    finally:halt.set();t.join(2)
