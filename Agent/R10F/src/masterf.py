"""R10F local supervisor. Existing children are discovered by inherited kernel locks."""
from driverf import *
from sealf import check,M
import datetime as dt
import traceback
import argparse
from monitor09 import resources as snapshot
P=OUT/'plans'
RES=OUT/'results'
TR=os.environ['TRAIN']
EA=os.environ['EASY']
def get(p):
    return read(p) if p.exists() else {}
def busy(name):
    with (RUN/(name+'.lock')).open('a') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def job(tag,prog):
    logname= 'watch' if tag=='watch' else 'driver' if tag=='train' else 'phase'
    with (LOG/(logname+'.log')).open('ab') as f:
        p=subprocess.Popen(prog,start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
    log('orchestration.jsonl',dict(utc=now(),tag=tag,pid=p.pid,command=shlex.join(prog)))
    return p
def start(tag,cmd):
    return job(tag,[TR,'src/phase10.py',tag,*cmd])
def good(name):
    return get(C/(name+'.json')).get('status')=='PASS'

def run(tag,cmd,after):
    stage(tag,after)
    if busy(tag):
        while busy(tag):time.sleep(3)
        if get(LOG/(tag+'.json')).get('state')=='complete':return
    p=start(tag,cmd)
    while p.poll() is None:
        if get(LOG/(tag+'.json')).get('state')=='wait':
            stage('WAIT_'+tag,after,min_free_MiB=15360 if tag=='B1' else 12288,reason='容量或基础设施暂不可用，90 秒重试')
        else:stage(tag,after)
        time.sleep(3)
    if p.returncode:raise RuntimeError(f'{tag} exit {p.returncode}, see logs/{tag}_*.log')
def front(mode):
    tc=ec=None
    if not good('train') and not busy('train'):
        assert mode=='resume','resume is needed for the outstanding training steps'
        tc=job('train',[TR,'src/driverf.py'])
    last=0
    while not good('train') or busy('train'):
        if tc and tc.poll() not in (0,None):raise RuntimeError('training driver failed')
        if not busy('train') and (tc is None or tc.poll() is not None) and not good('train'):
            raise RuntimeError('lost training process')
        # Admit a second worker only when remaining capacity suffices after steady-state training.
        if not ec and not busy('HISTORY') and not good('G4_history') and good('first12') and get(LOG/'stagef.json').get('stage')=='TRAIN' and time.monotonic()-last>=85:
            last=time.monotonic()
            devs=resources()
            log('admission.jsonl',dict(label='HISTORY_parallel',utc=now(),minimum=12288,devices=devs))
            if min(r['free_MiB'] for r in devs)>=12288:
                ec=start('HISTORY',[EA,'src/evalf.py','history'])
        time.sleep(5)
    assert get(C/'train.json')['step']==10850 and check()['end_step']==10850
    if not good('merge_F5'):
        run('DEPLOY',[TR,'src/deployf.py','F5'],'核验 F3 与 C3 历史轨迹')
    assert good('merge_F5')
    if not good('G4_history') or busy('HISTORY'):
        run('HISTORY',[EA,'src/evalf.py','history'],'按预登记顺序执行四组正式闭环')
    assert good('G4_history')
def publish(pending):
    run('DURATIONS',[TR,'src/durationsf.py'],'统计执行耗时和资源等待')
    flags=['--pending-b1'] if pending else []
    for i,(name,after) in enumerate([('stats','逐局独立复算'),('verify','生成中文报告'),('report','B1 同输入同步计时' if pending else '校验归档')]):
        run(('FIRST_' if pending else 'FINAL_')+name,[TR,'src/'+name+'f.py',*flags],after)
    final=read(C/'final_validation.json')
    assert final['status']==('PENDING_B1' if pending else 'PASS') and digest(OUT/'RETURN.md')==final['report_sha256']
def pipeline(mode):
    assert read(P/'identity.json')['name']=='R10F-F3-F5-10850'
    subprocess.run(['sha256sum','-c','plans/locked.sha256'],check=True)
    if M.exists():check()
    if mode!='verify' and good('final_validation'):
        assert read(C/'final_validation.json')['report_sha256']==digest(OUT/'RETURN.md')
        print('已验收，详见 RETURN.md');return
    if mode=='verify' and not good('G4'):
        subprocess.run([TR,'src/engineeringf.py','--live'],check=True)
        print('部分核验，尚无完整闭环结论');return
    if get(LOG/'stagef.json').get('stage')=='COMPLETE':stage('VERIFY','独立复算')
    if not busy('watch'):
        job('watch',[TR,'src/watchf.py']);time.sleep(1);assert busy('watch')
    if mode!='verify':
        front(mode)
        cases=read(P/'design.json')['formal']
        assert cases==['F5_42','C5_42','C5_43','F5_43']
        for case in cases:
            if not good('G4_'+case) or not good('G4') and case==cases[-1]:
                run('EVAL_'+case,[EA,'src/evalf.py',case],'复核本组 500 波并继续后续评测和统计')
            assert good('G4_'+case)
    assert all(good(k) for k in ('G0','G1','G2','G3','first12','train','merge_C5','merge_F5','G4_history','G4'))
    check()
    for k in ['C3','F3','C5','F5']:run('CHECK_'+k,[TR,'src/deployf.py','check',k],'复核权重和训练状态')
    run('ENGINEERING',[TR,'src/engineeringf.py'],'计算完整闭环统计')
    if not (RES/'b1.json').exists():
        publish(True)
        if mode=='verify':stage('PENDING_B1','resume 补测 B1');return
        run('B1',[EA,'src/evalf.py','b1'],'同卡 ABBA 延迟独立复算并归档')
    publish(False)
    run('ARCHIVE',['sha256sum','--check','weights.sha256'],'核对最终清单')
    data=read(C/'final_validation.json')
    assert data['status']=='PASS' and data['report_sha256']==digest(OUT/'RETURN.md')
    stage('COMPLETE','见 RETURN.md，共享 B1 已测，独占精测待补' if data.get('precise_b1_pending') else '见 RETURN.md')
    for j in range(15):
        if get(OUT/'STATUS.json').get('stage')=='COMPLETE':break
        time.sleep(1)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['inspect','resume','verify','eval'])
    mode=ap.parse_args().action
    if mode=='inspect':
        obj=read(OUT/'STATUS.json')
        obj.update(latest_train=get(LOG/'train_live.json'),latest_eval=get(LOG/'eval_live.json'),inspect_utc=now(),
                   active_locks=[k for k in ('run','train','watch','HISTORY','eval','B1') if busy(k)],current_devices=resources())
        print(json.dumps(obj,ensure_ascii=False,indent=2))
    else:
        with (RUN/'run.lock').open('a+') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print('R10F supervisor already active. Use inspect.');sys.exit(0)
            save(RUN/'supervisor.json',dict(utc=now(),pid=os.getpid(),mode=mode,pgid=os.getpgrp(),script_sha256=digest(__file__)))
            try:pipeline(mode)
            except Exception as e:
                traceback.print_exc()
                if not busy('train'):stage('BLOCKED','核查故障后执行 resume',reason=repr(e))
                raise
