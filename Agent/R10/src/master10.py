"""R10 local supervisor. Existing children are discovered by inherited kernel locks."""
from launch10 import *
from seal10 import check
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
    logname='driver' if tag=='train' else 'phase'
    with (LOG/(logname+'.log')).open('ab') as f:
        p=subprocess.Popen(prog,start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
    log('orchestration.jsonl',dict(utc=now(),tag=tag,pid=p.pid,command=shlex.join(prog)))
    return p
def start(tag,cmd):
    return job(tag,[TR,'src/phase10.py',tag,*cmd])
def good(name):
    return get(C/(name+'.json')).get('status')=='PASS'
def status(stage,next_,reason=None):
    live=get(LOG/'train_live.json')
    ev=get(LOG/'eval_live.json')
    resources_=snapshot()
    st=get(LOG/'stage.json')
    ids=['G0','G1','G2','G3','train','G4_C3','merge_C6','G4_C6','G4','engineering','stats_validation','final_validation']
    passed=[k for k in ids if good(k)]
    if 'train' not in passed and 'TRAIN' in stage and st.get('stage','').startswith('WAIT'):
        reason=reason or str(st)
    tag=stage.split('+')[-1]
    curr=get(LOG/(tag+'.json'))
    if curr.get('state')=='wait':reason=reason or '资源或基础设施暂不可用，90 秒后重试'
    if stage.startswith('TRAIN') and 'train' not in passed:
        val=live
    elif stage.startswith('G4_'):val=ev
    else:val={}
    stamp=dt.datetime.now(dt.timezone.utc)
    if val and (stamp-dt.datetime.fromisoformat(val['utc'])).total_seconds()>600:
        reason=reason or '运行心跳超过 10 分钟未更新，核查阶段日志'
    eta=val.get('eta_s')
    if eta is not None:eta=(dt.datetime.fromisoformat(val['utc'])+dt.timedelta(seconds=eta)).isoformat()
    groups={case:get(RES/case/'run.json').get('episodes') for case in ['C3_42','C3_43','C6_42','C6_43']}
    return dict(id=read(P/'identity.json'),utc=now(),timezone='UTC',stage=stage,epoch=live.get('epoch',3),step=live.get('step',6510),
             final_step=13020,steps_per_epoch=2170,completed=passed,supervisor=os.getpid(),supervisor_lock='runtime/run.lock',
             driver=st,train=live,throughput=val.get('steps_s',val.get('episodes_per_hour')),throughput_units='steps/s' if val is live else 'episodes/h' if val is ev else None,
             checkpoint=live.get('checkpoint',read(P/'manifest.json')['origin']),last_eval_heartbeat=ev,formal_episodes=groups,
             b1='exclusive' if get(RES/'b1.json').get('exclusive') else 'shared' if (RES/'b1.json').exists() else 'pending',
             resources=resources_,eta_current_phase_utc=eta,next=next_,stall=reason,interval_s=1180,report=str(OUT/'RETURN.md') if (OUT/'RETURN.md').exists() else None)
last=0;prev=None
def sync(stage,next_,reason=None,force=False):
    global prev,last
    t=time.monotonic()
    key=(stage,next_,reason,get(LOG/'stage.json').get('stage'))
    if 'G4' in stage:
        e=get(LOG/'eval_live.json')
        key+=e.get('case'),e.get('stage')
    if not force and prev==key and t-last<1180:return
    data=status(stage,next_,reason)
    save(OUT/'STATUS.json',data);log('monitor.jsonl',data)
    save(LOG/'master_stage.json',dict(stage=stage,utc=data['utc'],step=data['step'],next=next_,stall=data['stall']))
    print(now(),stage,data['step'],data['eta_current_phase_utc'],data['stall'],next_,flush=True)
    prev=key;last=t
def run(tag,cmd,next_):
    sync(tag,next_,force=True)
    if busy(tag):
        while busy(tag):
            sync(tag,next_);time.sleep(6)
        if get(LOG/(tag+'.json')).get('state')=='complete':return
    proc=start(tag,cmd)
    while proc.poll() is None:
        sync(tag,next_)
        time.sleep(4)
    if proc.returncode:raise RuntimeError(f'{tag} exit {proc.returncode}, see logs/{tag}_*.log')
def front(mode,cfg):
    tc=None;ec=None
    if not good('train') and not busy('train'):
        assert mode=='resume','No completed training. Run resume.'
        tc=job('train',[TR,'src/driver10.py'])
    if (C/'train.json').exists():assert good('train')
    attached=busy('G4_C3')
    deferred=False
    while True:
        if tc is not None and tc.poll() not in (None,0):raise RuntimeError('training driver failed')
        if ec is not None and ec.poll() not in (None,0):raise RuntimeError('C3 verification failed')
        done=good('train') and not busy('train')
        if not done and not busy('train') and (tc is None or tc.poll() is not None):
            raise RuntimeError('training interrupted, check logs/stage.json')
        ref=good('G4_C3') and not busy('G4_C3')
        if not ref and not busy('G4_C3') and (ec is None or ec.poll() is not None):
            if attached:raise RuntimeError('G4_C3 interrupted, check logs/G4_C3.json')
            need=12288+(minimum(cfg['micro']) if not done and not (LOG/'train_live.json').exists() else 0)
            deferred=min(x['free_MiB'] for x in resources())<need
            if not deferred:
                ec=start('G4_C3',[EA,'src/eval10.py','c3']);attached=True
        if done and ref:break
        name='G4_C3' if done else 'TRAIN' if ref else 'TRAIN+G4_C3'
        sync(name,'核验 C6 合并及原生推理' if ref else '完成 C3 复跑核验及同轨迹续训',
            'C3 复核暂缓，空闲显存不足，75 秒后复查' if deferred else None)
        time.sleep(75 if deferred else 6)
    assert read(C/'train.json')['step']==13020
def publish(pending):
    flags=['--pending-b1'] if pending else []
    for i,(name,after) in enumerate([('stats','逐局独立复算'),('verify','生成中文报告'),('report','B1 同输入同步计时' if pending else '校验归档')]):
        run(('FIRST_' if pending else 'FINAL_')+name,[TR,'src/'+name+'10.py',*flags],after)
    final=read(C/'final_validation.json')
    assert final['status']==('PENDING_B1' if pending else 'PASS') and digest(OUT/'RETURN.md')==final['report_sha256']
def pipeline(mode):
    cfg=check()
    assert cfg['identity']['id']=='R10-A-C3-C6-LoRA-13020'
    assert all(digest(OUT/k)==v for k,v in read(P/'eval10.json')['code'].items())
    if mode!='verify':
        front(mode,cfg)
        if not good('merge_C6'):
            run('DEPLOY',[TR,'src/deploy10.py','C6'],'C6 自检与正式评测')
        assert good('merge_C6')
        if not good('G4'):
            run('G4_C6',[EA,'src/eval10.py','c6'],'逐局配对与统计复核')
    assert all(good(k) for k in ['G0','G1','G2','G3','G4_C3','G4_C6','G4','merge_C6','train'])
    for k in ('C3','C6'):run('CHECK_'+k,[TR,'src/deploy10.py','check',k],'复核权重和训练状态')
    run('ENGINEERING',[TR,'src/engineering10.py'],'计算完整闭环统计')
    if not (RES/'b1.json').exists():
        publish(True)
        if mode!='verify':run('B1',[EA,'src/eval10.py','b1'],'加入 B1 实测并复核发布')
    if (RES/'b1.json').exists():publish(False)
    run('ARCHIVE',['sha256sum','--check','weights.sha256'],'核对最终清单')
    data=read(C/'final_validation.json')
    assert data['report_sha256']==digest(OUT/'RETURN.md') and data['engineering_sha256']==digest(C/'engineering.json')
    done=('COMPLETE' if data['status']=='PASS' else 'PENDING_B1')
    sync(done,'见 RETURN.md' if not data['precise_b1_pending'] else '见 RETURN.md，独占 B1 精确延迟待补',force=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['inspect','resume','verify','eval'])
    mode=ap.parse_args().action
    if mode=='inspect':
        obj=read(OUT/'STATUS.json')
        obj.update(latest_train=get(LOG/'train_live.json'),latest_eval=get(LOG/'eval_live.json'),inspect_utc=now(),
                   active_locks=[k for k in ('run','train','G4_C3','G4_C6','eval','B1') if busy(k)],current_devices=resources())
        print(json.dumps(obj,ensure_ascii=False,indent=2))
    else:
        with (RUN/'run.lock').open('a+') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print('R10 supervisor already active. Use inspect.');sys.exit(0)
            save(RUN/'supervisor.json',dict(utc=now(),pid=os.getpid(),mode=mode,pgid=os.getpgrp(),script_sha256=digest(__file__)))
            try:pipeline(mode)
            except Exception as e:
                traceback.print_exc()
                sync('BLOCKED','查阅 logs/monitor.log 和对应阶段日志，修复后 resume',repr(e),True)
                raise
