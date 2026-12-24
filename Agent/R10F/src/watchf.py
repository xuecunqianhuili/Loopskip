from launch10 import *
from zoneinfo import ZoneInfo
from monitor09 import resources as snap
def bj():
    return datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def get(p):
    return read(p) if p.exists() else {}
def pulse():
    g=get(LOG/'stagef.json');t=get(LOG/'train_live.json');e=get(LOG/'eval_live.json')
    stage=g.get('stage','PREFLIGHT')
    try:dev=snap()
    except Exception as error:dev=dict(error=repr(error),devices=[])
    dynamic=(OUT/'plans/dynamic.json').is_file()
    threshold=12032 if dynamic else g.get('min_free_MiB',12493)
    insufficient=[k['i'] for k in dev['devices'] if k['free_MiB']<threshold]
    waiting=stage.startswith('WAIT') or stage=='PREFLIGHT'
    active=e if stage.startswith(('HISTORY','EVAL')) else t if stage in ['TRAIN','TRAIN_PROBE'] else {}
    eta=active.get('eta_s')
    msg=g.get('reason')
    if waiting and dynamic:msg='90 秒内复查启动资格及基础设施，无指定卡等待'
    elif waiting and insufficient:msg=f'物理卡 {insufficient} 余量不足，所需空闲 {threshold} MiB，90 秒内复查，其他作业释放时间未知'
    info=dict(identity=read(OUT/'plans/identity.json'),beijing=bj(),utc=now(),stage=stage,phase=g,devices=dev['devices'],gpu_error=dev.get('error'),
      step=t.get('step',6510),extra_steps=t.get('step',6510)-6510,epoch=t.get('epoch',3),loss_main=t.get('loss_main'),loss_future=t.get('loss_future'),
      loss_total=t.get('loss_total'),train=t,throughput=active.get('steps_s',active.get('episodes_per_hour')),eta_s=eta,
      eta_beijing=(datetime.datetime.now(ZoneInfo('Asia/Shanghai'))+datetime.timedelta(seconds=eta)).isoformat(timespec='seconds') if eta else None,
      eval=e,completed_waves=e.get('completed_waves',0),formal={p.parent.name:read(p)['episodes'] for p in (OUT/'results').glob('*/run.json')},
      checkpoint=t.get('checkpoint',str(OUT.parent/'R09/checkpoints/F/step_06510.pt')),next=g.get('next','审计标签、样本流、F3 与 C5，容量满足即启动八卡门禁'),
      anomaly=msg,watcher=os.getpid(),next_check_seconds=90 if waiting else 1170)
    design=read(OUT/'plans/design.json')
    cases=design['reference']+design['formal']
    pairs={case:{kind:len(list((C/'repeat'/case/kind).glob('wave_*.json'))) for kind in ['repeatA','repeatB']} for case in cases}
    scored={case:len(list((OUT/'recordings'/case).glob('wave_*.json'))) for case in cases}
    b1=get(OUT/'results/b1.json')
    verified_cases=[case for case in cases if get(C/f'G4_{case}.json').get('status')=='PASS']
    info.update(selfcheck_waves=pairs,selfcheck_done=sum(sum(r.values()) for r in pairs.values()),selfcheck_required=128,
        committed_waves_by_group=scored,required_new_episodes=8000,new_episodes_committed=4*sum(scored[k] for k in design['formal']),
        published_cases=verified_cases,B1_measured=b1.get('status')=='PASS',B1_exclusive=b1.get('exclusive'),
        sixty_minute_target='2000 formal episodes per group, full elapsed only')
    if dynamic:
        info.update(physical_schedule='dynamic B4',cross_device_validated=[i for i in range(8) if get(C/f'transfer_gpu{i}.json').get('status')=='PASS'],admit_single_MiB=12032,admit_double_MiB=24576)
    if e and stage.startswith(('WAIT_HISTORY','WAIT_EVAL','EVAL','HISTORY')):
        active=False
        latest=None
        for f in sorted((LOG/'eval'/e['case']/e['stage']).glob('*/execution.json'),reverse=True):
            latest=get(f)
            active=latest.get('status')=='STARTED' and time.time()-f.stat().st_mtime<75
            break
        if not active:
            info.update(eta_s=None,eta_beijing=None,throughput=None)
        else:
            info.update(throughput=e.get('episodes_per_hour'),anomaly=None)
            if e['stage']!='formal':
                info.update(next='核验独立进程的整波轨迹，余下波次按可用显存动态分配',eta_s=None,eta_beijing=None)
            elif latest.get('waiting'):
                info.update(next='已启动的固定 worker 继续计分，等待其他固定设备余量',waiting_workers=latest['waiting'],eta_s=None,eta_beijing=None)
            else:
                info.update(eta_s=e.get('eta_s'),next='已通过迁移自检的设备动态领取完整波次，满 500 波后复核')
                if e.get('eta_s'):info.update(eta_beijing=(datetime.datetime.now(ZoneInfo('Asia/Shanghai'))+datetime.timedelta(seconds=e['eta_s'])).isoformat(timespec='seconds'))
        info['eval_process_active']=active
    log('monitor.jsonl',info);save(OUT/'STATUS.json',info)
    print(bj(),stage,info['step'],info['completed_waves'],info['throughput'],msg,flush=True)
    return info
if __name__=='__main__':
    with (RUN/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None;end=0
        while True:
            try:
                ev=get(LOG/'eval_live.json')
                key=(get(LOG/'stagef.json'),ev.get('case'),ev.get('stage'),ev.get('completed_waves') if ev.get('stage')!='formal' else ev.get('completed_waves',0)//10)
                if key!=last or time.monotonic()>=end:
                    q=pulse();last=key;end=time.monotonic()+q['next_check_seconds']-3
                    if q['stage']=='COMPLETE':break
            except Exception as exc:print(now(),repr(exc),flush=True)
            time.sleep(3)
