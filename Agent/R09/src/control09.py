"""R09 resource admission, reproducible gate order and phase transitions. No external process control."""
from monitor09 import *
from lock09 import MAN,check,lock
from devices import env_for
import socket,sys,shlex
P=OUT/'plans'
RESULTS=OUT/'results'
TRAIN=os.environ['TRAIN']
EASY=os.environ['EASY']
STAGE=LOG/'stage.json'
CASES=('B0_42','C_42','F_42','B0_43','C_43','F_43')
def passed(name):return get(C/(name+'.json')).get('status')=='PASS'
def set_stage(stage,**other):
    x=dict(stage=stage,utc=now(),controller=os.getpid(),**other)
    save(STAGE,x)
    log(LOG/'stages.jsonl',x)
    print(now(),stage,other.get('ids',[]),flush=True)
    if stage!='COMPLETE' and get(C/'final_validation.json').get('status') not in ('PASS','PENDING_B1'):
        done=[k for k in CASES if (RESULTS/k/'run.json').is_file()]
        count=sum(4*len(list((OUT/'recordings'/k).glob('wave_*.json'))) for k in CASES)
        gates=[f'G{i}' for i in range(5) if passed(f'G{i}')]
        completed=[arm for arm in ('C','F') if passed('train_'+arm)]
        save(C/'final_validation.json',dict(status='INCOMPLETE',stage=stage,updated=x['utc'],committed=count,
            complete_cases=done,required=12000,passed_gates=gates,trained=completed))
        text=f'''# R09 未来视觉监督与 8/8 固定策略

**实验未完成，尚无可宣告的收益。** 当前阶段 `{stage}`，截至 {x['utc']} 已提交 {count:,}/12,000 局。正式训练已完成 {len(completed)}/2 组，完整门禁已通过 {len(gates)}/5 项，已归档整组评测 {len(done)}/6。

|动作噪声|B0 成功和 Long|C 成功和 Long|F 成功和 Long|F−C W/L/p|F−B0 W/L/p|距 1950 及 1970|
|---|---|---|---|---|---|---|
|42|待复核|待复核|待复核|待配对|待配对|待计算|
|43|待复核|待复核|待复核|待配对|待配对|待计算|

训练卡时和独占 B1 以对应阶段实测为准。当前进度、资源和异常见 [STATUS.json](STATUS.json) 与 [阶段记录](logs/stages.jsonl)。{other.get('reason','')}

已按用户更新后的指令采用 R08 八卡共享方式，以原生显存余量保护其他作业。B1 仍单独使用独占设备。初次共享授权前的未完成标定仅作[排障归档](checks/pre_queue_detection/disposition.json)，未用于选定 λ 或更新参数。

## 已核验

指定 B0 的 SHA256 为 `{BASE_SHA}`。实查原生 8/8、N=5、四轮共享核心和 338 处动作张量别名。C 与 F 共用一份初始快照、固定样本及独立噪声计划，只有 F 允许辅助损失回传至策略。每组指定 6,510 步，训练端按全局有效数量规约，部署仅加载最终合并权重。

277,713 个主窗口全部保留，其中 264,017 个有真实 t+8 目标，另有 11,984 个动作填充窗口和 1,712 个无后续画面的完整动作窗口。数据核验、缓存、训练及评测协议详见 [数据审计](review/data_audit.md)、[模型审计](review/architecture.md)、[评测审计](review/eval_audit.md) 和 [统计说明](review/statistics.md)。CPU 自测不计入正式门禁或闭环局数。

R08 历史 B4 前向包含不同控制步的异步请求，R09 固定每波四槽同步，故六组全部重测。历史分数只作复现诊断，主检验是 seed42 的配对 F−C。两次推理噪声分开汇报。

## 剩余工作与恢复

按 G0–G4、C、F、FP32 合并验证、六组闭环、B1、独立复算依次执行。每分钟复查准入，每 20 分钟更新状态。动作塔训练开启非重入梯度检查点，仅重算动作自注意力中拼接 K/V 和混合注意力的部分。详见 [命令记录](logs/commands.jsonl) 与 [门禁进度](checks/final_validation.json)。当前仍未核实的阶段不得视为通过。

```bash
cd {OUT}
bash reproduce_commands.sh inspect
# 调度进程意外退出后恢复，运行锁防止重复启动
bash reproduce_commands.sh resume
```
'''
        tmp=RUN/'pending_return.tmp'
        tmp.write_text(text)
        tmp.replace(OUT/'RETURN.md')

def wait(label,fixed=None,kind='one',group=None):
    def available(res):
        if label=='B1':return res['exclusive']
        ok=res['eligible']
        if label in ('TRAIN_TOPOLOGY','GRADIENT_GATES') or label.startswith(('TRAIN_','G4_')):
            # 5.58 GiB measured checkpointed B16 plus the R08 margin. Rank 0 alone builds the reference copy.
            return [i for i in res['train_eligible'] if not (i==0 and label=='GRADIENT_GATES' and res['devices'][i]['free_MiB']<18432)]
        return ok
    attempt=0
    while True:
        try:
            x=resources()
            log(LOG/'admission.jsonl',dict(label=label,requested=fixed,**x))
            free=available(x)
            if fixed:ids=fixed if set(fixed)<=set(free) else []
            elif kind in ('train','eval'):ids=list(IDS) if len(free)==8 else []
            else:ids=sorted(free,key=lambda i:-x['devices'][i]['free_MiB'])[:1]
            if ids:return ids
            reason=f'等待 {label}。当前符合余量要求的设备为 {free}，每分钟复查。八卡共享训练，B1 单独等待独占卡。'
        except Exception as e:reason='资源核验失败，等待重查。'+repr(e)
        if attempt%20==0:set_stage('WAITING_'+label,ids=fixed,group=group,reason=reason)
        attempt+=1
        time.sleep(57)
class ResourceChange(Exception):
    pass
def run_checked(proc,label,ids):
    # Shared jobs use the R08 allocator limit. B1 checks all other compute and graphics PIDs internally.
    return proc.wait()
def invoke(label,args,ids=None,group=None,ddp=False):
    ids=ids or []
    check()
    while True:
        if ids:wait(label,ids,group=group)
        env=env_for(ids) if ids else os.environ.copy()
        if args[0]==EASY:env.pop('CUBLAS_WORKSPACE_CONFIG',None)
        if ddp:
            with socket.socket() as a,socket.socket() as b:
                for sock in (a,b):sock.bind(('127.0.0.1',0))
                port=a.getsockname()[1]
                env.update(NCCL_RAS_ADDR=f'127.0.0.1:{b.getsockname()[1]}',NCCL_DEBUG='WARN',NCCL_ALGO='Ring',
                    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
            cmd=[TRAIN,'-m','torch.distributed.run',f'--nproc_per_node={len(ids)}','--master_addr=127.0.0.1',
                 f'--master_port={port}','--max_restarts=0','src/train09.py',*args]
        else:cmd=args
        fname=LOG/f'{label}_{time.time_ns()}.log'
        rec=dict(label=label,program=cmd,cwd=str(OUT),command=shlex.join(cmd),ids=ids,
            env={k:env.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','NCCL_RAS_ADDR','MUJOCO_EGL_DEVICE_ID']},
            output=str(fname),started=now(),manifest=digest(MAN))
        tic=time.monotonic()
        with fname.open('xb') as f:
            proc=subprocess.Popen(cmd,env=env,start_new_session=True,stdout=f,stderr=subprocess.STDOUT,pass_fds=(ctl.fileno(),))
            rec.update(pid=proc.pid,pgid=proc.pid)
            log(LOG/'commands.jsonl',rec)
            set_stage(label,group=group,**rec)
            watch=ids
            if label.startswith('EVAL_'):
                watch=[z['gpu'] for z in read(P/'waves.json')['protocol']['topology']]
            if label=='B1':watch=[int(cmd[-1])]
            rc=run_checked(proc,label,watch)
        log(LOG/'execution.jsonl',dict(**rec,rc=rc,ended=now(),elapsed=time.monotonic()-tic))
        failure=fname.read_text(errors='replace')[-32000:] if rc else ''
        if rc==75 or (rc and 'devices.py' in failure and 'assert free > 6 * 2**30' in failure) or (rc and any(token in failure for token in ('CUDA out of memory','OutOfMemoryError','insufficient memory'))):
            set_stage('WAITING_'+label,group=group,reason='资源余量变化，保留已提交进度和错误日志。')
            time.sleep(60)
            raise ResourceChange(label)
        if rc:raise RuntimeError(f'{label} exited {rc} see {fname}')
        break
def require_gate(name):
    if not passed(name):raise RuntimeError('No evidence '+name)
def report(pending):
    for stage in ('engineering','stats','verify','report'):
        args=[TRAIN,'src/'+stage+'09.py']
        if pending and stage!='engineering':args+=['--pending-b1']
        invoke('REVIEW_'+stage,args)
    assert read(C/'final_validation.json')['status']==('PENDING_B1' if pending else 'PASS')
def main():
    if passed('final_validation'):
        report(False);set_stage('COMPLETE');return
    set_stage('VERIFY_ASSETS')
    cfg=check()
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    for name in ('inputs','windows','future_cpu','initial','eval_cpu','stats_cpu_test'):
        assert (C/(name+'.json')).exists()
    cpu=read(C/'future_cpu.json')
    if any(not (OUT/'cache'/k).exists() or digest(OUT/'cache'/k)!=v for k,v in cpu['signed']['output'].items()):
        invoke('REBUILD_CACHE',[TRAIN,'src/future09.py','prepare'])
        check()
    if not passed('G0'):
        if not passed('future_reencode'):
            solo=wait('G0_VAE')
            invoke('G0_VAE',[TRAIN,'src/future09.py','reencode'],solo)
        require_gate('future_reencode')
        assert cpu['signature']==read(C/'future_reencode.json')['signature']
        save(C/'G0.json',dict(status='PASS',base=BASE_SHA,code=cfg['code_signature'],signature=cpu['signature'],
            sha256={k:digest(C/(k+'.json')) for k in ('initial','windows','alignment','future_cpu','future_reencode','source_audit')}))
    if passed('G0'):
        ev=read(C/'G0.json')
        assert ev['code']==cfg['code_signature'] and ev['signature']==cpu['signature']
        assert all(digest(C/(k+'.json'))==h for k,h in ev['sha256'].items())
    if not passed('G1_deploy'):
        invoke('G1_DEPLOY',[EASY,'src/deploy09.py','step0'],wait('G1_DEPLOY'))
    require_gate('G1_deploy')
    if not cfg['train_gpus']:
        cfg=lock(wait('TRAIN_TOPOLOGY',kind='train'))
    ids=cfg['train_gpus']
    if not all(passed(k) for k in ('G1_train','G2','G3','calibration')):
        for i in ids:
            if not (C/f'health_{i}.json').exists():invoke(f'HEALTH_{i}',[EASY,'src/devices.py','probe'],[i])
            health=read(C/f'health_{i}.json')
            assert health['cuda_uuid']==health['gl_uuid']==MAP[i]['visible'] and health['bf16']
        invoke('GRADIENT_GATES',['gates'],ids,ddp=True)
    for name in ('G1_train','G1_deploy','G2','G3','calibration'):require_gate(name)
    save(C/'G1.json',dict(status='PASS',train=read(C/'G1_train.json'),deploy=read(C/'G1_deploy.json')))
    if not passed('G4'):
        root=C/f'restart_{time.time_ns()}'
        for arm in ('C','F'):
            for mode in ('continuous','half','reload'):
                invoke(f'G4_{arm}_{mode}',[mode,arm,str(root)],ids,ddp=True)
                if mode=='half':invoke(f'G4_{arm}_interrupt',[TRAIN,'src/restart09.py','interrupt',str(root/arm/'split')])
        invoke('G4_VERIFY',[TRAIN,'src/restart09.py','verify',str(root)])
    for n in range(5):require_gate(f'G{n}')
    for arm in ('C','F'):
        check()
        if not passed('train_'+arm):
            assert digest(BASE)==BASE_SHA
            invoke('TRAIN_'+arm,['formal',arm,str(OUT)],ids,arm,ddp=True)
        require_gate('train_'+arm)
        assert read(C/f'train_{arm}.json')['step']==STEPS
    for arm in ('C','F'):
        if not passed('merge_'+arm):
            invoke('EXPORT_'+arm,[TRAIN,'src/deploy09.py','export',arm])
            gpu=wait('MERGE_'+arm)
            for op in ('canonical','clean'):
                invoke(op+'_'+arm,[EASY,'src/deploy09.py',op,arm],gpu)
        require_gate('merge_'+arm)
    if not (P/'waves.json').exists():
        eval_ids=wait('EVAL_TOPOLOGY',kind='eval')
        invoke('PLAN',[EASY,'src/eval09.py','plan','--gpus',','.join(map(str,eval_ids))])
    for case in CASES:
        if not (RESULTS/case/'run.json').exists():
            invoke('EVAL_'+case,[EASY,'src/eval09.py','matrix','--case',case])
        assert read(RESULTS/case/'run.json')['episodes']==2000
    if not (RESULTS/'b1.json').exists():
        if get(C/'final_validation.json').get('status')!='PENDING_B1':report(True)
        g=wait('B1')
        invoke('B1',[EASY,'src/eval09.py','b1','--gpus',str(g[0])])
    report(False)
    set_stage('COMPLETE')

if __name__=='__main__':
    ctl=(RUN/'execution.lock').open('a')
    fcntl.flock(ctl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        while True:
            try:
                main()
                break
            except ResourceChange:
                continue
    except BaseException as e:
        traceback.print_exc()
        set_stage('BLOCKED',error=repr(e),reason='执行受阻，已保存证据。'+repr(e))
        raise
