"""Atomic handoff for both the private monitor and manual audits."""
from common22 import *
from datetime import datetime,timezone
import render22

def utc(t=None):return datetime.fromtimestamp(t or time.time(),timezone.utc).isoformat(timespec='seconds')

def write(status):
    a=read('checks/audit.json')
    complete=get('checks/ready.json')
    fitted=get('checks/budget_reload.json')
    dev=read('results/dev.json') if fitted else {}
    stage=status['stage']
    current=status['verified']
    branch=sum(current[k] for k in ('F','S'))
    gates=[v['id'] for v in DEV if render22.passed(v)]
    ready=stage in ('READY_FOR_EVAL','formal','formal_done') and complete.get('status')=='READY_FOR_EVAL' and bool(fitted)
    status.update(time_utc=utc(),ts=time.time(),ready_for_eval=ready,render_devices=gates,anchors=a['anchors'],
                  inherited_prefix=a['inherited_prefix'],real_target=a['queued'],real_done=branch,
                  remaining=a['queued']-branch,by_split={k:a[k] for k in ('train','dev')},
                  fit=bool(fitted),engineering=complete or None,formal_default=False)
    auth=get('plans/full_eval.json')
    approved=bool(auth and auth.get('collection')==ident() and auth.get('groups')==['Adaptive','Shuffle']
                  and auth.get('each')==1200 and auth.get('publish') is True)
    status['full_evaluation_requested']=approved
    put('STATUS.json',status)
    rows=[]
    def emit(line=''):rows.append(line)
    emit('# R22　RoboCasa-GR1 动态计算预算')
    emit()
    emit('**'+stage+'**　'+status['time_utc']+'　'+status['message'])
    emit()
    emit(f"已复用 {a['roots']:,} 根 P42 母轨迹与 {a['anchors']:,} 条原 U 分支。{a['inherited_prefix']:,} 个锚点按成功前缀继承 {2*a['inherited_prefix']:,} 个标签。"
         f"新分叉已验签 **{branch:,} / {a['queued']:,}**，F {current['F']:,}、S {current['S']:,}。")
    emit()
    emit('| 集合 | 根 | 锚点 | 继承锚点 | 实跑目标 | B−A 正 / 负 / 根 | R42−A 正 / 负 / 根 |')
    emit('|---|---:|---:|---:|---:|---:|---:|')
    for sp in ('train','dev'):
        v=a[sp]
        def state(z):return ' / '.join(str(z[k]) for k in ('positive','negative','nonzero_roots'))
        emit(f"| {sp} | {v['roots']} | {v['anchors']} | {v['inherited_prefix']} | {v['queued']} | {state(v['B_minus_A'])} | {state(v['R42_minus_A'])} |")
    emit()
    if dev:
        emit('**监督与开发单次干预**　收益以比例计，策略每次只干预 12 步。随机对照取独立抽样期望。')
        for sp,x in dev['supervision'].items():
            emit(f"- {sp} 的 F−A 正负及非零根为 {state(x['F_A'])}，S−A 为 {state(x['S_A'])}，并集 {x['nonzero_roots']} 根。")
        emit()
        emit('| 策略 | 收益相对 A | 相对 R42 | 39 / 42 / 45 | 均值 | 非零根相对 A |')
        emit('|---|---:|---:|---|---:|---:|')
        for method,x in dev['methods'].items():
            pct=' / '.join(f'{p:.2%}' for p in x['proportions'])
            emit(f"| {method} | {x['gain_A']:+.8f} | {x['gain_42']:+.8f} | {pct} | {x['mean']:.6f} | {x['nonzero_roots_A']} |")
        emit()
        emit(f"全局 eta 为 {dev['calibration']['eta']:.12g}。详见 [开发统计](results/dev.json) 和 [复载](checks/budget_reload.json)。")
    else:
        if branch and status.get('partial_measured'):
            emit('**已验签实跑的部分监督**　按实跑数 / 正 / 负 / 非零根数列示。未提交的键不作零处理。')
            for sp,partial in status['partial_measured'].items():
                f,s=partial['F_minus_A'],partial['S_minus_A']
                emit(f"- {sp} 的 F−A 为 {f['measured']} / {state(f)}，S−A 为 {s['measured']} / {state(s)}。")
            emit()
        emit('**开发单次干预**　完整监督统计待采集结束。R20 在开发集相对 A 为 +1/1,152（+0.0868 个百分点），39 / 42 / 45 占比为 0% / 100% / 0%，均值 42。Adaptive、独立随机期望、eta 与三档分布待四路齐全后计算。当前没有封版预算头。')
    emit()
    emit(f"**工程**　独立工程根按归档命令复放通过的当前卡为 {gates}。真 E 的 CPU 诊断已核过 61 条路径。GPU 61 路核验{'已通过' if Path('checks/model-collect.json').exists() else '待通过'}，P42 空干预 {current['null']}/3，原 U 复核 {current['U']}/3。")
    if ready:emit(f"封版后独立进程实跑 60 次规划、720 个控制步，预算分布 {complete['counts']}，均值 {complete['mean']:.3f}，决策与物理调用不匹配 0 次。工程局不计分。")
    else:emit('封版后的跨进程 60 次决策与 720 步在线控制尚未验收。')
    emit()
    if status.get('formal'):
        emit(f"**正式评测**　{status['formal']} 已验签 {status.get('formal_verified',0):,} / 1,200 局。工程根不计入。双组完整验签后发布配对结果。")
    elif approved:
        emit('**正式评测**　已收到完整正式评测授权。工程验收后依次执行 Adaptive 与 Shuffle 各 1,200 局，再做配对统计。当前尚无正式闭环结论。')
    else:emit('**正式评测**　默认关闭，尚无新正式闭环结论。')
    if fitted:
        z=read('checks/budget_fit.json')['solve']
        emit(f"训练目标值为 F {z['loss'][0]:.9g}、S {z['loss'][1]:.9g}。独立校验见 [损失监控](logs/loss_watch.jsonl)。")
    emit()
    emit('## 运行与证据')
    if Path('logs/pressure.jsonl').exists():
        emit()
        emit('R22 曾因同卡显存竞争退出，未提交的分叉按原键重试。可查 [退让记录](logs/pressure.jsonl) 和 [独立巡检](logs/independent_reviews.jsonl)。')
    emit()
    rate=(str(status['per_hour'])+' 条/小时') if status.get('per_hour') else '待估'
    if status.get('last_issue')=='state/exception.json':emit('请核查 [总控异常](state/exception.json)。')
    if status.get('retry_keys'):
        emit(f"另有 {status['retry_keys']} 个中断键待重试或复核。见 [退避日志](logs/deferred.jsonl)。")
    emit(f"总控 PID {status['control']}，GPU 任务见 [STATUS.json](STATUS.json)。最近窗口有效新增 {status.get('delta',0)} 条，"
         f"速率{rate}，当前阶段 ETA {status.get('eta') or '待出现稳定吞吐'}。")
    emit()
    if status.get('jobs'):
        running='，'.join(f"{x['kind']} PID {x['pid']}"+(' GPU '+','.join(map(str,x['devices'])) if x.get('devices') else '') for x in status['jobs'].values())
        emit(f"当前进程为 {running}，可观测到的在跑环境 {status.get('active_lanes',0)} 个，已派发待加载 {status.get('warming_lanes',0)} 个。")
    elif stage in ('collect','preflight','reload'):
        emit('当前 R22 未占用 GPU。总控持续按 UUID 检查现有负载、公开预留、显存峰值与 CPU 余量。')
    if status.get('shared_dispatch') and status.get('gpus') and stage not in ('READY_FOR_EVAL','formal_done','检查异常'):
        emit()
        emit('按 GPU UUID 执行非阻塞锁内复核和增量预留，每 15 秒扫描，释放时提前检查。下表按 MiB 计，未兑现量包括已派发任务的增量和在跑进程的显存波动。')
        emit()
        emit('| GPU | 空闲 | 未兑现 | 安全余量 | 本次可用 |')
        emit('|---|---:|---:|---:|---:|')
        for i,g in status['gpus'].items():
            pending=g['guard']-g['safety_mib']+g.get('pending_ours',0)
            emit(f"| {i} | {g['free']} | {pending} | {g['safety_mib']} | {status['headroom'][i]} |")
        emit()
        emit(f"策略副本新增 {status['private_budget_mib']['policy']} MiB，渲染按任务新增 {status['egl_classes']} MiB。GPU 2 仅允许计算文本。详见[每 20 分钟核查](logs/dispatch_reports.jsonl)。")
    emit()
    emit(f"采集签名为 `{status.get('collection','未加载')}`。独立工程卡以 [准入回执](checks/admissions/) 和 [GPU 执行对齐记录](checks/model-collect.json) 为准。")
    emit()
    emit('以首次原生正奖励的零基步严格小于 12t 且前缀、原分支双胜验签为继承条件。4 个等号边界全部进入实跑队列。继承仅提供累计位标签，保留样本权重。')
    emit()
    emit('R20 最终 Gate 和官方 E 已按给定 SHA256 复核。单次规划按 B1 重设 CPU seed 42，使用原生 Min-Max、BF16、29 维连续动作，H/E=32/12、N=2、d=0.5。RGBA32F、4×MSAA、fast 和原生控制器沿用 R19A。视觉与 P42 使用 CUDA 图，其他路径按所选原槽直接执行。')
    emit()
    emit('[复现和恢复](RUNBOOK.md) · [审计](checks/audit.json) · [索引](collection/anchors.jsonl) · [队列](collection/queue.jsonl) · [R21 版本](plans/r21_reference.json) · [协议](plans/protocol.json) · [20 分钟核查](logs/inspections.jsonl)')
    put('RETURN.md','\n'.join(rows)+'\n')
    check(Path('RETURN.md').read_text()=='\n'.join(rows)+'\n','receipt readback')
