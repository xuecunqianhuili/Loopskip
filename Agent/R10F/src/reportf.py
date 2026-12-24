"""Publish the R10F Chinese analysis only after signed, complete independent replay."""
import argparse
import csv
import os
import math
from collections import Counter
from common import OUT,read,digest,save,R08

R09=R08.parent/'R09'
MODELS=('F3','F5','C3','C5')
SEEDS=('42','43')
CASES=[m+'_'+s for m in MODELS for s in SEEDS]
COMPARISONS=['F5-F3','F5-C5','C5-C3','F5-C3','F3-C3']


def table(fields, rows):
    def line(values):
        assert len(values)==len(fields)
        return '| '+' | '.join(str(v).replace('|','\\|') for v in values)+' |'
    return '\n'.join([line(fields),line(['---']*len(fields))]+[line(values) for values in rows])


def fmt(x,d=2):
    return 'NA' if x=='NA' else f'{float(x):.{d}f}'


def minutes(seconds):
    return fmt(float(seconds)/60,1)


def delta(r):
    return f"{int(r['net']):+d}"


def interval(r):
    return f"[{fmt(r['ci95_lo_pp'])}, {fmt(r['ci95_hi_pp'])}]"


def measures(r):
    return [r['W']+'/'+r['L'],delta(r),fmt(r['delta_pp']),f"{float(r['mcnemar_p']):.6g}",interval(r)]


def cost(r,name):
    return ' / '.join(fmt(r[name+'_'+s+'_ms']) for s in ('mean','p50','p95'))


def mdname(x):
    return x.replace('-','−')


def report(root,pending,v,eng):
    def rows(name):
        with (root/'results'/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))
    def lookup(name,cols):
        return {tuple(r[k] for k in cols):r for r in rows(name)}
    scores={r['case']:r for r in rows('summary')}
    times={r['case']:r for r in rows('latency')}
    paired=lookup('paired',['noise_seed','comparison','scope'])
    noise={r['model']:r for r in rows('noise_stability') if r['scope']=='all'}
    flips={r['comparison']:r for r in rows('flip_comparison') if r['scope']=='all'}
    inter={r['noise_seed']:r for r in rows('interaction') if r['scope']=='all'}
    assert set(scores)==set(times)==set(CASES)
    def pair(seed,c,scope='all'):
        return paired[seed,c,scope]
    def signed(c,scope='all'):
        return ' / '.join(delta(pair(s,c,scope)) for s in SEEDS)
    def strict(c):
        return all(int(pair(s,c)['net'])>0 for s in SEEDS)
    def interpretation(c):
        d=[int(pair(s,c)['net']) for s in SEEDS]
        if min(d)>0:
            return '两次都净胜'
        if max(d)<0:
            return '两次都净负'
        if d==[0,0]:
            return '两次均持平'
        return '未在两次噪声下均净胜'
    recommend=strict('F5-F3') and strict('F5-C3')
    decision='将 F5 列为替换 C3 的候选' if recommend else '保留 C3 作参照'
    primary=pair('42','F5-F3')
    sig='达到' if float(primary['mcnemar_p'])<.05 else '未达到'
    b1label='B1 待测' if pending else ('B1 同卡独占实测' if v['exclusive_b1'] else 'B1 同卡共享实测，独占精测待补')
    lines=['# LooSkip R10F｜F 路径追加两轮后的闭环收益与噪声敏感性']
    put=lines.append
    if pending:
        put('**首版报告**　训练、部署、完整闭环及独立复算已完成。B1 单请求计时待补。')
    put(f"**{decision}。** F5−F3 在动作噪声 42 / 43 下净胜 {signed('F5-F3')} 局，{interpretation('F5-F3')}。"
        f"唯一主检验为噪声 42 的双侧精确 McNemar，p = {float(primary['mcnemar_p']):.6g}，{sig} 0.05 显著性阈值。"
        f"同预算 F5−C5 净胜 {signed('F5-C5')} 局，F5−C3 净胜 {signed('F5-C3')} 局。")
    put('每行覆盖 2,000 局，Long 占 500 局。规划列为每局累计请求等待与推理的均值，整局列为稳定完成至本槽终止的均值。整轮列含中断。'+b1label+'，各模型的 B1 数值来自单独计时，噪声固定为 42。')
    score_table=[]
    for case in CASES:
        r,t=scores[case],times[case]
        score_table.append([case.replace('_',' · '),'复用' if v['reused'][case] else '实测',
            f"{r['successes']} ({fmt(r['success_pct'])}%)",r['Long'],r['gap_1950']+' / '+r['gap_1970'],
            fmt(t['planning_mean_s']),fmt(t['episode_mean_s']),fmt(t['B1_total_mean_ms']),minutes(t['full_elapsed_s'])])
    put(table(['策略 · 噪声','来源','成功数','Long','距 1950 / 1970','规划 s','整局 s','B1 均值 ms','整轮 min'],score_table))
    timed=[c for c in ('F5_42','C5_42','C5_43','F5_43') if not v['reused'][c]]
    assert len(timed)==4
    ontime=sum(float(times[c]['full_elapsed_s'])<=3600 for c in timed)
    put(f"**评测用时**　四组 F5 和 C5 中，{ontime} 组在 60 分钟内跑完 2,000 局。按计分阶段整轮墙钟判断，含中断。训练、入场前等待、自检和 B1 单列。")
    if v['transport']['dynamic_sha256']:
        moved=sum(d['migrated'] for d in v['transport']['formal'].values())
        put(f"**调度变更**　计分中有 {moved} 波在通过数值一致性复测后换卡执行。各组并发和负载可能不同，延迟比较需结合[实际设备分布](results/wave_devices.csv)。")
    put(table(['比较','噪声','W/L','净胜','百分点','精确 p','95% 区间（百分点）'],
               [[mdname(c),s,*measures(pair(s,c))] for c in COMPARISONS for s in SEEDS]))
    put(table(['策略','两次均成功','仅 42 成功','仅 43 成功','两次均败','分数绝对差','翻转','翻转率 %'],
        [[m,*[noise[m][k] for k in ('both_success','only_42','only_43','both_failure','abs_score_gap','flips')],
          fmt(noise[m]['flip_pct'])] for m in MODELS]))
    put(f"F 延长段耗时 {minutes(eng['wall_s'])} 分钟，使用 {fmt(eng['gpu_hours'])} GPU 卡时。"
        f"R10 的 C 延长段历史用时 {minutes(eng['c5_wall_s'])} 分钟，使用 {fmt(eng['c5_gpu_hours'])} GPU 卡时。"
        "C5 直接提取历史第 5 轮 EMA，本轮只续训 F。")
    put('[逐任务耗时](results/per_task_time.csv) · [历史耗时](results/historical_per_task_time.csv) · [双成功配对耗时](results/paired_time.csv) · [逐任务胜负](results/per_task.csv) · [逐初态索引](results/index.csv) · [全部延迟](results/latency.csv)')
    if v['missing_reference_episode_times']:
        put('以下复用组缺少精确的单槽起止时间，整局秒数记为 NA，仍可从逐请求记录计算规划耗时。'+
            '、'.join(v['missing_reference_episode_times'])+'。历史整局旧字段包含环境重置，未用于本次单局对比。')
    flag=' --pending-b1' if pending else ''
    put('复核当前版本可执行以下命令。')
    put('~~~bash\ncd '+str(root)+'\nsource env.sh\n'+'\n'.join(f'"$TRAIN" src/{script}.py{flag}' for script in ('statsf','verifyf','reportf'))+'\n~~~')
    put('## 续训效果与去留判据')
    put('动作噪声顺序均为 42、43。净胜定义为仅前者成功的局数 W 减去仅后者成功的局数 L，差距定义为目标减去实得局数。')
    put(f"**自身提升。** F5−F3 {interpretation('F5-F3')}，前三套件净胜 {signed('F5-F3','first_three')}，"
        f"Long 净胜 {signed('F5-F3','Long')}。"+
        ('本次续训在两种初噪声下方向一致，均有提高。' if strict('F5-F3') else '本次续训未满足两种初噪声下均严格提高的条件。'))
    put(f"**同预算比较。** F5 相对 C5 {interpretation('F5-C5')}。C5−C3 自身变化为 {signed('C5-C3')} 局。"
        "下表在同一初态上计算 D = (F5−F3)−(C5−C3)，以共同重抽样控制四模型之间的配对关系。D 的取值可为 −2 到 2，未对它使用二元 McNemar。")
    put(table(['噪声','F 变化','C 变化','D 总和','均值（百分点）','95% 区间（百分点）'],
        [[s,delta(pair(s,'F5-F3')),delta(pair(s,'C5-C3')),delta(inter[s]),fmt(inter[s]['delta_pp']),interval(inter[s])] for s in SEEDS]))
    for s in SEEDS:
        f,c,d=[int(r['net']) for r in (pair(s,'F5-F3'),pair(s,'C5-C3'),inter[s])]
        assert f-c==d
        reason=[]
        if c<0:
            reason.append(f"C 下降 {-c} 局，给相对变化贡献了 +{-c} 局")
        elif c>0:
            reason.append(f"C 提高 {c} 局，相对变化中需扣除这 {c} 局")
        else:
            reason.append('C 总分持平，D 等于 F 的自身净变化')
        if d>0 and f<=0:
            reason.append('D 虽为正，只能说明 F 的相对变化较好，F 自身没有提高')
        elif f>0:
            reason.append(f'F 自身提高 {f} 局')
        else:
            reason.append(f'F 自身变化为 {f} 局')
        put(f"噪声 {s} 下，"+'，'.join(reason)+'。')
    put(f"**替换判断。** {decision}。只有 F5 在两种噪声下均严格净胜 F3 和 C3 才进入替换候选。"
        f"F5 相对 C3 的 Long 净胜为 {signed('F5-C3','Long')}，两种噪声均成功的初态变化 "
        f"{int(flips['F5-C3']['dual_success_net']):+d} 个。对 F3 的对应变化为 {signed('F5-F3','Long')} 和 "
        f"{int(flips['F5-F3']['dual_success_net']):+d} 个。")
    for threshold in (1950,1970):
        reached=[s for s in SEEDS if int(scores['F5_'+s]['successes'])>=threshold]
        put(f"**绝对目标 {threshold:,}/2,000。** F5 "+('两种噪声均达标' if len(reached)==2 else ('仅噪声 '+reached[0]+' 达标' if reached else '两种噪声均未达标'))+'。')
    put('## 套件及逐任务变化')
    scopes=['first_three','Spatial','Object','Goal','Long','Long_2_4_6_8']
    put(table(['比较','噪声','前三合计','Spatial','Object','Goal','Long','Long 2/4/6/8'],
              [[mdname(c),s,*[delta(pair(s,c,sc)) for sc in scopes]] for c in COMPARISONS for s in SEEDS]))
    tasks=rows('per_task')
    highlights=[]
    for s in SEEDS:
        subset=[r for r in tasks if r['noise_seed']==s and r['comparison']=='F5-F3']
        for label,fn in [('最高净变化',max),('最低净变化',min)]:
            value=fn(int(r['net']) for r in subset)
            tied=[r for r in subset if int(r['net'])==value]
            highlights.append([s,label,str(value),len(tied),'、'.join(r['suite']+' #'+r['task_id'] for r in tied[:5])])
    put(table(['噪声','F5−F3 任务','净变化','同值任务数','按清单顺序列出前五项'],highlights))
    put('Long 任务从 0 编号。任务子集包含 2、4、6、8 共 200 局。前百步统计取连续实发命令的前六维差分平方均值。每第 8 步切入下一块时计为重规划边界，其余计入块内。夹爪按离散命令变化计数，先算每局再等权平均。')
    put(table(['策略与噪声','不足百步局数','边界均方','块内均方','夹爪平均翻转次数'],
              [[c,scores[c]['long_short'],*[fmt(scores[c]['long_'+k],7) for k in ('boundary_mse','inside_mse','switches')]] for c in CASES]))
    put('[分层精确检验](results/paired.csv) · [交互差](results/interaction.csv) · [Long 逐局诊断](results/long_first100.csv) · [绝对分数](results/summary.csv)')
    put('## 初噪声敏感性')
    put('翻转表示同一初态在两种噪声下的成功标志不同。此表的 W 与 L 分别表示仅 F5 翻转、仅对照翻转的初态数。翻转率差为负意味着 F5 变动较少，需同时核对两次均成功的数量，排除两次均失败也显得稳定的情形。')
    put(table(['比较','仅一方翻转 W/L','翻转净差','百分点','精确 p','95% 区间（百分点）','双成功净差'],
               [[mdname(c),*measures(r),r['dual_success_net']] for c,r in flips.items()]))
    transitions=rows('transition')
    labels=['X_only','Y_only','both_success','both_failure']
    for cmp in ('F5-F3','F5-C5'):
        x,y=cmp.split('-')
        outcomes=['仅 '+x+' 成功','仅 '+y+' 成功','双成','双败']
        counts={(r['state_42'],r['state_43']):int(r['n']) for r in transitions if r['scope']=='all' and r['comparison']==cmp}
        kinds=Counter()
        for r in transitions:
            if r['scope']=='all' and r['comparison']==cmp:
                kinds[r['transition']]+=int(r['n'])
        put('### '+mdname(cmp)+' 胜负转移')
        put(table(['行 42，列 43',*outcomes],[[label,*[counts[a,b] for b in labels]] for label,a in zip(outcomes,labels)]))
        put(f"同向 {kinds['same_direction']}，反转 {kinds['reversed']}，变平 {kinds['flattened']}，新增分歧 {kinds['new_disagreement']}，两次都无分歧 {kinds['tied_both_seeds']}。")
    put('[噪声四格](results/noise_stability.csv) · [翻转检验](results/flip_comparison.csv) · [分套件转移](results/transition.csv)')
    put('## 执行成本')
    duration=read(root/'checks/durations.json')
    assert duration['status']=='PASS' and v['durations_sha256']==digest(root/'checks/durations.json')
    for key in ('resource_wait_s','train_interruption_s','eval_interruption_s','g3_s','train_wall_s','train_execute_s'):
        assert math.isfinite(duration[key]) and duration[key]>=0,key
    put(table(['资源等待 min','G3 min','训练墙钟 min','训练执行 min','训练中断 min','评测中断 min'],
              [[minutes(duration[key]) for key in ('resource_wait_s','g3_s','train_wall_s','train_execute_s',
                                                      'train_interruption_s','eval_interruption_s')]]))
    put('训练墙钟覆盖 TRAIN 命令首次启动至最后结束，执行时间合计各次实际运行。资源等待按 WAIT 阶段统计，扣除与运行中的训练、部署、评测、自检或 B1 重叠的时段。中断可能与资源等待重叠，各列不直接相加。详见[分段耗时](checks/durations.json)。')
    put(table(['阶段','各次用时之和 min','合并同时运行的区间后 min'],[
        ['跨卡复测',minutes(duration['transfer_attempt_s']),minutes(duration['transfer_s'])],
        ['G4 重复自检',minutes(duration['g4_s']),minutes(duration['g4_union_s'])],
        ['本轮正式计分',minutes(duration['formal_execution_s']),minutes(duration['formal_union_s'])]]))
    put(f"三类评测进程实际占用的墙钟合计 {minutes(duration['eval_active_union_s'])} 分钟，重叠部分只计算一次。"
        f"跨卡复测与自检或计分并行 {minutes(duration['transfer_overlap_s'])} 分钟，其中与计分并行 {minutes(duration['transfer_overlap_formal_s'])} 分钟。"
        "执行时间按管理进程记录的起止区间统计，含模型加载、轮询及退出开销。"
        "单个管理进程内的多个工作进程共享该区间。每组的 60 分钟判据始终使用该组正式计分的整轮墙钟。")
    if any(x['estimated'] for x in duration['attempts'].values()):
        put('个别管理进程异常离开，执行时间按最后一条持久记录估算。可在分段耗时文件中按 estimated 字段定位。')
    if v['infrastructure_failures']:
        put('### 基础设施故障与恢复')
        failed=[]
        for x in v['infrastructure_failures']:
            stage={'repeatA':'G4 首遍','repeatB':'G4 复测','formal':'正式计分'}[x['stage']]
            result={'recovered':'重新执行','already_committed':'保留已提交结果','outside_wave':'未涉及运行中的波次'}[x['resolution']]
            if 'accepted_gpu' in x:
                result+=f" · GPU {x['accepted_gpu']}"
            failure_link=x['log'] or x['receipt']
            cause=x['cause'].replace('CUDA OOM','显存不足').replace('infrastructure','基础设施异常')
            failed.append([x['case'],stage,x['wave'],x['failed_gpu'],f"[{cause}]({failure_link})",
                           x['discarded_batches'],result])
        put(table(['组','阶段','波次','异常卡','原因及日志','未计入的已派发批数','最终提交'],failed))
        put('故障尝试的时间计入实际运行耗时。原波次、槽位及初态保持不变，每波只采用原子提交的完整记录。'
            '未提交的动作批次不进入得分、请求数和时延统计。自检全部排除在正式计分之外。'
            '独立核验保留故障与最终提交的进程、日志和哈希，见[恢复明细](checks/stats_validation.json)。')
    move=v['transport']
    if move['dynamic_sha256']:
        devices='、'.join(map(str,move['transfer_gpus']))
        put('### 按完整波次调度物理卡')
        put(f"依据[用户调度补充](plans/dynamic_request.md)，保留变更前的 {move['prior_repeat_files']} 个自检波及其 SHA256。"
            f"此后自检共 {move['repeat_dynamic']} 波使用动态调度，其中 {move['repeat_migrated']} 波的实际物理卡与原分配不同。"
            "500 波清单中的 GPU 和 worker 字段保留为逻辑编号，原始 B4 组合、槽位、动作噪声与环境种子保持不变。")
        put(f"物理卡 {devices} 在接收动态任务前各自复跑 F3 噪声 42 的第 0、62 波。"
            "逐槽核对稳定后状态、首帧、每次请求的画面、预测和实发命令、实际调用链、步数及终止结果，要求与迁移前的首遍自检完全一致。"
            "这些复测不计入正式局数。每波实际 GPU、UUID、EGL、PCI 和工作进程标识见[设备映射表](results/wave_devices.csv)。")
        put(table(['组','动态调度波数','与原分配不同的波数','实际物理卡','worker 标识'],
            [[c,r['dynamic'],r['migrated'],'、'.join(map(str,r['physical_gpus'])),'、'.join(r['workers'])] for c,r in move['formal'].items()]))
        put('同一物理卡可以运行多个常驻进程，带小数点的 worker 标识表示卡号和该卡上的进程序号。各组实际设备并发与负载可能不同，闭环时延差异包含调度因素。详见[调度签名](plans/dynamic.json)及[执行记录](review/start.md)。')
    else:
        put('显存紧张期间，自检按各自的原物理设备分批启动。保持每波槽位、worker、B4 同步和八卡覆盖。详见[执行记录](review/start.md)。')
    if duration.get('staggered') and not move['dynamic_sha256']:
        put('部分计分组的 8 个原 worker 按各卡容量先后入场。每张卡只执行预分配的波次。同一执行段内并行时间只计一次，净时长取管理进程记录的连续运行段，含加载、5 秒轮询和退出开销。两段之间没有运行进程的时间计入整轮墙钟。')
    put('### 同步 B4')
    put('批次按波次和规划序号去重。每个真实请求从客户端发起到动作可用，包含等待时间。已退出的槽仅作静态占位。整轮墙钟按最早启动至最后完成计，净执行为各次实际运行用时之和。两者差额包括启动间隙及中断，历史组列原运行的时间。')
    put(table(['组','B4 批均值 / p50 / p95 ms','请求均值 / p50 / p95 ms','占位 %','平均规划次数','峰值 GiB','净执行 min','整轮 min','局/小时（净 / 整轮）'],
              [[c,cost(r,'batch'),cost(r,'request'),fmt(float(r['padding_fraction'])*100),fmt(r['mean_requests']),fmt(r['peak_GiB']),
                minutes(r['wall_s']),minutes(r['full_elapsed_s']),fmt(r['episodes_per_hour'],1)+' / '+fmt(r['full_episodes_per_hour'],1)] for c,r in times.items()]))
    put('按[评测计时补充说明](plans/timing_clarification.json)，60 分钟目标仅适用于每次新跑的 500 波计分。历史复用组只计本轮 G4，原始耗时保留在上表。以下判断依据未取整的秒数。')
    elapsed=[]
    for c,x in v['time_s'].items():
        reused=v['reused'][c]
        t=x['formal_elapsed_new_s']
        net_s=x['formal_new_s']
        if not reused:
            assert math.isclose(t,float(times[c]['full_elapsed_s']),rel_tol=1e-7)
        elapsed.append([c,minutes(x['selfcheck_execution_s']),*(['复用','—','—','—'] if reused else
            [minutes(net_s),minutes(max(0.,t-net_s)),minutes(t),'达标' if t<=3600 else '超时'])])
    put(table(['组','本轮 G4 min','计分净执行 min','计分中断 min','计分整轮 min','≤60 分钟'],elapsed))
    gate=sum(x['selfcheck_execution_s'] for x in v['time_s'].values())
    net=sum(x['formal_new_s'] for x in v['time_s'].values())
    full=sum(x['formal_elapsed_new_s'] for x in v['time_s'].values())
    assert math.isclose(gate,duration['g4_s'],abs_tol=1.e-5)
    assert math.isclose(net,duration['formal_execution_s'],abs_tol=1.e-5)
    assert math.isclose(full,duration['formal_full_s'],abs_tol=1.e-5)
    put(f"本轮各组 G4 自检用时合计 {minutes(gate)} 分钟。新增计分共 {v['new_episodes']:,} 局，净执行 {minutes(net)} 分钟，各组墙钟相加 {minutes(full)} 分钟。计分前候卡和组间排队不计入整轮。首个计分进程启动后，恢复前等待计入整轮。")
    put('每个任务用同一组 50 个官方初态。整局耗时从 30 步空动作结束后首次规划前计到该槽成功或到限，含仿真、同步等待及规划，排除随后占位。每局规划秒数累加真实请求时长。平均单请求耗时按实际请求数加权。双成功配对耗时只取同一初态两侧都成功的记录，按前者减后者报告。无成功样本或缺少时间戳时记 NA。')
    put('### '+b1label)
    if not pending:
        b1=read(root/'results/b1.json')
        put(f"GPU {b1['gpu']}，物理 UUID 为 {b1['uuid']}。每个模型预热 20 次，再按 F3、C3、C3、F3 和 F5、C5、C5、F5 的顺序各循环 5 次，每块 10 次，每个模型 100 次同步计时。各模型按相同顺序轮用 4 组输入。以下延迟按均值 / p50 / p95 展示，单位 ms。")
        put(table(['策略','预处理','VAE','视觉','动作','后处理','模型','端到端'],[
            [m,*[cost(times[m+'_42'],'B1_'+k) for k in ('preprocess','vae','vision','action','postprocess','model','total')]] for m in MODELS]))
        samples=b1['occupancy_samples']
        gpu_values=[float(o['gpu_util']) for o in samples if str(o['gpu_util']).replace('.','',1).isdigit()]
        gpu_range=(f'{min(gpu_values):g}% 至 {max(gpu_values):g}%' if gpu_values else 'NA')
        put(f"共采集 {len(samples)} 次负载，GPU 利用率 {gpu_range}，"
            f"SM 时钟取值 {'、'.join(sorted(set(str(o['sm_MHz']) for o in samples)))} MHz，"
            f"主机一分钟平均负载 {min(o['loadavg'][0] for o in samples):.2f} 至 {max(o['loadavg'][0] for o in samples):.2f}，"
            f"进程非自愿切换增加 {samples[-1]['involuntary_switches']-samples[0]['involuntary_switches']} 次。"
            '端到端、预处理、模型、后处理按同步墙钟计时。VAE、视觉与动作分段取 CUDA 事件，分段和不要求等于墙钟。原始样本见 [B1](results/b1.json)。')
        hist=read(R09/'results/b1.json')
        def p95(m):
            a=sorted(hist['models'][m]['total_ms'])
            pos=(len(a)-1)*.95
            lo=math.floor(pos)
            return a[lo]+(a[lo+1]-a[lo])*(pos-lo)
        f,c=(float(times[m+'_42']['B1_total_p95_ms']) for m in ('F3','C3'))
        difference=abs(f-c)-abs(p95('F')-p95('C'))
        direction='缩小' if difference<0 else '扩大' if difference>0 else '不变'
        put(f"R09 记录中 F3 / C3 端到端 p95 为 {p95('F'):.2f} / {p95('C'):.2f} ms，差 {p95('F')-p95('C'):+.2f} ms。"
            f"本轮重新测得 {f:.2f} / {c:.2f} ms，差 {f-c:+.2f} ms。两模型 p95 的绝对差距{direction}，变化为 {difference:+.2f} ms。"
            '模型均已合并，部署中不含辅助头。单次尾延迟受共享负载、频率和调度影响，无法将差异归因于训练时的预测头。')
    else:
        put('待测项目为四个模型同卡交替计时及历史 p95 差异复核。B4 数据仅按批和真实请求统计。')
    put('## 复现与验收')
    put(f"本轮独立脚本复核 {v['episodes']:,} 条记录、{v['waves']:,} 个完整波次，精确配对 {v['unique_keys']:,} 个唯一初态。"
        f"检查了 {v['actual_dispatches']:,} 条独立批调度记录和 {v['physical_traces_checked']:,} 个本轮计分请求的实际调用链。"
        '每组 G4 使用 8 波 × 4 槽独立冷启动两遍，首遍分为 4 波落盘和重启后 4 波，逐组 64 局次均排除在计分之外。复用历史组只使用通过轨迹一致性核验的数据。历史计分记录未采集逐层调用链。')
    put('固定 H = E = 8，Kv = Ka = 4，N = 5，d = 0.2。每次规划视觉 30 层、动作共 150 层。官方 Min-Max，BF16 autocast 和 FP32 权重，禁用 CUDA Graph，MuJoCo offsamples 为 0。easywam 调用 vla-evaluation-harness，四套件控制步上限依次为 400、400、400、700。环境种子固定 42，每次请求用独立 CPU 生成器按组重置初噪声，单份噪声复制至四槽。')
    put('逐套件、任务、初态双向核对全集，检查稳定状态、双视角首帧、逻辑设备、逻辑 worker、波次及槽号一致，另按设备收据核对每波实际执行位置。固定统计种子 42，每个任务内成对有放回抽取 50 个初态，重复 10,000 次，四个策略共享索引，用第 2.5 和 97.5 百分位给出 95% 区间。精确 McNemar 使用双侧二项概率，无分歧时 p = 1。除噪声 42 全量 F5−F3 外均作辅助分析。')
    put('两次噪声复用相同初态，分别报告，不能合算为 4,000 个独立样本。只有一条 F 续训轨迹和一条历史 C 轨迹，结论限于本次末端固定学习率延长两轮。结果无法确认跨训练种子泛化、过拟合、训练不足或自主选择 K 的能力。')
    put('[实验设计](plans/design.json) · [评测清单](plans/evalf.json) · [统计口径](review/statistics.md) · [独立复核](checks/stats_validation.json) · [工程验收](checks/engineering.json) · [最终验收](checks/final_validation.json) · [完整复现入口](reproduce_commands.sh)')
    put((root/'review/engineering.md').read_text().strip())
    return '\n\n'.join(lines)+'\n'


def publish(root=OUT, pending=False):
    c=root/'checks'
    verified=read(c/'stats_validation.json')
    engineering=read(c/'engineering.json')
    assert verified['status']=='PASS' and verified['pending_b1'] is pending
    assert engineering['status']=='PASS' and engineering['train_step']==10850
    assert float(engineering['wall_s'])>0 and float(engineering['gpu_hours'])>0
    assert verified['episodes']==16000 and verified['unique_keys']==2000
    for name,h in verified['tables'].items():assert digest(root/f'results/{name}.csv')==h, name
    for path,h in verified['provenance'].items():assert digest(root/path)==h,path
    for key,h in verified['episodes_sha256'].items():assert digest(root/f'results/{key}/episodes.jsonl')==h,key
    if not pending:assert digest(root/'results/b1.json')==verified['b1_sha256']
    data=report(root,pending,verified,engineering)
    for r in csv.DictReader((root/'results/summary.csv').read_text().splitlines()):
        source='复用' if verified['reused'][r['case']] else '实测'
        marker=f"| {r['model']} · {r['noise_seed']} | {source} | {r['successes']} ({float(r['success_pct']):.2f}%) | {r['Long']} |"
        assert data.count(marker)==1
    for r in csv.DictReader((root/'results/paired.csv').read_text().splitlines()):
        if r['scope']=='all':
            marker=f"| {mdname(r['comparison'])} | {r['noise_seed']} | {r['W']}/{r['L']} | {delta(r)} |"
            assert data.count(marker)==1
    target=root/'RETURN.md'
    if target.exists() and target.read_text()!=data:
        archived=root/'review'/('RETURN_'+digest(target)+'.md')
        if not archived.exists():os.link(target,archived)
    tmp=root/'runtime'/f'write_report_{os.getpid()}.tmp'
    with tmp.open('w') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,target)
    assert target.read_text()==data
    final=dict(**verified)
    final.update(durations_sha256=digest(c/'durations.json'),status='PENDING_B1' if pending else 'PASS', precise_b1_pending=verified['exclusive_b1'] is not True,
                 engineering_sha256=digest(c/'engineering.json'),engineering_report_sha256=digest(root/'review/engineering.md'),
                 gpu_hours=engineering['gpu_hours'],wall_s=engineering['wall_s'],train_step=10850,c5_wall_s=engineering['c5_wall_s'],c5_gpu_hours=engineering['c5_gpu_hours'],
                 stats_validation_sha256=digest(c/'stats_validation.json'),report_sha256=digest(target))
    final['evaluation_target_s']=3600
    final['evaluation_target_met']={k:t['formal_elapsed_new_s']<=3600 for k,t in verified['time_s'].items() if not verified['reused'][k]}
    if (root/'plans/timing_clarification.json').exists():
        final['timing_clarification_sha256']=digest(root/'plans/timing_clarification.json')
        assert final['timing_clarification_sha256']==(root/'plans/timing_clarification.sha256').read_text().split()[0]
    save(c/'final_validation.json',final)
    print('Published',final['status'],final['report_sha256'])
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    publish(pending=parser.parse_args().pending_b1)
