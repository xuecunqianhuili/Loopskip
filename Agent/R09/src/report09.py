"""Publish only checked results. The pending-B1 edition is explicitly provisional."""
import argparse
import csv
import os
from pathlib import Path
from common import OUT, SUITES, read, digest, save

SCOPE_NAMES = {'all':'全量','first_three':'前三套件','Spatial':'Spatial','Object':'Object',
               'Goal':'Goal','Long':'Long','Long_2_4_6_8':'Long 2/4/6/8'}
DISPLAY = dict(zip(SUITES,['Spatial','Object','Goal','Long']))
TYPES = ('F_only','C_only','both_success','both_failure')
NAMES = ('仅 F 成功','仅 C 成功','双成','双败')
PAIR = ('F-C','F-B0','C-B0')
ORDER = tuple(f'{m}_{s}' for s in (42,43) for m in ('B0','C','F'))


def table(headers, rows):
    body=['|'+'|'.join(headers)+'|', '|'+'|'.join(['---']*len(headers))+'|']
    for r in rows:
        assert len(r)==len(headers)
        body.append('|'+'|'.join(str(x).replace('|','\\|') for x in r)+'|')
    return '\n'.join(body)


def number(x):
    return f'{float(x):.5g}'


def delta(x):
    return f'{int(x):+d}' if int(x) else '0'


def margin(x):
    x=int(x)
    return '达线' if x==0 else (f'差 {x}' if x>0 else f'超 {-x}')


def wins_p(r):
    return f"{r['W']}/{r['L']}/{number(r['mcnemar_p'])}"


def latency_cell(r,key):
    return f"{float(r[key+'_p50_ms']):.2f} / {float(r[key+'_p95_ms']):.2f}"


def report(root, pending, evidence, engineering):
    def get(name):
        with (root/f'results/{name}.csv').open(newline='') as f:
            return list(csv.DictReader(f))
    s={r['case']:r for r in get('summary')}
    cost={r['case']:r for r in get('latency')}
    paired={(int(r['noise_seed']),r['comparison'],r['scope']):r for r in get('paired')}
    tasks={(int(r['noise_seed']),r['comparison'],r['suite'],int(r['task_id'])):r for r in get('per_task')}
    trans=[r for r in get('transition') if r['scope']=='all']
    def p(seed,pair='F-C',scope='all'):
        return paired[seed,pair,scope]
    def net(seed,pair='F-C',scope='all'):
        return int(p(seed,pair,scope)['net'])
    primary=p(42)
    sig=float(primary['mcnemar_p'])<.05
    headline=('差异达到预设显著性水平' if sig else '差异未达到预设显著性水平')
    low,high=(float(primary[k]) for k in ('ci95_lo_pp','ci95_hi_pp'))
    parts=['# LooSkip R09　未来视觉监督能否提高 8/8 的闭环成功率']
    history=evidence['history']
    if history['mode']=='NEW_BASELINE':
        parts.append(f"**本轮配对基准已重测**　与 R08 的历史 B0 相比，有 {history['changed_episodes']} 局存在轨迹或终止差异。"
                     "全部 2,000 局的初始状态和首帧相同。下表和检验均使用本轮固定同步波次下的新测结果。")
    if pending:
        parts.append('**阶段报告**　六组闭环已复核，独占卡 B1 计时待测。')
    parts.append(f"**主检验**　噪声 42 下 F 相对 C 净变化 {delta(net(42))} 局"
                 f"（{float(primary['delta_pp']):+.2f} 个百分点，95% 区间 [{low:+.2f}, {high:+.2f}]，"
                 f"双侧 p={number(primary['mcnemar_p'])}），{headline}。"
                 f"噪声 43 下净变化 {delta(net(43))} 局。")
    parts.append(table(('噪声','策略','成功 / 2,000','成功率','Long / 500','距 1,950','距 1,970'),
        [(s[k]['noise_seed'],s[k]['model'],f"{int(s[k]['successes']):,}",f"{float(s[k]['success_pct']):.2f}%",
          s[k]['Long'],margin(s[k]['gap_1950']),margin(s[k]['gap_1970'])) for k in ORDER]))
    parts.append(table(('噪声','F−C 的 W/L/p','F−B0 的 W/L/p','F−B0 净变化','Long 的 F−C / F−B0 净变化'),
        [(seed,wins_p(p(seed)),wins_p(p(seed,'F-B0')),delta(net(seed,'F-B0')),
          ' / '.join(delta(net(seed,q,'Long')) for q in ('F-C','F-B0'))) for seed in (42,43)]))
    gh=engineering['gpu_hours']
    b1='待独占卡实测' if pending else '，'.join(
        f"{m} {float(cost[m+'_42']['B1_total_mean_ms']):.2f} ms" for m in ('B0','C','F'))
    parts.append(f"**训练与部署成本**　C {gh['C']:.3f} 卡时，F {gh['F']:.3f} 卡时。B1 平均单请求耗时{b1}。")
    parts.append('## 决策')
    parts.append('**工程完成度**　两次独立训练及六组闭环均已复核。每组 2,000 局，'
                 '共 12,000 局。六组按套件、任务和官方初态严格配对，稳定后完整状态和首帧均相同。'
                 +('B1 仍待测。' if pending else '独占卡计时已完成。'))
    decisions=[]
    for seed in (42,43):
        c,b=net(seed),net(seed,'F-B0')
        if min(c,b)>0:
            reason='F 同时净胜对照和底座'
        elif b>0:
            reason='F 超过底座，但对照至少同样好，不能归因于未来监督'
        elif c>0:
            reason='F 超过对照，但未超过底座，不能认定底座升级'
        else:
            reason='F 对对照和底座均无净胜'
        decisions.append(f'噪声 {seed} 下{reason}。')
    both=all(net(seed,comp)>0 for seed in (42,43) for comp in ('F-C','F-B0'))
    unstable=any((net(42,c)>0)!=(net(43,c)>0) for c in ('F-C','F-B0'))
    if unstable:
        decisions.append('正收益只在其中一种噪声下出现，结论不稳。')
    decisions.append('满足优先扩展的方向条件。' if both else '未满足两种噪声下均净胜 C 和 B0 的扩展条件。')
    if not sig:
        decisions.append('主检验未显著不能证明两组等效。')
    parts.append('**方法收益**　'+''.join(decisions))
    scores=[int(s[f'F_{seed}']['successes']) for seed in (42,43)]
    parts.append('**绝对分数**　F 在噪声 42 和 43 下分别成功 '+ '、'.join(f'{n:,}' for n in scores)
                 +' 局。两种噪声中，'+ '，'.join(f'{sum(n>=th for n in scores)} 种达到 {th:,} 局'
                 for th in (1950,1970))+'。两次评测分别计分。')
    parts.append('## 收益与退化分布')
    for seed in (42,43):
        change='，'.join(f"{name} {delta(net(seed,'F-C',name))}" for name in DISPLAY.values())
        lc,lb=net(seed,'F-C','Long'),net(seed,'F-B0','Long')
        tail='Long 相对'+('、'.join(m for m,n in [('C',lc),('B0',lb)] if n<0))+' 出现退化。' if min(lc,lb)<0 else 'Long 成功数未低于 C 或 B0。'
        parts.append(f"**噪声 {seed}**　F−C 前三套件合计 {delta(net(seed,'F-C','first_three'))} 局。"
                     +change+'。'+tail)
        for comp in ('F-C','F-B0'):
            values=[(int(r['net']),f'{DISPLAY[su]} {t}') for (sd,q,su,t),r in tasks.items() if (sd,q)==(seed,comp)]
            fields=[]
            for title,f,direction in [('最大增加',max,1),('最大退化',min,-1)]:
                val=f(n for n,_ in values)
                if val*direction>0:
                    names=[name for n,name in values if n==val]
                    fields.append(f'{title} {delta(val)} 局（'+'、'.join(names[:6])+
                                 (f' 等 {len(names)} 项' if len(names)>6 else '')+'）')
                else:
                    fields.append('没有净增任务' if direction==1 else '没有净退化任务')
            parts.append(comp.replace('-','−')+' 的逐任务变化中，'+'，'.join(fields)+'。')
    parts.append(table(('噪声','策略','Spatial','Object','Goal','前三合计','Long','Long 2/4/6/8 合计'),
        [[s[k][t] for t in ('noise_seed','model','Spatial','Object','Goal','first_three','Long','Long_2_4_6_8')] for k in ORDER]))
    parts.append('### 预设 Long 任务诊断')
    parts.append(table(('噪声','任务','B0 / 50','C / 50','F / 50','F−C','F−B0','C−B0'),
        [(sd,t,tasks[sd,'F-B0',SUITES[-1],t]['success_Y'],tasks[sd,'F-C',SUITES[-1],t]['success_Y'],
          tasks[sd,'F-C',SUITES[-1],t]['success_X'],*[delta(tasks[sd,q,SUITES[-1],t]['net']) for q in PAIR])
          for sd in (42,43) for t in (2,4,6,8)]))
    parts.append('任务从 0 编号。[逐任务表](results/per_task.csv) 列出全部 40 个任务的指令、成功数、净变化、配对分解、检验和区间。')
    parts.append('### 配对统计')
    parts.append('W 是仅前者成功，L 是仅后者成功。净变化为 W−L。双侧精确 McNemar 检验只使用分歧局，零分歧时 p=1。'
                 '每个任务内按初态成对有放回重抽 50 局，保留固定任务集合和等权，统计种子 42，重复 10,000 次，'
                 '取净成功率差的 2.5% 和 97.5% 分位数。只有噪声 42 的全量 F−C 是主检验，双侧阈值 0.05。'
                 '其余比较用于解释，未作多重检验校正。区间反映这些任务内初态的变化。')
    for seed in (42,43):
        parts.append(f'#### 噪声 {seed}')
        data=[]
        for scope,label in SCOPE_NAMES.items():
            for q in PAIR:
                row=p(seed,q,scope)
                interval='['+', '.join(f'{float(row[k]):+.2f}' for k in ('ci95_lo_pp','ci95_hi_pp'))+']'
                data.append([label,q.replace('-','−'),*[row[k] for k in ('n','both_success','both_failure','W','L','discordant')],
                             delta(row['net']),f"{float(row['delta_pp']):+.2f}",number(row['mcnemar_p']),interval])
        parts.append(table(('范围','比较','对数','双成','双败','W','L','W+L','净胜','百分点','p','95% 区间（百分点）'),data))
    parts.append('### F 相对 C 的跨噪声转移')
    counts={(r['state_42'],r['state_43']):r['n'] for r in trans}
    parts.append(table(('42 ↓ / 43 →',*NAMES),
        [(name,*[counts[source,target] for target in TYPES]) for name,source in zip(NAMES,TYPES)]))
    groups=(('同向','same_direction'),('反转','reversed'),('变平','flattened'),
            ('新增分歧','new_disagreement'),('两次均无分歧','tied_both_seeds'))
    parts.append('，'.join(f"{title} {sum(int(r['n']) for r in trans if r['transition']==tag):,} 局" for title,tag in groups)
                 +'。[转移表](results/transition.csv) 及[逐局索引](results/index.csv) 保留对应官方初态和实发命令哈希。')
    parts.append('### Long 前百步运动')
    parts.append('使用实际执行的前 100 步，较短时取全部实发命令。前六维相邻差值在第 9、17、…、97 步归入重规划边界，'
                 '其余归入块内。先逐局计算均方和夹爪命令切换次数，再对 500 局等权平均。该统计同时受动作幅度和路径影响，无法单独解释成败。')
    parts.append(table(('组','不足百步','边界均方','块内均方','夹爪切换均值'),
        [(k,s[k]['long_short'],*[number(s[k][f]) for f in ('long_boundary_mse','long_inside_mse','long_switches')]) for k in ORDER]))
    parts.append('## 闭环吞吐和部署延迟')
    parts.append('每组墙钟覆盖正式进程各次运行时段，含启动和仿真。等待资源和前置自检分开记录。占位率按所有 B4 槽中填充槽的比例计算。'
                 '每次 B4 批只计一次，实际请求按有效槽分别计时，包含同步等待。')
    parts.append(table(('组','分钟','局/小时','占位率','平均请求/局','B4 批 p50 / p95 ms','请求 p50 / p95 ms','峰值 GiB'),
        [(k,f"{float(cost[k]['wall_s'])/60:.2f}",f"{float(cost[k]['episodes_per_hour']):.2f}",
          f"{float(cost[k]['padding_fraction']):.2%}",f"{float(cost[k]['mean_requests']):.2f}",
          latency_cell(cost[k],'batch'),latency_cell(cost[k],'request'),f"{float(cost[k]['peak_GiB']):.2f}") for k in ORDER]))
    if pending:
        parts.append('B1 单请求延迟待独占卡实测。')
    else:
        raw=read(root/'results/b1.json')
        parts.append(f"在同一独占 GPU {raw['gpu']} 上循环使用相同观测序列，每策略预热 20 次，再同步计时。"
                     '下表为 p50 / p95，单位 ms。端到端与预处理、后处理使用同步墙钟，模型分项用 CUDA 事件，分项和可能与端到端有差异。')
        parts.append(table(('策略','次数','端到端','预处理','VAE','视觉','动作','后处理'),
            [(m,cost[m+'_42']['B1_samples'],*[latency_cell(cost[m+'_42'],'B1_'+x) for x in
              ('total','preprocess','vae','vision','action','postprocess')]) for m in ('B0','C','F')]))
    plan=read(root/'plans/waves.json')['protocol']
    parts.append('## 可复现性与证据')
    parts.append('环境种子固定为 42，独立 CPU 动作噪声生成器在每次规划前按组重置为 42 或 43。'
                 '每次只生成一份 [1,8,7] FP32 噪声并复制到四槽。每组使用相同 500 波、固定 B4、已结束槽静态占位，'
                 '每任务官方初态 0–49。稳定 30 步，控制上限依次 400、400、400、700。'
                 '8 步预测并执行 8 步，原生四轮、N=5、d=0.2，FP32 权重、BF16 autocast，关闭 CUDA Graph，MuJoCo offsamples=0。')
    parts.append('评测协议 SHA256 `'+evidence['protocol_sha256']+'`。拓扑 SHA256 `'+evidence['topology_sha256']+'`。'
                 '每组发布前，固定真实波次跨进程重复运行两遍。确定性检查局数从正式统计中排除。')
    parts.append(table(('工作进程编号','物理 GPU','EGL','PCI','UUID'),
        [[t[k] for k in ('worker','gpu','egl','pci','uuid')] for t in plan['topology']]))
    hist=read(root/'checks/history_42.json')
    assert hist['episodes']==2000
    assert history['mode']==hist['mode'] and hist['status']=='PASS'
    parts.append(f"R08 历史 B0 有 {history['historical_mixed_batches']:,} 批合并了不同控制步的请求，本轮采用固定同步波次。"
                 f"相对历史，有 {hist['assignment_changes']['changed_gpu']} 局换卡，{hist['assignment_changes']['changed_slot']} 局换槽。"
                 '历史仅用于[逐局核验](checks/history_42.json)，本轮所有比较均使用新测 B0。')
    if hist['mode']=='EXACT':
        parts.append('**可比字段一致**　虽然调度协议发生变化，逐局核验的稳定后状态、首帧、全程重规划画面、实发命令、'
                     '控制步数、请求数、终止原因和成功标志均无差异。')
    else:
        d=history['differences']
        trace=history['trajectory_diagnosis']
        parts.append(f"**新基准**　历史成功 1,933 局，本轮 B0 在噪声 42 下成功 {int(s['B0_42']['successes']):,} 局。"
                     "所有稳定后状态和首帧均相同。协议差异经历史合批记录和本轮全量槽位复核确认，本轮跨进程重复波次一致。"
                     "这些证据支持在本轮内部配对，不能证明历史轨迹变化由调度单独引起。")
        parts.append(table(('字段','后续画面','实发命令','步数','请求数','终止原因','成功标志'),
                     [('差异局数',*[d.get(k,0) for k in ('rgb_sha256','action_sha256','steps','requests','terminal','success')])]))
        parts.append(f"各字段计数可能重叠。按首个可观测差异，画面 {trace.get('rgb',0)} 局，命令 {trace.get('command',0)} 局，"
                     f"仅终止信息 {trace.get('terminal_only',0)} 局。"
                     +'分套件差异为'+'、'.join(f"{name} {hist['changed_by_suite'].get(k,0)} 局" for k,name in DISPLAY.items())+'。')
    parts.append('独立脚本核验 3,000 个正式波次、原始命令、状态、首帧、协议和物理映射，再从逐局记录复算全部表格。'
                 'McNemar 的第二种实现直接对二项系数求和，重抽的第二种实现按每个初态被抽中的次数计算。'
                 '证据见[独立复核](checks/stats_validation.json)和[汇总校验](checks/final_validation.json)。')
    parts.append((root/'review/engineering.md').read_text().strip())
    parts.append('## 结论边界和下一步')
    parts.append('两种噪声重复使用相同的 2,000 个环境初态，只检验推理噪声敏感性。每组仅一次训练，'
                 '无法推断不同训练种子的稳定性，也无法说明第四轮优于其他接入位置或策略已经学会逐轮纠错。')
    parts.append('最值得做的后续实验是预注册多个训练种子，在每个种子内共用初始化和抽样计划，重复 C/F 配对。'
                 '继续固定两种推理噪声、预算和终点评测，分开报告各训练种子的 F−C 与 Long，判断方向是否可重复。')
    return '\n\n'.join(parts)+'\n'


def publish(root=OUT,pending=False):
    evidence=read(root/'checks/stats_validation.json')
    engineering=read(root/'checks/engineering.json')
    assert engineering['status']==evidence['status']=='PASS' and evidence['episodes']==12000
    assert evidence['pending_b1']==pending and set(engineering['gpu_hours'])>={'C','F'}
    assert all(engineering['gpu_hours'][m]>0 for m in ['C','F'])
    for name,h in evidence['tables'].items():
        assert digest(root/f'results/{name}.csv')==h
    for case,h in evidence['episodes_sha256'].items():
        assert digest(root/f'results/{case}/episodes.jsonl')==h
    for name,h in evidence['provenance'].items():
        assert digest(root/name)==h
    if not pending:
        assert digest(root/'results/b1.json')==evidence['b1_sha256']
    md=report(root,pending,evidence,engineering)
    target=root/'RETURN.md'
    tmp=root/f'runtime/return_{os.getpid()}.tmp'
    with tmp.open('w') as stream:
        stream.write(md)
        stream.flush()
        os.fsync(stream.fileno())
    if target.exists() and target.read_text()!=md:
        archived=root/'review'/('RETURN_'+digest(target)+'.md')
        if not archived.exists():
            os.link(target,archived)
    os.replace(tmp,target)
    assert target.read_text()==md
    record=dict(**evidence)
    record.update(status='PENDING_B1' if pending else 'PASS', engineering_status=engineering['status'],
                  engineering_sha256=digest(root/'checks/engineering.json'),gpu_hours=engineering['gpu_hours'],
                  stats_validation_sha256=digest(root/'checks/stats_validation.json'),report_sha256=digest(target),
                  history_sha256=digest(root/'checks/history_42.json'))
    save(root/'checks/final_validation.json',record)
    print('Verified report',record['status'],record['report_sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    publish(pending=parser.parse_args().pending_b1)
