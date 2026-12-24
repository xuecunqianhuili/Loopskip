"""Render the offline report using only the independent train outputs."""
from offbase import *
def pct(x):return 'NA' if x is None else (f'{100*x:.4f}%' if 0<abs(x)<.0001 else f'{100*x:.2f}%')
def num(x):return 'NA' if x is None else f'{x:.6g}'
def proxy(v):return ('方向冲突的代理指标为 '+v) if v else '各代理指标未见反向变化'
def row(xs):return '| '+' | '.join(map(str,xs))+' |'
def table(lines,headers):
    lines.extend(['',row(headers),row(['---']*len(headers))])
def render(o,srows):
    lines=['# F5 固定初噪 42｜示范离线复核','',
      f'共 {o["n_windows"]} 个训练示范窗口，核心 86 条路径，82,560 项。'+('另完成 82 条扩展、78,720 项。' if o['extras'] else '扩展尚未完成，本页只解释核心结果。'),
      '', '40 个任务各取 8 条训练示范，按规范键的 SHA-256 排序，前 4 条校准，后 4 条独立复核。每轨迹在完整的步幅 8 窗口中按序分三段，各选散列最小者。两个集合各含 160 条轨迹、480 窗。基础策略训练可能看过这些示范，独立性只对选路成立。见[抽样封存](../plans/offline.json)和[输入摘要](../plans/offinputs.json)。',
      '', 'L 是 8 步、前 6 维归一化动作对同档参考的均方偏移，N=2 对 F36，N=5 对 F150。GT MAE 同取 48 个量，主表使用归一化单位，另存物理单位。两个夹爪列是相对专家和相对同档参考的离散分歧率。所有指标越小越好。保留 8 维归一化本体，特征共 7,176 维，附在[每批原始记录](off/core/)中。','',
      '## 四格平衡比较','',
      '对 10 组无序互补对，先按窗口算 G = (R(U)+R(V)−X(U)−X(V))/2，再平均 10 对、3 窗、4 条轨迹、任务。每个任务内部按整条轨迹有放回重抽 10,000 次。区间为百分位数法。主要指标为 N=2 复核集 G，正值表示在 L 上互补更接近参照。这里只测动作偏移，无法识别后续步骤的纠错机制。']
    table(lines,['N','集合','范围','重复 L','互补 L','G','95% 区间','G / 重复','G > 0 任务','ΔGT MAE','Δ夹爪 GT','Δ夹爪参考'])
    for n in (2,5):
        for part in ('hold','cal'):
            for area in ('All','Long'):
                x=o['G'][f'N{n}'][part][area]
                lines.append(row([n,'复核' if part=='hold' else '校准',area,num(x['R_L']),num(x['X_L']),num(x['G_L']),
                    f'[{num(x["lo_L"])}, {num(x["hi_L"])}]',pct(x['G_over_R']),f"{x['task_distribution']['pos']}/{40 if area=='All' else 10}",
                    num(x['G_GT_MAE_norm']),pct(x['G_cmd_GT']),pct(x['G_cmd_ref'])]))
    lines+=['','以上差值均为重复减互补。表中夹爪率的差值按百分点解读。正负与 L 相反的指标标为代理冲突，零差值不计冲突。']
    for n in (2,5):
        x=o['G'][f'N{n}']['hold']['All']
        s=x['task_distribution']
        lines+=['',f'N={n} 复核集的任务 G 第 5、50、95 百分位为 {num(s["p05"])}、{num(s["p50"])}、{num(s["p95"])}。{proxy(x["conflicts"])}。']
    lines+=['','[全部任务及 Long 的 G、相对值和区间](off/g.csv) · [每对的顺序效应和四格分量统计](off/orders.csv)','',
      '## 交换顺序','',
      '取含块 1 的 U，V 为补集。下表是复核窗口的 X(U)−X(V)。正值表示先执行 V 的动作偏移较小。N=5 只交换前两步与后两步的分配。']
    table(lines,['N','U / V','均值','绝对值均值','p05','中位','p95','正 / 负 / 零','ΔGT MAE','Δ夹爪 GT','Δ夹爪参考'])
    for n in (2,5):
        for v in o['orders'][f'N{n}']:
            lines.append(row([n,v['U']+' / '+v['V'],num(v['swap_L']),num(v['abs_mean']),num(v['p05']),num(v['p50']),num(v['p95']),
                f'{v["pos"]} / {v["neg"]} / {v["ties"]}',num(v['swap_GT_MAE_norm']),pct(v['swap_cmd_GT']),pct(v['swap_cmd_ref'])]))
    for tag,ordered in o['orders'].items():
        pair=max(ordered,key=lambda q:abs(q['swap_L']))
        lines+=['',f"{tag} 的平均顺序差绝对值最大的一对为 {pair['U']} 和 {pair['V']}，先用 {pair['U']} 的路径在 {pair['neg']}/480 个窗口上 L 更小。"]
    lines+=['','## 锁定路径和整轮端点','',
       '全局路径只由校准集 L 决定。见 [N=2 全部候选和排名](../plans/locked_N2.json)、[N=5 全部候选和排名](../plans/locked_N5.json)。下表均为复核集。X 与 R 若选中不同 U，固定路径之间还存在块身份差异。']
    table(lines,['路径','L','GT MAE','物理 GT MAE','夹爪 GT','夹爪参考'])
    for name in ['F36',*o['locked']['N2'],'E30','L30','B30','R30_246','K11','F150',*o['locked']['N5']]:
        v=next(x for x in srows if x['part']=='hold' and x['path']==name)
        lines.append(row([name,num(v['L']),num(v['GT_MAE_norm']),num(v['GT_MAE_native']),pct(v['cmd_GT']),pct(v['cmd_ref'])]))
    lines+=['','固定赢家的复核集差异也按重复减互补计算。正值表示互补赢家的偏移更小。']
    for tag,q in o['fixed_pair'].items():
        g=o['G'][tag]['hold']['All']['G_L']
        delta=q['R_minus_X_L']
        sign='同向' if g*delta>0 else '反向' if g*delta<0 else '至少一项为零'
        note='两条固定路径的后段掩码相同，差异集中在前段。' if q['common_suffix'] else ''
        lines+=['',f"{q['R']}−{q['X']} 的 ΔL 为 {num(delta)}，与 G {sign}，{q['positive_tasks']}/40 个任务上互补赢家的 L 更低。{proxy(q['conflicts'])}。{note}"]
    best=o['endpoints']['B30-R30_246']['balanced_cal_best']
    lines+=['',f'校准 L 最小的固定均分路径为 {best}。B30 保留第 3 轮，在第 4 轮只留 246。R30_246 对第 3 轮做选择，完整保留第 4 轮。两者视觉读取也不同。下表取左减右。']
    table(lines,['差值','ΔL','ΔGT MAE','Δ夹爪 GT','Δ夹爪参考','代理冲突'])
    for name,v in o['endpoints'].items():
        if name.endswith(best) or name in ('B30-R30_246','E30-L30'):
            lines.append(row([name,num(v['delta_L']),num(v['delta_GT_MAE_norm']),pct(v['delta_cmd_GT']),pct(v['delta_cmd_ref']),v['conflicts'] or '无']))
    late=o['endpoints']['L30-'+best]
    early=o['endpoints']['E30-L30']
    lines+=['',f"把整轮给第一步相对给第二步，L 差 {num(early['delta_L'])}。把整轮给第二步相对 {best}，L 差 {num(late['delta_L'])}，与专家的夹爪分歧率差 {late['delta_cmd_GT']*100:+.2f} 个百分点。闭环中是否足够需要完整初态配对。"]
    lines+=['','[所有端点比较](off/endpoints.csv) · [每条路径的两组误差](off/paths.csv)','',
       '## 任务内潜在空间','',
       '分别在每族 20 条中诊断。全局固定与任务固定都只从校准集选取。事后最优直接读复核窗口的 L。打乱仅在同任务 12 窗内置换事后路径，次数不变。另算所有置换的精确期望。每任务只有四条校准轨迹，事后最优有挑优偏差。']
    table(lines,['族','规则','L','ΔL 相对最优','保留改善','GT MAE','夹爪 GT','夹爪参考','代理冲突'])
    names={'global_fixed':'全局固定','task_fixed':'任务固定','oracle':'事后最优','shuffle':'任务内打乱','shuffle_expectation':'打乱期望','top3':'加性 Top-3'}
    for fam in ('X30','R30','X138','R138'):
        for rule,v in o['route'][fam]['All'].items():
            lines.append(row([fam,names[rule],num(v['L']),num(v['gap_to_oracle']),pct(v['retained']),num(v['GT_MAE_norm']),pct(v['cmd_GT']),pct(v['cmd_ref']),v['conflicts'] or '无']))
    for f in ('X30','X138'):
        q=o['route'][f]['All']
        lines+=['',f"{f} 的事后最优相对全局固定降低 L {pct(1-q['oracle']['L']/q['global_fixed']['L'])}。任务内打乱的期望 L 比事后最优高 {num(q['shuffle_expectation']['L']-q['oracle']['L'])}。"]
    lines+=['','X 族每窗有 90 条无向单块交换边。对每个块 b，以未选均值减选中均值得到 d，取 5d/6 最大的三块，按块号处理并列。保留改善为（全局固定 L−方案 L）/（全局固定 L−事后最低 L），分母绝对值 ≤ 1e−12 记 NA。代理冲突以全局固定为对照。Top-3 仍读取了同窗全部路径代价。这组结果无法证明选路可预测、跨噪声稳定或闭环收益。','',
       '[含 Long 与合并 40 条诊断](off/routing.csv) · [逐任务](off/task_choices.csv) · [X30 交换边、系数和分配](off/routing_X30.npz) · [X138](off/routing_X138.npz)']
    if o['extras']:
        lines+=['','## N=2 额外对照','',
            '重合 1、2 使用封存的二分图匹配，每侧每个三块掩码各出现一次。重合 0 和 3 读取既有 X30 和 R30。第二组在全部 64 条互补方案中按第一步块数分组，复用 X30 以及 E30 和 L30。下表均为复核集。']
        table(lines,['轴','取值','路径','平均 L','各路径均值下限','上限','GT MAE','夹爪 GT','夹爪参考'])
        for v in o['controls']:
            if v['part']=='hold':
                lines.append(row(['重合数' if v['axis']=='overlap' else '第一步块数',v['value'],v['paths'],num(v['L']),num(v['min_L']),num(v['max_L']),num(v['GT_MAE_norm']),pct(v['cmd_GT']),pct(v['cmd_ref'])]))
        v=next(t for t in o['variance'] if t['part']=='hold' and t['metric']=='L')
        lines+=['',f'对 64 条方案等权，每窗按第一步块数分解 L 的方差，再对窗口平均。步间深度分配占 {pct(v["between_fraction"])}，同一深度分配内的块身份差异占 {pct(v["within_fraction"])}。这里描述偏移的变异来源，不能据此归因闭环成败。','',
           '[扩展结果](off/controls.csv) · [各代理指标方差分解](off/variance.csv)']
    lines+=['','[离线抽样、签名与复核方法](../review/offline.md)','', '仅用第 10,850 步 F5 合并 EMA 和动作初噪 42。参考 F36 如果本身能力不足，靠近其动作未必更接近专家。两档的循环轮次与压缩比例同时变化。所有结论限于各档预算和既定次序。']
    put('results/offline.md',('\n'.join(lines)+'\n').encode(),True)
