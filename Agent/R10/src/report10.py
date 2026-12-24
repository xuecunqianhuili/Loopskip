"""Publish verified R10 results in Chinese. Preserve the first report when B1 becomes available."""
from collections import Counter
import argparse
import csv
import os
from pathlib import Path
from common import OUT, SUITES, read, digest, save

ORDER=('C3_42','C6_42','C3_43','C6_43')
GROUPS=dict(zip(SUITES, ('Spatial','Object','Goal','Long')))
SCOPES={'all':'全量','first_three':'前三套件','Spatial':'Spatial','Object':'Object',
        'Goal':'Goal','Long':'Long','Long_2_4_6_8':'Long 2/4/6/8'}
TRANSITION={'same_direction':'同向','reversed':'反转','flattened':'变平',
            'new_disagreement':'新增分歧','tied_both_seeds':'两侧均无分歧'}


def table(labels, rows):
    text=['|'+'|'.join(labels)+'|', '|'+'|'.join(['---']*len(labels))+'|']
    for row in rows:
        assert len(row)==len(labels)
        text.append('|'+'|'.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+'|')
    return '\n'.join(text)


def delta(v):
    return f'{int(v):+d}' if int(v) else '0'


def pp(v):
    return f'{float(v):+.2f}' if float(v) else '0.00'


def interval(r):
    return f"[{pp(r['ci95_lo_pp'])}, {pp(r['ci95_hi_pp'])}]"


def margin(value):
    n=int(value)
    return f'差 {n}' if n>0 else f'超 {-n}' if n<0 else '达线'


def latency(row,prefix):
    return ' / '.join(f"{float(row[prefix+'_'+k+'_ms']):.2f}" for k in ('p50','p95'))


def pval(val):
    return f'{float(val):.5g}'


def transition_text(rows):
    totals=Counter()
    for r in rows:totals[r['transition']]+=int(r['n'])
    assert sum(totals.values())==2000
    return '，'.join(f'{title} {totals[k]:,} 局' for k,title in TRANSITION.items())+'。'


def transition_grid(rows,xkey,ykey,headers,types,labels):
    data={(r[xkey],r[ykey]):r['n'] for r in rows}
    return table((headers,*labels),[(label,*[data[i,j] for j in types]) for i,label in zip(types,labels)])


def report(root, pending, verified, engineering):
    def rows(name):
        with (root/f'results/{name}.csv').open(newline='') as f:return list(csv.DictReader(f))
    s={r['case']:r for r in rows('summary')}
    costs={r['case']:r for r in rows('latency')}
    paired={(int(r['noise_seed']),r['scope']):r for r in rows('paired')}
    by_task={(int(r['noise_seed']),r['suite'],int(r['task_id'])):r for r in rows('per_task')}
    assert len(s)==len(costs)==4 and len(paired)==14 and len(by_task)==80
    trans=[r for r in rows('transition') if r['scope']=='all']
    noise=[r for r in rows('noise_transition') if r['scope']=='all']
    def p(seed,scope='all'):return paired[seed,scope]
    def net(seed,scope='all'):return int(p(seed,scope)['net'])
    seeds=(42,43)
    primary=p(42)
    significant=float(primary['mcnemar_p'])<.05
    candidate=all(net(seed)>0 for seed in seeds)
    if candidate:
        decision='两种噪声下 C6 均净胜 C3，按预设规则推荐 C6 作为下一阶段候选。'
    elif any(net(seed)>0 for seed in seeds):
        decision='C6 只在一种噪声下净胜，保留 C3 作参照。'
    else:
        decision='C6 在两种噪声下均未净胜，保留 C3 作参照。'
    significance='达到预设显著性水平' if significant else '未达到预设显著性水平'
    b1=None if pending else read(root/'results/b1.json')
    b1label='B1 单请求延迟待测' if pending else ('B1 同卡独占实测' if b1['exclusive'] else 'B1 同卡共享实测，独占精确值待补')
    b1headline=b1label+'。' if pending else b1label+'。端到端均值为 '+ '，'.join(
        f"{m} {float(costs[m+'_42']['B1_total_mean_ms']):.2f} ms" for m in ('C3','C6'))+'。'
    wall=float(engineering['wall_s'])
    train_h=wall/3600
    eval_minutes=[float(costs['C6_'+str(seed)]['full_elapsed_s'])/60 for seed in seeds]
    eval_h=sum(float(costs[c]['full_elapsed_s']) for c in ORDER if not verified['reused'][c])/3600
    parts=['# R10｜R09-C 的共享动作 LoRA 从第 3 轮续训到第 6 轮']
    if pending:parts.append('**首版报告**　两种噪声的完整闭环和独立复核已完成。B1 待测，不影响本次成功率统计。')
    parts.append(f"**结论**　{decision}动作噪声 42 下，C6−C3 净变化 {delta(net(42))} 局（{pp(primary['delta_pp'])} 个百分点），"
                 f"双侧精确 McNemar p={pval(primary['mcnemar_p'])}，{significance}。噪声 43 下净变化 {delta(net(43))} 局。")
    parts.append(table(('噪声','组别','成功 / 2,000','成功率','Long / 500','距 1,950','距 1,970','来源','B4 批 p50/p95 ms','评测 min'),
        [(s[c]['noise_seed'],s[c]['model'],f"{int(s[c]['successes']):,}",f"{float(s[c]['success_pct']):.2f}%",s[c]['Long'],
          margin(s[c]['gap_1950']),margin(s[c]['gap_1970']),'R09 复用' if verified['reused'][c] else 'R10 实测',
          latency(costs[c],'batch'),f"{float(costs[c]['full_elapsed_s'])/60:.2f}") for c in ORDER]))
    parts.append(table(('噪声','仅 C6 成功 W','仅 C3 成功 L','净胜','百分点差','95% 区间（百分点）','双侧 p','前三套件净胜','Long 净胜'),
        [(seed,p(seed)['W'],p(seed)['L'],delta(net(seed)),pp(p(seed)['delta_pp']),interval(p(seed)),pval(p(seed)['mcnemar_p']),
          delta(net(seed,'first_three')),delta(net(seed,'Long'))) for seed in seeds]))
    parts.append(f"**耗时与待测项**　续训 {train_h:.3f} 小时、{float(engineering['gpu_hours']):.3f} 卡时，平均每轮 {wall/180:.1f} 分钟。"
                 f"本轮新增 {verified['new_episodes']:,} 局，新增正式评测用时合计 {eval_h:.3f} 小时。{b1headline}")
    if (root/'checks/recovery_C6_43/prior.json').is_file():
        recovery=read(root/'checks/recovery_C6_43/prior.json')
        run=read(root/'results/C6_43/run.json')
        assert len(recovery)==499 and len(run['attempts'])==2
        a,b=[read(root/j) for j in run['attempts']]
        assert a['uncommitted']==[496] and b['planned']=={'0':[496]} and b['uncommitted']==[]
        assert all(digest(root/'recordings/C6_43'/k)==v for k,v in recovery.items())
        pause=(int(b['attempt'])-int(a['attempt']))*1.e-9-a['elapsed']
        parts.append(f"**中断与恢复**　C6-43 在 499 波提交后中断。约 {pause/60:.1f} 分钟后恢复，只在 GPU 0 重跑尚未提交的第 496 号波。"
                     f"旧 499 波逐一核对 SHA256，全部未变。计入中断的整轮耗时为 {run['full_elapsed_s']/60:.2f} 分钟，实际执行 {run['wall_s']/60:.2f} 分钟。"
                     "详见[恢复记录](review/recovery.md)和[中断前哈希](checks/recovery_C6_43/prior.json)。")
    cmd='cd '+str(root)+'\n'+'bash reproduce_commands.sh verify'
    parts.append('**复核命令**　进入本轮隔离目录，运行独立复算。\n\n```bash\n'+cmd+'\n```')
    parts.append('## 如何解释结果')
    if significant:
        direction='更高' if net(42)>0 else '更低'
        inference=f'主检验显示 C6 在噪声 42 下的成功率显著{direction}。'
    else:
        inference='主检验未检出显著差异，数据不足以证明两个策略等效。'
    parts.append('**统计显著性**　'+inference+'主检验仅为噪声 42 全量 C6−C3，双侧 α=0.05。噪声 43 单列复核，套件、任务和转移只用于解释。')
    abs_score=[]
    for line in (1950,1970):
        hits=[str(seed) for seed in seeds if int(s[f'C6_{seed}']['successes'])>=line]
        label='在两种噪声下均达到' if len(hits)==2 else ('仅在噪声 '+hits[0]+' 下达到' if hits else '在两种噪声下均未达到')
        abs_score.append(f'C6 {label} {line:,}/2,000')
    parts.append('**绝对分数**　'+'，'.join(abs_score)+'。两个噪声复用同一组初态，各计 2,000 局。')
    parts.append('**候选规则**　'+decision+'这项判据只看两个净胜方向，另行检查显著性、绝对分数及 Long。'
                 '只考察沿用 C3 末端学习率的单条续训轨迹。一次停滞或下降不能判定过拟合，结果也无法证明策略能够自主选择循环轮数。')
    parts.append('## 分数变化来自哪里')
    parts.append(table(('组别','Spatial /500','Object /500','Goal /500','前三合计 /1,500','Long /500','Long 2/4/6/8 /200'),
        [[c,*[s[c][k] for k in ('Spatial','Object','Goal','first_three','Long','Long_2_4_6_8')]] for c in ORDER]))
    for seed in seeds:
        r=p(seed)
        baseline=int(r['success_Y'])
        impact='，'.join(f'{name} {delta(net(seed,name))}' for name in GROUPS.values())
        parts.append(f"**噪声 {seed}**　C3 未成功的 {2000-baseline} 局中，C6 挽回 {r['W']} 局。"
                     f"C3 成功的 {baseline:,} 局中，C6 丢掉 {r['L']} 局。各套件净变化为 {impact}。")
        ranking=[(int(row['net']),f'{GROUPS[key]} {task}') for (sd,key,task),row in by_task.items() if sd==seed]
        extreme=[]
        for name,fn,sign in [('最大增加',max,1),('最大退化',min,-1)]:
            n=fn(v for v,_ in ranking)
            if n*sign>0:
                selected=[k for v,k in ranking if v==n]
                label='、'.join(selected[:6])+(f' 等 {len(selected)} 项' if len(selected)>6 else '')
                extreme.append(f'{name} {delta(n)} 局（{label}）')
        parts.append('，'.join(extreme)+'。' if extreme else '所有任务的净变化均为零。')
    parts.append('### 指定的 Long 任务')
    parts.append(table(('噪声','任务编号','C3 /50','C6 /50','W','L','净胜','双侧 p'),
        [(seed,t,r['success_Y'],r['success_X'],r['W'],r['L'],delta(r['net']),pval(r['mcnemar_p']))
         for seed in seeds for t in (2,4,6,8) for r in [by_task[seed,SUITES[-1],t]]]))
    parts.append('任务从 0 起编号。每个任务的指令、50 对结果、区间和检验见[逐任务表](results/per_task.csv)。')
    parts.append('### 完整配对统计')
    parts.append('先核对套件、任务和官方初态的双向集合及唯一性，再按完整稳定状态、双视角首帧、GPU、工作进程、波次和槽位逐一配对。'
                 'W 仅 C6 成功，L 仅 C3 成功，净胜为 W−L。没有分歧时取 p=1。按任务保留原有 50 个初态的抽样规模，'
                 '在任务内按初态有放回地抽取成对结果 10,000 次，统计种子 42。报告成功率差的 2.5% 与 97.5% 分位数。')
    parts.append(table(('噪声','范围','对数','双成','双败','W','L','W+L','净胜','百分点差','双侧 p','95% 区间（百分点）'),
        [(seed,title,r['n'],r['both_success'],r['both_failure'],r['W'],r['L'],r['discordant'],delta(r['net']),
          pp(r['delta_pp']),pval(r['mcnemar_p']),interval(r))
         for seed in seeds for scope,title in SCOPES.items() for r in [p(seed,scope)]]))
    parts.append('### 两种噪声下的原分歧')
    parts.append('第一张表跟踪同一初态上两个策略的胜负。行表示噪声 42 下的结果，列表示噪声 43 下的结果。')
    parts.append(transition_grid(trans,'state_42','state_43','42 ↓ / 43 →',('C6_only','C3_only','both_success','both_failure'),
                                 ('仅 C6 成功','仅 C3 成功','双成','双败')))
    parts.append(transition_text(trans)+'同向表示两种噪声下同一策略独赢，反转表示独赢策略改变，变平表示原有分歧消失。')
    parts.append('第二张表跟踪每个策略在哪些初态受动作噪声影响。行是 C3 的两次结果，列是 C6 的两次结果。')
    parts.append(transition_grid(noise,'C3','C6','C3 ↓ / C6 →',('42_only','43_only','both_success','both_failure'),
                                 ('仅 42 成功','仅 43 成功','双成','双败')))
    parts.append(transition_text(noise)+'此处方向对应哪一种噪声成功。详见[策略胜负转移](results/transition.csv)、'
                 '[噪声分歧转移](results/noise_transition.csv)和[逐局配对索引](results/index.csv)。')
    parts.append('### Long 前百步运动')
    parts.append(table(('组别','不足百步','重规划边界均方','块内均方','夹爪翻转均值'),
        [(c,s[c]['long_short'],*[f'{float(s[c][k]):.8g}' for k in ('long_boundary_mse','long_inside_mse','long_switches')]) for c in ORDER]))
    parts.append('每局取前 100 步实际命令，较短时取全部命令。前六维相邻差的平方在第 9、17、…、97 步计入边界，其余计入块内。'
                 '按局计算两类均方和夹爪离散命令翻转次数，再对 500 局等权平均。运动平滑度无法单独解释任务成败。'
                 '详见[运动诊断](results/long_first100.csv)。')
    parts.append('## 评测与部署成本')
    parts.append(table(('组别','整轮 min','整轮局/小时','执行 min','执行局/小时','占位率','平均规划次数','B4 批 p50/p95 ms','请求 p50/p95 ms','峰值 GiB'),
        [(c,f"{float(r['full_elapsed_s'])/60:.2f}",f"{float(r['full_episodes_per_hour']):.2f}",f"{float(r['wall_s'])/60:.2f}",f"{float(r['episodes_per_hour']):.2f}",f"{float(r['padding_fraction']):.2%}",
          f"{float(r['mean_requests']):.2f}",latency(r,'batch'),latency(r,'request'),f"{float(r['peak_GiB']):.2f}") for c in ORDER for r in [costs[c]]]))
    target='均在 60 分钟以内' if max(eval_minutes)<=60 else '至少有一组超过了 60 分钟目标，所有 2,000 局均已计入'
    parts.append(f'C6 两组正式闭环{target}。整轮墙钟从首次正式进程启动至汇总逐局文件，含执行中断和恢复间隔。执行时间为各次正式进程的实际运行时长合计。两者均不含开跑前的资源等待与自检。'
                 '复用组的耗时来自原组执行日志。批时延每个 B4 只计一次，请求时延按真实槽分别计时并含同步等待。'
                 '占位率按全部批次的总槽数计算。详见[时延表](results/latency.csv)。')
    parts.append(b1headline)
    if b1:
        parts.append(f"在 GPU {b1['gpu']} 上按相同顺序循环播放 C3-42 第 0 波的四个初始观测。各策略预热 20 次，再同步测量。"
                     '下表为 p50 / p95，单位毫秒。模型段已包含 VAE、视觉和动作耗时。子项使用 CUDA 事件，模型段和端到端使用同步墙钟。')
        parts.append(table(('策略','次数','端到端','模型段','预处理','VAE','视觉','动作','后处理'),
            [(m,costs[m+'_42']['B1_samples'],*[latency(costs[m+'_42'],'B1_'+k) for k in
              ('total','model','preprocess','vae','vision','action','postprocess')]) for m in ('C3','C6')]))
        if not b1['exclusive']:parts.append('共享卡上存在其他作业的干扰，当前 B1 数值只供参考，不能作为独占性能结论。')
    parts.append('## 固定协议与复现证据')
    parts.append('C3 是 R09-C 第 6,510 步的合并 EMA，C6 为同一 LoRA 续训到第 13,020 步后的合并 EMA。'
                 '全程原生四轮共享核心，H=E=8、Kv=Ka=4、N=5、d=0.2，动作和状态沿用 Min-Max。'
                 '使用 easywam 和 vla-evaluation-harness（提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`），'
                 '关闭 CUDA Graph，MuJoCo offsamples=0，FP32 权重配合 BF16 autocast。'
                 '环境种子 42。每次规划用独立 CPU 生成器按组固定种子重新生成一份 8×7 FP32 高斯噪声，四槽复制，执行 8 步。'
                 '每局先稳定 30 步，随后四套件上限分别为 400、400、400、700 步，成功或限步立即停止。'
                 '每组 500 波同步 B4，结束槽静态占位。')
    parts.append('每个模型在每种噪声下固定抽取相同的 8 波 × 4 槽，覆盖四套件、八张卡和提前终止后的占位。'
                 '同一批 32 个初态独立启动进程执行两次，共 64 局次，得到 32 对重复轨迹。'
                 '每个模型合计两种噪声共 64 对轨迹。另在第一次执行中保留前 4 波、重启后补齐后 4 波，核实没有覆盖已完成波次。'
                 '自检要求逐步动作、实际命令及结局完全一致，所有自检都不计入正式分数。')
    for case in ('C3_42','C3_43'):
        r=verified['reference'][case]
        src='逐局复用' if r['reused'] else '本轮按相同协议全量重测'
        old=f"原文件复算 {r['historical_success']:,} 局成功" if r['historical_success'] is not None else '原文件未通过历史核验'
        parts.append(f"{case} {src}，R09-C {old}，本轮计分文件复算 {r['current_success']:,} 局成功。")
    parts.append(f"协议 SHA256 `{verified['protocol_sha256']}`。物理拓扑 SHA256 `{verified['topology_sha256']}`。"
                 '实际逐局文件为 '+'、'.join(f'[{c}](results/{c}/episodes.jsonl)' for c in ORDER)+'。')
    parts.append(table(('模型','正式权重 SHA256'),[(m,'`'+verified['weights'][m]+'`') for m in ('C3','C6')]))
    parts.append('独立脚本从 8,000 条逐局记录和 2,000 个波次重新核对状态、图像、实发动作、物理设备、进程调用和全部表格。'
                 '第二种统计实现直接求和二项系数，并按每个初态的抽取频数独立复算区间。'
                 '详见[汇总](results/summary.csv)、[配对表](results/paired.csv)、[原始清单](plans/waves.json)、'
                 '[独立复核](checks/stats_validation.json)和[最终验收](checks/final_validation.json)。')
    parts.append((root/'review/engineering.md').read_text().strip())
    return '\n\n'.join(parts)+'\n'


def publish(root=OUT, pending=False):
    c=root/'checks'
    verified=read(c/'stats_validation.json')
    engineering=read(c/'engineering.json')
    assert verified['status']=='PASS' and verified['pending_b1'] is pending
    assert engineering['status']=='PASS' and engineering['train_step']==13020
    assert float(engineering['wall_s'])>0 and float(engineering['gpu_hours'])>0
    assert verified['episodes']==8000 and verified['unique_keys']==2000
    for name,h in verified['tables'].items():assert digest(root/f'results/{name}.csv')==h, name
    for path,h in verified['provenance'].items():assert digest(root/path)==h,path
    for key,h in verified['episodes_sha256'].items():assert digest(root/f'results/{key}/episodes.jsonl')==h,key
    if not pending:assert digest(root/'results/b1.json')==verified['b1_sha256']
    data=report(root,pending,verified,engineering)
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
    final.update(status='PENDING_B1' if pending else 'PASS', precise_b1_pending=verified['exclusive_b1'] is not True,
                 engineering_sha256=digest(c/'engineering.json'),engineering_report_sha256=digest(root/'review/engineering.md'),
                 gpu_hours=engineering['gpu_hours'],wall_s=engineering['wall_s'],train_step=13020,
                 stats_validation_sha256=digest(c/'stats_validation.json'),report_sha256=digest(target))
    save(c/'final_validation.json',final)
    print('Published',final['status'],final['report_sha256'])
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    publish(pending=parser.parse_args().pending_b1)
