"""Chinese receipt. No policy fitting or configuration selection occurs here."""
import sys,os,hashlib,json,subprocess,math,csv
from pathlib import Path
from collections import defaultdict,Counter
from evalproto import D,read,atomic,digest,canonical
from inspectb import lines,bj
from reporttime import timing,means
from dispatch_report import section as dispatch_section
names={'Adaptive':'R21B','R17':'R17','BS2-42':'BS2-42','R21':'R21 Adaptive','Shuffle':'R21B Shuffle','F60':'F60'}
methods={'C1':'分别拟合挽回和损失，Slow 只奖励独有挽回，损失权重 1.25',
 'C2':'终局净收益减去共同成功时的步数扰动惩罚，加入提案与门分数',
 'C3':'用失败机会乘训练集条件挽回率，减去预测的 Slow 损失，Fast 只计损失',
 'C4':'用联合风险保留 42 档，把低风险请求降至 39，单列低成本'}
def table(h,rows):
    return '\n'.join(['| '+' | '.join(str(x) for x in v)+' |' for v in [h,['---']*len(h),*rows]])
def freq(v):
    return ' / '.join(f"{100*v['p'+str(t)]:.2f}" for t in (39,42,45))
def stat(x):
    return '是' if x else '否'
def signed(v):return f'{v:+d}' if v else '0'
def ms(v):return '' if v is None else f'{v:.2f}'
def wr(v):
    return f"{v['success']}/{v['episodes']} ({100*v['success']/v['episodes']:.2f}%)"
def ledger():
    jobs=lines('logs/jobs.jsonl')
    enter={};intervals=defaultdict(list);tot=Counter();load=Counter()
    for v in jobs:
        if v['gpu'] is None:continue
        if 'argv' in v:enter[v['pid']]=v;continue
        p=enter.pop(v['pid'])
        t=v['unix']-p['unix']
        intervals[str(v['gpu'])].append((p['unix'],v['unix']))
        tot[p['job']]+=t/3600
        load[str(v['gpu'])]+=t/3600
    assert not enter,enter
    hours={}
    for g,l in intervals.items():
        end=0;n=0
        for a,b in sorted(l):
            n+=max(0,b-max(end,a));end=max(end,b)
        hours[g]=n/3600
    gl=lines('logs/placement.jsonl')
    src=dict(by_stage=dict(tot),by_card=dict(load),total=sum(tot.values()),union=hours,union_h=sum(hours.values()),
        splits=[v for v in gl if set(v['render'])!={v['gpu']}],
        failures=sum(x.get('gpu') is not None for x in lines('logs/failures.jsonl')),yields=len(lines('logs/yields.jsonl')),jobs=sum(len(v) for v in intervals.values()))
    return src
def development():
    info=read('plans/deployment.json');selection=read('checks/selection.json')
    shortlist=read('plans/shortlist.json')['spec']['cases'];winner=info['winner']
    screen=read('review/screen.json')
    res=['## 开发闭环与选权','']
    res+=['同一原生初态、原槽及首帧逐局配对。每组每块为 40 项任务各 4 根。首筛只用旧开发根 0–3，12–15 留作后续确认，未用于本轮候选校准及闭环筛选。旧方法诊断覆盖了全部 640 根。旧开发根在历史上已经参与 R17 选权与 R21 校准。新根用种子 21272 按原生方案独立生成，和训练、旧开发、官方初态均无指纹冲突。这些根只作开发选权。','']
    rows=[]
    with open('results/candidates.csv') as f:
        for z in csv.DictReader(f):
            cost=float(z['mean'])
            rows.append([z['sample'].replace('independent_','新根 ').replace('dev_','旧开发 ').replace('pooled','入围合计'),z['case'],z['success']+'/'+z['n'],z['ref'],z['W']+'/'+z['L'],z['long']+'/'+z['longref'],z['worst_net'],z['episodes_vary'],f'{cost:.4f}',f"{float(z['extra_ms']):+.2f}" if z['extra_ms'] else ''])
    res+=[table(['数据块','方法','成功/局数','R17 成功','胜/负','Long 成功对 R17','删一任务最差净胜','局内改档数','调用/请求','开发 B1 Δ ms'],rows),'']
    res+=['表中删一任务最差净胜按每次删去一整项任务计算。全局价格固定后重跑闭环，成功按局等权，预算按全部有效请求等权。每方法末列均来自首筛的同一组 120 个真实初帧，正逆交错，负值表示平均值更低。四个方案对 R17 的[开发计时配对区间](dev/timing/C1+C2+C3+C4/b1_paired.csv)均含零。C3 平均差 −9.16 ms，95% 区间 [−26.15, +6.42] ms。按预注册用点估计排同分候选，无法据此断定加速。','']
    for cutoff in ('checks/queue/003b_risk.json','checks/confirm_cutoff.json'):
        path=Path(cutoff)
        if path.exists() and read(path).get('status')=='RESOURCE_CUTOFF':
            item=read(path)
            res.append(f"受正式评测窗口限制，开发阶段另有 {len(item['missing'])} 波未执行。只有完整的共同平衡块进入排名。未完成键保留在 [{path}]({path})，不计为失败。")
    for z in screen['candidates']:
        k=z['case'];tag='入围' if k in shortlist else '止于首筛'
        out=screen['outcomes'][k].get('both_fail',{})
        res.append(f"- **{k} · {tag}**　{methods[k]}。相对 R17 净胜 {signed(z['net'])} 局，{out.get('n',0)} 个共同失败中有 {out.get('off42',0)} 局曾改档。")
    res+=['',f"预注册先看距 42 不超过 0.10 的动态方案。低成本方案只有胜局更多或无匹配方案时才可优先。净胜相差不超过 1 局时，依次比较删一任务后的最差净胜、Long 净胜、相对 R17 的开发 B1、距 42 的差、编号。首筛顺序为 {'、'.join(screen['order'])}，保留 {'、'.join(shortlist)}。最终排序为 {'、'.join(selection['order'])}。"]
    blocks=selection['blocks']
    for k in shortlist:
        data=[read('review/'+s+'_'+str(i)+'.json') for s,i in blocks if s=='independent']
        entries=[v for z in data for v in z['candidates'] if v['case']==k]
        if entries:
            delta=sum(v['net'] for v in entries);base=next(v['net'] for v in screen['candidates'] if v['case']==k)
            res.append(f"\n{k} 首筛净胜 {signed(base)}，新根 {sum(v['n'] for v in entries)} 局净胜 {signed(delta)}，其中 {sum(v['W'] for v in entries)} 胜 {sum(v['L'] for v in entries)} 负。")
    res+=['',f"封版选择 {winner}。价格 η = {info['eta']:.10g}，入围共同开发请求的 39 / 42 / 45 计数为 {' / '.join(map(str,info['dev_counts']))}。按最大余数生成 {' / '.join(map(str,info['counts']))} 张票。全程未利用正式请求校准。C3 在原标签按根六折时，单次干预 0 胜 7 负，旧开发锚点为 1 胜 2 负。两者与闭环的 2 胜 0 负方向不一致，开发净胜仅涉及两根，仍有较大不确定性。详见 [筛选记录](review/screen.json)、[候选表](results/candidates.csv)、[各轮取舍](review/rounds.md)和[封版清单](plans/deployment.json)。"]
    return '\n'.join(res)
def reason(z,selection):
    alts=[v for v in selection['candidates'] if v['case']!=z['case'] and v['dynamic']]
    if not alts:return '仅这一方案满足本轮入围与动态性要求'
    b=alts[0]
    if z['matched'] and not b['matched'] and b['net']<=z['net']:return '满足主预算条件且开发胜数不低于另一方案'
    if z['net']>b['net']+1:return '开发配对净胜更多'
    if z['worst_net']!=b['worst_net']:return '两者开发净胜差至多一局，删一任务后的最差净胜更高'
    if z['longnet']!=b['longnet']:return '总分与删一任务稳定性相近，Long 净胜更高'
    if z['extra_ms']!=b['extra_ms']:return '成功、稳定性和 Long 未拉开差距，按预注册选择开发配对 B1 更快者'
    if abs(z['mean']-42)!=abs(b['mean']-42):return '前序指标同分，预算更接近 42'
    return '前序指标同分，按方案编号决胜'
def comparison(x):
    h=['策略','闭环来源','成功/有效局','Long','39 / 42 / 45 (%)','调用/请求','调用/局','本次 B1 均值 ms','净胜 R17']
    cases=x['cases'];baseline=cases['R17']['success'];rows=[]
    for k in names:
        v=cases[k]
        live=k in ['Adaptive','Shuffle']
        delta=signed(v['success']-baseline)
        if not live and read('checks/history.json')[k]['pair_gaps_vs_R17']:delta=''
        if live and x['pair_gaps']:delta=''
        rows.append([names[k],'本次' if live else '历史',wr(v),f"{v['long']}/500",freq(v) if k!='F60' else '固定 60',f"{v['mean_cost']:.4f}",f"{v['mean_episode_calls']:.2f}",ms(v['b1_ms']),delta])
    return table(h,rows)
def build(x,usage):
    y=read('results/summary.json');b=x['budget_match'];a=y['Adaptive'];q=y['Shuffle']
    d=read('plans/deployment.json');k=d['winner'];selection=read('checks/selection.json')
    chosen=next(z for z in selection['candidates'] if z['case']==k)
    assert read('review/pooled.json')['order']==selection['order'] and x['status']=='PASS'
    assert all(means().get(g)==v['b1_ms'] for g,v in x['cases'].items())
    pair={(z['baseline'],z['scope']):z for z in y['pairs']}
    def verdict(ref):
        if (ref,'all') not in pair:return '存在配对缺口，不能使用全量净胜推断'
        z=pair[ref,'all']
        return f"{z['W']} 胜 {z['L']} 负，净胜 {signed(z['net'])} 局（{z['pp']:+.2f} 个百分点），95% 区间 [{z['low95_pp']:+.2f}, {z['high95_pp']:+.2f}]，p = {z['p_exact']:.4g}"
    if x['timing']=='PASS':
        p=read('results/latency.json')['extra']['Adaptive']['R17'];lo,hi=p['mean_ci95_ms']
        delta=p['mean_ms']
        expr='同场样本支持端到端节时' if hi<0 else '本次端到端延迟更高' if lo>0 else '区间含零，尚不能确认节时'
        t=f"同场 B1 变化 {delta:+.2f} ms，配对区间 [{lo:+.2f}, {hi:+.2f}] ms。{expr}。"
    else:t='B1_PENDING。缺少合格计时，无法判断路由代价是否被节省的计算抵消。'
    if abs(b['delta_R17'])>.1:
        m='按更低实际成本单列' if b['delta_R17']<0 else '实际预算超出匹配范围'
    else:m='满足近似同预算标准'
    w=pair.get(('Shuffle','all'))
    obs='与机制对照的实际预算超差，不能将差异单独归因于观测分配。'
    if b['adaptive_shuffle_ok']:
        obs='实际预算满足预设匹配标准。'
        if w and w['p_exact']<.05 and w['net']>0:obs+='本次结果支持按观测分配相对这条预定随机流有益。'
        else:obs+='当前对照未能确证按观测分配带来收益。'
    dev='没有明确的开发净胜优势' if chosen['net']<=1 else '开发胜数仅作为选权证据'
    answer=[
    '**1　旧方法的主要瓶颈是什么？**　额外计算的特有成功信号稀少，折外难以预测方向。训练中只有 3/5,760 个锚点是 Slow 独有挽回。R21 的两头在拟合样本中 9 胜 3 负，按根折外固定原门后 5 胜 16 负。旧开发的两次挽回集中在一根长轨迹，请求加权放大了该根的影响。',
    f"**2　改变了什么，为什么选它？**　最终用 {k}，{methods[k]}。保留原 R17 块选择和 42 档内分流。开发配对 {chosen['success']}/{chosen['n']}，R17 为 {chosen['ref']}/{chosen['n']}，{chosen['W']} 胜 {chosen['L']} 负，{reason(chosen,selection)}。{dev}。",
    f"**3　成功和延迟是否改善？**　相对 R17，调用差 {b['delta_R17']:+.4f}，{m}。{verdict('R17')}。{('主组观察到更多成功。' if pair['R17','all']['net']>0 else '主组成功数未超过 R17。') if ('R17','all') in pair else ''}每局平均调用量相对 R17 为 {a['mean_episode_calls']-x['cases']['R17']['mean_episode_calls']:+.2f} 次，包含局长变化。{t} 40 项中有 {a['varying_tasks']} 项出现多档，{a['switching_tasks']} 项在同一局内改变预算，共 {a['switch_episodes']}/2,000 局有切换。",
    f"**4　能否归因于观测分配？**　对自身 Shuffle，{verdict('Shuffle')}。每请求调用差 {b['delta_Shuffle']:+.4f}，逐档差为 {' / '.join(f'{v:+.2f}' for v in b['tier_delta_Shuffle_pp'])} 个百分点。{obs} 只验证一条预定随机流。未显著的差异无法证明等效或无损。"]
    var=read('checks/variation.json')
    assert var['switched']==a['switch_episodes'] and var['task']['varying']==a['varying_tasks']
    h=var['same_proposal_and_gate'];j=var['ordinal'];f=var['first']
    reused=a['requests']-var['unique_inputs']
    repeat_info=f'同任务下重复输入 {reused} 次，未见冲突。' if reused else '未遇到相同任务和输入哈希的重复请求，未从闭环估计重复一致性。'
    source='闭环各含官方 2,000 局。档位按全部有效请求统计，历史闭环只读验签。' + ('B1 列均为本轮同卡交错测量。' if x['timing']=='PASS' else '本轮 B1 尚缺。')
    txt=['# R21B · LIBERO 动态计算 Router',comparison(x),source,*answer,
      '## 正式配对',table(['参照','范围','配对数','胜/负','净局','百分点','95% 区间（百分点）','McNemar p','共同失败'],
      [[names[z['baseline']],z['scope'],z['n'],f"{z['W']}/{z['L']}",signed(z['net']),f"{z['pp']:+.2f}",f"[{z['low95_pp']:+.2f}, {z['high95_pp']:+.2f}]",f"{z['p_exact']:.5g}",z['common_failure']] for z in y['pairs']]),
      f"以 R21B 为正方向。按套件、任务、初态、波槽、稳定状态、首帧和初噪验签，缺口 {len(y['pair_gaps'])} 个。各任务内对 50 个配对有放回重抽 20,000 次，种子 42，报百分位区间。双侧精确 McNemar 只计不一致对。正常超时保留，次要比较为描述性结果。",
      '## 请求预算与实际执行',
      f"对 40 个任务分别比较首次规划，同一任务下有 {f['varying']} 项随初态选择了不同档位。固定任务和规划序号后，至少有两局走到该处的 {j['groups']} 个组中有 {j['varying']} 组出现多档。再固定提案 U 和门判定，仍有 {h['varying']}/{h['groups']} 组出现多档。{repeat_info}这些是观测影响预算的描述性证据，无法单独证明成功率收益。见 [档位核验](checks/variation.json)。",
      table(['策略','套件','成功/局数','规划数','39 / 42 / 45 (%)','调用/请求','调用/局','切换率','平均控制步','整局均值 / p95 s'],
      [[names[z['case']],z['suite'],f"{z['success']}/{z['n']}",z['requests'],freq(z),f"{z['mean_cost']:.4f}",f"{z['mean_episode_calls']:.1f}",f"{z['switch_rate']*100:.2f}%",f"{z['mean_steps']:.2f}",f"{z['mean_episode_s']:.2f} / {z['p95_episode_s']:.2f}"] for z in y['by_suite']]),
      table(['策略','有效请求','39 / 42 / 45 次数','逻辑调用','B4 批次','物理调用','调用/批','槽位利用率','切换数 / 相邻数','局内改档'],
       [[names[c],z['requests'],' / '.join(str(z['n'+str(n)]) for n in (39,42,45)),z['logical_calls'],z['batches'],z['physical_calls'],f"{z['mean_batch_calls']:.3f}",f"{100*z['slot_utilization']:.2f}%",f"{z['switches']}/{z['adjacent']}",z['switch_episodes']] for c,z in [('Adaptive',a),('Shuffle',q)]]),
      '单请求逻辑均值为 42 + 3 × (Slow 数 − Fast 数) / 有效请求数。每批仅执行活跃原槽的并集，物理调用为 36 + 两步各自并集大小。相邻请求只在同局比较。整局用时含失败和超时，受并发与仿真影响。详见 [40 项任务](results/tasks.csv)、[逐局](results/episodes.csv)、[逐请求](results/requests.csv)、[逐批](results/batches.csv)。',
      '对 R17 的均值差容限为 0.10。对随机对照还要求两者均值各自距 42 和相互之差均不超过 0.10，三档实际占比各相差不超过 2 个百分点。这些条件只约束解释。',
      timing(),development(),dispatch_section(),Path('review/evidence.md').read_text().strip(),
      '## 复现与审计',
      f"使用 R10F 第 10,850 步 F5 合并 EMA、原生 Min-Max、双视角 224×448、FP32 权重、BF16 自动混合精度、N=2、d=0.5、H=E=8。easywam，评测框架提交 `{d['harness'][0]}`。每次请求只做一次视觉预填充，重置 CPU 种子 42 后生成一份 [1,8,7] 初噪，四槽复制。原生夹爪与控制，空动作 30 步，控制上限 400 / 400 / 400 / 700。",
      '原始非空提案 U 在 Gate 前提取，V 为补集。两步第一轮的激活对按 39、42-A、42-B、45 分别为空与 V、空与全六、U 与 V、U 与全六。42 档沿用 g 严格大于零时选 B。其余槽及两步求解器不变。只执行选中路径。原 61 条路径、混合 B4、终止占位和 B1 均有工程核验。两组各 500 波 × 4 槽，结束不回填。冷启动重放使用与正式初态隔离的旧开发首筛 8 波，32 根 × 两个版本 × 两个独立进程，共 128 局，不计分。',
      f"训练只用 R21 已验签的原四路标签和原训练母轨迹，用 CPU FP64 解小型加权回归，冻结 F5、Selector、Gate 与输入统计。价格校准只用旧开发每任务前 12 根，40 项合计 9,449 次 P42 母轨迹规划。C3 在这批请求上分配 859 / 7,731 / 859 次，Shuffle 的比例另取自 C3 的 6,275 次开发闭环请求。无任务编号、手工阶段或强制配额。Shuffle 保留当前观测下的 U 和 g，用 21042 与稳定局键派生独立 PCG64 随机流，按真实序号从 10,000 张打乱的票中取档。部署签名 `{d['signature']}`。",
      '最终 C3 将门隐层 64 维、提案六位掩码、最高分、次优间隔、原始 g 和绝对值拼为 74 维。先对 R42 失败、Fast 导致损失、Slow 导致损失拟合带偏置的线性回归，标准差下限 1e−6，岭系数 1，偏置无惩罚。负预测截零，分别记为 r、u、v。39、42、45 档效用依次为 −u、0、(14/204)r−v。39 加 η、45 减 η 后取最大值，同分优先 42 再 39。档内继续使用冻结的 U 和 g。含固定线性合成层共 237 个数，其中 225 个为拟合的回归参数，条件挽回率另由训练计数估计。',
      '新增 [独立拟合复核](checks/fit_independent.json) 使用增广最小二乘重算三个回归目标。原件中的训练和开发根按任务交错，复核按分叉键对齐。导出 FP32 参数最大差为零，5,760 个训练锚点和 9,449 份校准输入的档位均无差异。',
      '实验设计参考 [DeeR-VLA](https://arxiv.org/pdf/2411.02359) 对动态深度的研究，以及 [DySL-VLA](https://arxiv.org/pdf/2602.22896) 对随机跳层与延迟的比较。用完成时间扰动作辅助信号的动机也参考了 [RECAP 的完成步数价值定义](https://www.pi.website/download/pistar06.pdf#page=7)。本轮仅评测本项目的 LIBERO 路径。',
      f"累计 GPU 进程 {usage['total']:.3f} 小时，同一策略卡区间去重 {usage['union_h']:.3f} 卡时。计入加载、重试、计时和工程核验。另卡渲染分派 {len(usage['splits'])} 次，附属渲染不重复折算为完整策略卡时。GPU 作业异常记录 {usage['failures']} 次，主动让位 {usage['yields']} 次。所有恢复均按缺失键，已验签波不覆盖。详见 [用量](results/gpu_hours.json)、[日志](logs/jobs.jsonl)、[巡检](logs/inspection.jsonl)。",
      '在 R21B 目录执行 `bash reproduce.sh` 只读重算。运行中断可在截止前执行 `bash launch.sh`，按同签名缺失键接续。原始四路标签及分叉索引只读链接在 [数据清单](plans/protocol.json) 的 archive 字段，诊断索引见 [母轨迹贡献](results/diagnosis_contributions.csv)。证据见 [独立逐波核验](checks/independent_formal.json)、[交叉复核]('+('checks/crosscheck.json' if x['timing']=='PASS' else 'checks/crosscheck_pending.json')+')、[状态](STATUS.json)。',
      '## 后续建议',
      '下一轮优先增加独立母轨迹上的预算方向证据。可用训练集前缀配对比较“仅当前块改档”和“后续也按冻结策略重规划”两种干预，并保留自然分布的独立开发闭环。先判断多算能否产生可复现的特有挽回，再决定是否扩大模型。延迟宜在隔离设备上复测。']
    return '\n\n'.join(txt)+'\n'
def finalize(verify):
    import re
    ledger_file=D/'results/gpu_hours.json'
    usage=ledger()
    proof=read('checks/crosscheck.json' if Path('results/latency.json').is_file() else 'checks/crosscheck_pending.json')
    q=build(proof,usage)
    gpu_records=[v for v in lines('logs/jobs.jsonl') if v['gpu'] is not None]
    if not verify:
        atomic(ledger_file,usage)
        atomic(D/'results/gpu_jobs.json',gpu_records)
    assert read(ledger_file)==usage and read(D/'results/gpu_jobs.json')==gpu_records
    for link in re.findall(r'\]\(([^)]*)\)',q):
        if not link.startswith('https://'):
            assert (Path(link).is_dir() if link.endswith('/') else Path(link).is_file()),link
    p=D/'RETURN.md'
    if not verify:
        temporary=D/'run/receipt.tmp'
        temporary.write_text(q);os.replace(temporary,p)
    with p.open() as f:assert f.read()==q
    assert q.split('\n\n')[1]==comparison(proof)
    report=dict(status='PASS',sha256=digest(p),table=comparison(proof),timing=proof['timing'],deployment=proof['deployment'],checked_cases=proof['cases'])
    if not verify:atomic(D/'checks/report.json',report)
    assert read('checks/report.json')==report
    if verify:
        hits={Path(v) for v in ('RETURN.md','launch.sh','run.sh','fair.sh','shard.sh','env.sh','run/next.py','reproduce.sh')}
        hits.update(Path('logs',name+'.jsonl') for name in ('commits','placement','fair_dispatch','forecast','fair_resources','yields','failures'))
        hits.update(Path('logs').glob('train_C*.log'))
        for folder in ('src','checks','weights','results','plans','review','recordings','dev','independent','checkpoints'):
            hits.update(f for f in Path(folder).rglob('*') if f.is_file() and f.suffix in ('.md','.py','.pt','.npz','.csv','.json','.jsonl','.npy','.bin'))
        data=''.join(f'{digest(f)}  {f}\n' for f in sorted(hits)).encode()
        if not Path('DONE').is_file():atomic(Path('DONE'),data,raw=True)
        assert Path('DONE').read_bytes()==data
        subprocess.run(['sha256sum','-c','--status','DONE'],check=True)
    print('PASS',p,digest(p));print(report['table'])
if __name__=='__main__':finalize('--verify' in sys.argv)
