from common20 import *
from inspect20 import records,counts
import collections,datetime
def hours(seconds):return '%.3f'%(seconds/3600)
def costs(S):
    events=records('logs/events.jsonl')
    by=collections.defaultdict(list);cards=collections.defaultdict(list);t=S['ts']
    end={v['pid']:v['end'] for v in events if v['event']=='exit'}
    for j in events:
        if j['event']!='start':continue
        code=j['cmd'][0];grp={'offline20':'示范打标与合并','text20':'T5 服务','bench20':'受控 B1','pairs20':'正式结果统计'}.get(code,code)
        if code=='report20':continue
        if code=='audit20':grp='闭环验收复核'
        if code=='fleet20':grp={'train':'母轨迹与分叉','formal':'封版复放及正式局','engineering':'工程空干预'}.get(j['cmd'][2],j['cmd'][2])
        if code=='router_fit':grp={'gate':'初始 Gate','propose':'三折 Selector 与提案','final':'全量 Selector'}[j['cmd'][1]]
        if code=='bundle20':grp={'archives':'仿真档案复核','audit_demo':'示范独立复核','calibrate':'末层校准','pack':'闭环验签与打包','audit':'独立复核','seal':'封版验签'}[j['cmd'][1]]
        a=j['start'];b=end.get(j['pid'],t)
        by[grp].append((a,b,j['idx']))
        if j['idx']!=None:cards[j['idx']].append((a,b))
    # Standalone GPU1 simulation probes predate the integrated fleet.
    for name in ['sim_probe1','sim_probe1v2']:
        f=Path('logs')/(name+'.log')
        line=next(x for x in f.read_text().splitlines() if 'start probe 1' in x)
        a=datetime.datetime.strptime(line.split(' start probe')[0],'%a %b %d %H:%M:%S %Y').replace(tzinfo=datetime.timezone.utc).timestamp()
        b=f.stat().st_mtime
        by['独立工程复放'].append((a,b,1));cards[1].append((a,b))
    def union(pairs):
        y=0;value=0
        for a,b in sorted(pairs):value+=max(0,b-max(y,a));y=max(y,b)
        return value
    rows=['| 阶段 | 起止跨度 h | 设备占用 h |','|---|---:|---:|']
    for k,r in by.items():
        wall=max(v[1] for v in r)-min(v[0] for v in r)
        gpu=sum(union([(a,b) for a,b,i in r if i==d]) for d in cards)
        rows.append(f'| {k} | {hours(wall)} | {hours(gpu)} |')
    rows+=['',f'总控启动后跨度 {hours(t-min(v["start"] for v in events))} h，各卡按时间并集计算共 {hours(sum(union(v) for v in cards.values()))} 卡时。卡时含服务启动、环境等待与共享时段，不表示独占算力。阶段之间有重叠，不能直接相加。CPU 作业按日志创建到末次写入估算，清单冻结约 4 秒，无渲染排重约 25 分钟，示范数据审计约 30 分钟，逐窗独立核查约 21 分钟。见 `logs/demo_freeze.log`、`logs/sim_prepare_v2.log`、`logs/demo_audit.log` 与 `logs/demo_full_verify.log`。']
    return rows
def report(publish):
    S=read('STATUS.json');n=counts(S)
    closed=Path('checks/closed_loop.json').is_file()
    measured=Path('latency/result.json').is_file()
    if publish:check(closed,'closed loop pending')
    if get('state/report.json').get('closed') and not closed:raise ValueError('do not overwrite an accepted report')
    obj=read('results/pairs.json') if closed else {}
    lat=read('latency/result.json')['metrics'] if measured else {}
    wins={'BS2-42':655,'P42':630,'U36':623,'F60':629}
    if closed:wins={k:v['wins'] for k,v in obj['summary']['All'].items()}
    state='闭环复核通过' if closed else '运行中，尚未完成正式验收'
    l=['# R20　RoboCasa-GR1 两级 Block Router','',f'**{state}**　{S["time"]}　'+('受控 B1 已测' if measured else 'B1_PENDING'),'']
    if closed:
        def direction(k):
            v=wins['R20']-wins[k]
            return '与 '+k+' 持平' if not v else f"比 {k} {'多' if v>0 else '少'}成功 {abs(v)} 局"
        conclusion='动态分配超过固定 123。' if wins['R20']>wins['BS2-42'] else '动态分配未超过固定 123。'
        line='**'+conclusion+'** 同为每次规划 42 个动作块，R20 '+direction('BS2-42')+'，'+direction('P42')+'。'
        intervals=[obj['pairs']['All'][k]['ci95_pp'] for k in ('BS2-42','P42')]
        if all(a<=0<=b for a,b in intervals):line+='两项配对差值的 95% 区间均包含零。'
        l.append(line)
    else:l.append('四条固定路径使用 R19A 公开验收汇总。R20 完成封版和正式逐局复核前，主问题没有结论。')
    l+=['','| 路径 | 成功 / 1,200 | 成功率 | 块 / 规划 | 拆分率 | B1 均值 / p50 / p95 ms | 对 F60 加速 | 整局均值 s |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,blocks,rate in [('R20',42,f"{obj['routing']['split_rate']:.2%}" if closed else '待测'),('BS2-42',42,'100%'),('P42',42,'0%'),('F60',60,'—'),('U36',36,'—')]:
        w=wins.get(k);v=lat.get(k)
        latency=' / '.join('%.2f'%v[key] for key in ('mean_ms','p50_ms','p95_ms')) if v else '缺测'
        speed=f"{v['speed']:.3f}×" if v else '缺测'
        dur='%.2f'%obj['summary']['All'][k]['mean_s'] if closed else {'BS2-42':'124.54','P42':'124.57','F60':'109.15','U36':'107.11'}.get(k,'待测')
        l.append(f"| {k} | {w if w!=None else '待测'} | {format(w/1200,'.2%') if w!=None else '待测'} | {blocks} | {rate} | {latency} | {speed} | {dur} |")
    l+=['','| R20 减参照 | W / L | 净局数 | 差值 pp | 95% 区间 pp | 精确双侧 McNemar p |','|---|---:|---:|---:|---:|---:|']
    for k in ('BS2-42','P42'):
        if closed:
            r=obj['pairs']['All'][k];ci=r['ci95_pp']
            l.append(f"| {k} | {r['W']} / {r['L']} | {r['net']:+d} | {r['delta_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {r['p_exact']:.5g} |")
        else:l.append('| '+k+' | 待测 | — | — | — | — |')
    l+=['','整局耗时含初始化、失败局与排队。五路整局时间来自不同共享负载，不能据此推算单次规划加速。拆分指把 R1 三块放到第一步。','',
        '## 验收进度','',f"有效候选 {n['candidates']:,}，其中首轮目标 223,560，另按锁定的折外提案补标。示范训练有效更新 {n['updates']:,} 步。独立根 {n['roots']}/1,536，母轨迹 {n['mother']}/1,536，生产空干预 {n['null']}，已核验 U* 分叉 {n['u']}/4,608，开发固定 123 另跑 {n['123']}、复用 {n['reuse123']}，正式局 {n['formal']}/1,200。工程运行均不计入。",'',
        '## 从 R17 迁移到 GR1','',f"官方 E 权重 SHA256 为 `{E['checkpoint_sha256']}`。全程冻结，不载入 LoRA。24 项任务共享参数。按 R19A 的 RGBA32F、4×MSAA、fast、原生控制器与 720 步协议运行。每次规划用 CPU seed 42 重建噪声，N=2，d=0.5，BF16，H/E=32/12，原生 Min-Max。29 维顺序为左臂、右臂、左手、右手、腰，维数依次为 7、7、6、6、3。双手连续。",'',
        '沿用 R15 原槽 20、26 的视觉层后输出，每帧 256 个 token，宽 1,536。取 R4 均值、同位置 R4−R3 均值、有效文本 token 均值与归一化本体，共 7,197 维。R16 Selector 对 20 个三元组打分，全负也提案，平分取字典序首项。Gate 从特征、掩码、最高分与分差得到 64 维 SiLU 隐层，严格大于零才拆分。拒绝为 12+30，接受为 15+27。只拆原槽 3–8，按原槽读 K/V，六个核心物理块各调用 5 次。每次在线只执行一条路径。','',
        '## 示范与选权','', '24,000 条官方训练示范含 6,020,058 帧。每任务按轨迹 900 / 100 划分，12 步步长共 491,216 个有效窗，先覆盖各轨迹再无放回补齐。每任务取 1,275 / 140 窗，共 30,600 / 3,360 窗。训练窗评估空集、123 与其余 19 组中的 3 组，开发窗全枚举。预测 32 步，仅前 12 步的 29 维归一化 MAE 入标。三折按轨迹隔离，各折独立拟合输入统计与 Selector，单块项、投影块对残差与截距用 Huber 损失，稀疏权重 1 和 19/3，和除以 20。每个 Selector 训练 4 轮。Gate 用折外提案和按训练均值归一的误差和加权，按开发集路由后的误差选轮。']
    l+=['','训练划分固定 seed 42。三折各含 7,200 条不同轨迹，对应 10,177、10,192、10,231 个窗。每窗标签为 `(e0-eU)/(e0+eU+1e-6)`。对未参与该折训练的轨迹先选定非空集合，再补缺失的误差标签。Selector 隐层为 256、128 维。Gate 输入 7,205 维，按 `(e0+eU+1e-6)/训练均值` 加权回归。两者均用 AdamW，学习率 0.0003，batch 256，梯度裁剪 1，Gate 最多 30 轮，耐心 5 轮。完整配置与代码摘要见 [训练配方](plans/router_recipe.json)。']
    gate=get('checks/gate.json')
    if gate:
        l+=['',f"折外缺失补标 {read('checks/propose.json')['missing']} 项，初始 Gate 选第 {gate['best_epoch']} 轮，开发 MAE 为 {gate['best_error']:.8f}。",'','| 方法 | 示范开发 MAE | 拆分率 |','|---|---:|---:|']
        for k,v in gate['dev'].items():l.append(f"| {k} | {v['error']:.8f} | {v['split_rate']:.2%} |")
    else:l+=['','初始 Gate 选权待完成。']
    l+=['','## 闭环校准','', '原生独立 reset 按任务和集合派生，按初态、布局与可动关节排重。每根 P42 母轨迹在 0–19、20–39、40–59 各锁定一个锚点。重放同根控制前缀，核验动力学、控制器、包装器、时钟、随机状态和观测。只在锚点执行一次非空提案，其余按本支新观测运行 P42。任何一步原生奖励为正即成功，继承前缀成功并保留所有零标签。开发固定 123 仅作诊断。正式局每次重新选路。','',
        '末层校准保留 R17 的等任务、任务内等根、根内等锚点权重。仅仿真训练集拟合 64 维隐层的加权统计。CPU FP64 岭回归不惩罚偏置，折回 FP32 末层。按实际部署算子的开发 G 选最大值，差距在 1e−12 内依次取拆分率低者和较大 λ。']
    l+=['','每个任务用 48 个仿真训练根、16 个开发根，另有独立工程根。正式 1,200 个初态由独立排重进程只取指纹。工程根在规划序号 18、36、40 通过 P42 空干预。生产复核覆盖各任务。原生 720 步全部执行，标签为提案分支与母轨迹的累计成功位之差。']
    fit=get('checks/fit.json')
    if fit:
        lab=signed('checks/sim_pack.json')
        l+=['','| 集合 | 主配对 | +1 | −1 | 双胜 | 双败 | 非零独立根 |','|---|---:|---:|---:|---:|---:|---:|']
        for k in ['train','dev']:
            a=lab[k];l.append('| '+k+' | '+' | '.join(str(a[x]) for x in ['n','positive','negative','double_success','double_failure','nonzero_roots'])+' |')
        l+=['',f"前缀已成功且保持双胜的主配对中，训练有 {lab['counts'].get('train_prefix_success',0)} 对，开发有 {lab['counts'].get('dev_prefix_success',0)} 对。均保留零收益标签。固定 123 的同状态比较复用 {lab['counts'].get('reuse123',0)} 对。"]
        l+=['',f"选中 λ = {fit['selected']['lambda']}。仅末层 64 个权重与 1 个偏置参与拟合。",'','| 开发策略或 λ | 单次干预 G | 拆分率 | W / L |','|---|---:|---:|---:|']
        for k,v in [(str(z['lambda']),z) for z in fit['selection']]+list(fit['diagnostics'].items()):
            l.append(f"| {k} | {v['G']:+.7f} | {v['split_rate']:.2%} | {v['wins']} / {v['losses']} |")
        diff=read('checks/gate_changes.json')
        l+=['','λ = 0.1 和 1.0 都净增 1 个成功锚点。后者在 1,152 个开发锚点接受 328 个，前者接受 452 个，按低拆分率规则选 1.0。FP64 解折入部署末层后，训练与开发集各有 0 个决策翻转。独立复核了初始模型和最终模型逐样本的特征变换、20 个分数、非空提案、64 维隐层和 Gate 输出。','',
           '### 开发收益下降的复核','',
           '初始 Gate 的单次干预净增 3 个成功锚点，校准后仅净增 1 个。新拒绝的 210 个锚点原有 6 正、4 负，新接受的 232 个锚点全为零收益。新 Gate 仅接受了 35 个非零收益锚点中的 3 个。校准后的开发收益也低于始终接受提案的净增 5 个和固定 123 的净增 2 个。更换开关会改变是否干预，不改变 Selector 提案。下表来自 [开关复核](checks/gate_changes.json)。保留预定选权与零阈值，正式评测逐次决策，不能把锚点净差直接换算成正式成功率。','',
           '| 初始 → 新开关 | 锚点数 | 正收益 | 负收益 |','|---|---:|---:|---:|']
        for k,w in diff['changes'].items():
            name=' → '.join('接受' if x=='1' else '拒绝' for x in k)
            l.append(f"| {name} | {w['n']} | {w['positive']} | {w['negative']} |")
        if Path('checks/seal.json').exists():
            se=read('checks/seal.json')
            l+=['',f"封版验签时，{len(se['devices'])} 张卡在独立工程根冷启动后逐项一致。全部 21 条路径的实际原槽、K/V 和物理块调用均已核验。强制 P42 和 123 时与 R19A 的两步速度、更新、动作包及实际控制命令对齐。见 [工程轨迹](checks/engineering_ref.json)、[重载](checks/reload_ref.json)、[独立训练复核](checks/router_audit.json) 与 [封版凭证](checks/seal.json)。"]
        if fit['selected']['split_rate'] in (0,1) or fit['all_zero'] or fit['one_sided']:l+=['','存在单一开关行为或标签退化。保留原选权及阈值，详见独立审计记录。']
    else:l+=['','闭环标签、非零收益根数与选权尚缺。']
    if closed:
        r=read('logs/independent_review.log')
        check(r['status']=='PASS' and r['aggregate']['n']==72000 and r['aggregate']['splits']==obj['routing']['splits'],'export audit')
        l+=['',(D/'results/pairs.md').read_text(),'### 净差分布','','相对 BS2-42，Close 的净差为 −19 局，Novel 为 −8 局。Close 中，两项放入抽屉任务分别少 9 局（罐）和 8 局（杯），合计少 17 局。在这两项上，R20 与 P42 逐局胜负完全一致。分组和任务拆解属于事后描述，未对多重比较作校正。','',
            'R20 实际执行 P42 路径 53,710 次。Selector 仅提出 30 次 123，其中 5 次执行。下面按整局路由模式核对胜负。345 局从未拆分，与 P42 每局结果一致。相对 BS2-42 的净差中，16 局来自全程拒绝的样本，11 局来自混合路由。由于路由依赖各分支自己的观测，这种拆解不能单独确定哪次决策造成了失败。','',
            '| 路由模式 | 局数 | 对 BS2-42 W/L | 对 P42 W/L |','|---|---:|---:|---:|']
        for id,title in [('all_p42','全程拒绝'),('mixed','有接受也有拒绝'),('all_split','全程接受')]:
            g=r['cases'][id]
            l.append(f"| {title} | {g['n']} | {g['BS2-42_w']} / {g['BS2-42_l']} | {g['P42_w']} / {g['P42_l']} |")
        l+=['','原始轨迹复核之外，[独立脚本](src/review20.py) 从两个导出表复算全量和两组的配对重抽、精确检验、提案排序、开关、路由切换和上述分组。[复核结果](logs/independent_review.log)。']
    else:l+=['','正式逐请求、逐局配对、24 项任务统计与路由覆盖尚缺。']
    l+=['','## 受控 B1','']
    if measured:
        l+=['同一独占卡本地常驻 T5。每路预热 20 次，120 轮对应 24×5 个原始输入，按正逆交替轮换。另做模块回放。任务内成对重抽 20,000 次。','',
            '| 路径 | 均值 95% 区间 ms | 相对 F60 加速区间 | 比 BS2 多 ms [95%] | 比 P42 多 ms [95%] |','|---|---:|---:|---:|---:|']
        for k,v in lat.items():
            def interval(x):return '[%.3f, %.3f]'%tuple(x)
            def overhead(x):return '%+.3f '%x[0]+interval(x[1])
            l.append(f"| {k} | {interval(v['mean_ci'])} | {interval(v['speed_ci'])} | {overhead(v['overhead']['BS2-42'])} | {overhead(v['overhead']['P42'])} |")
        l+=['','各模块独立回放均值（ms）。带 gpu 后缀的子段来自 CUDA 事件，已包含在对应主机分段中，不重复求和。','']
        for k,v in lat.items():l.append('- '+k+'　'+'，'.join(f'{m} {x:.3f}' for m,x in v['modules'].items()))
    else:l.append('B1_PENDING。须在封版后取得通过复放且无其他进程的卡，文本编码同卡独占。总控检查空闲情况并调用 `src/bench20.py`。共享排队耗时不作为 B1。等待条件为通过复放的 GPU 无其他进程、无负载且显存占用低于 256 MiB。自动接续入口为 `./reproduce_commands.sh timing`，见 [等待状态](state/b1.json) 和 [逐卡记录](logs/latency_availability.jsonl)。')
    l+=['','## 资源与故障','',*costs(S),'','无渲染预检曾因少一次 sim.forward() 造成 reset 不一致。首版指纹不用于生产，修正版重新比对物理和 RNG。第一版工程探针因 EXPECTED 变量缺失退出，修复后在生产前通过空干预。见 `logs/sim_prepare_v2.log`、`logs/sim_probe1v2.log` 和 `logs/engineering.log`。']
    if closed:
        l+=['','正式只新增一轮 1,200 局。闭环训练与开发在正式评测前实际运行 7,325 局，合计 8,525 局、6,138,000 个控制步，另有 4 局工程自检。每个分叉从原生 reset 重放命令前缀以核对物理状态，沿用原时钟跑到第 720 步。每局的推理次数随干预时点变化。独立档案复核核对 92,160 个母轨迹规划边界以及 5,789 个实际分支。原始日志见 [档案复核](logs/archives.log) 和 [分叉校验](logs/pack.log)。']
        l+=['','### 实际仿真工作量','','按逐局签名记录重算。前缀命令重放沿用母轨迹的输入输出摘要，回放前缀不再计算文本或动作。仅 `replay=false` 计入新规划。各阶段活跃卡时按卡合并各局准备到提交的时间区间，独立于上表的进程驻留口径。固定 123 的复用项不重复计时。','','| 阶段 | 实际局数 | 新规划数 | 重放前缀规划 | 墙钟跨度 h | 活跃卡时 h |','|---|---:|---:|---:|---:|---:|']
        for k,a in read('results/simulation_cost.json')['totals'].items():
            l.append(f"| {k} | {a['runs']} | {a['queries']:,} | {a['prefix_replayed']:,} | {hours(a['wall_s'])} | {hours(a['active_card_s'])} |")
        l+=['','[分阶段逐局计时](results/simulation_cost.csv)。每条记录可按文件摘要定位原件。']
    errors=collections.Counter(e['key'] for e in records('logs/events.jsonl') if e.get('rc'))
    issues=[x for x in records('logs/lanes.jsonl') if not x['ok']]
    l+=['',f'总控记录异常退出 {sum(errors.values())} 次，仿真分片异常 {len(issues)} 次。基础设施中断按缺失键恢复，正常失败保留。']
    if errors:l.append('异常作业次数为 '+str(dict(errors))+'，对应日志在 logs/ 下。')
    if issues:l.append('最近分片异常为 '+issues[-1]['error'].splitlines()[-1][:260])
    l+=['','## 原始证据与复现','',
        '协议与清单在 `plans/`。打标分片和补标在 `labels/`，更新及优化器断点在 `run/` 和 `checkpoints/`。模型与统计在 `weights/`，部署说明为 `plans/deployment.json`。逐根证据在 `collection/`，配对与开发表在 `results/`，受控计时原件在 `latency/`。以实际落盘和验收文件为准。','',
        '同签名重入、状态和只读核验命令如下。','', '```bash',f'cd {D}','./launch.sh','./launch.sh status','./launch.sh audit','```','',
        '[复现与接续说明](RUNBOOK.md) · [逐阶段脚本](reproduce_commands.sh) · [独立统计复核](src/review20.py) · [当前状态](STATUS.json) · [巡检](logs/inspection20.jsonl) · [进程与卡时](logs/events.jsonl) · [候选原件索引](logs/labels.jsonl) · [验收文件](checks/)','']
    l+=['','[示范清单](plans/demo.jsonl) · [三折划分](plans/folds.json) · [初始 Gate 逐轮选权](results/gate_epochs.csv) · [初始权重](weights/initial.pt) · [训练日志](logs/gate.log) · [校准日志](logs/calibrate.log) · [分叉索引](checks/sim_pack.json) · [逐局审计](logs/verify.log)']
    if fit:
        l+=['','[最终权重](weights/router.pt) · [权重与统计说明](weights/router.json) · [部署说明](plans/deployment.json) · [开发选权](results/dev_selection.csv) · [单次干预比较](results/dev_gain.csv)','',f"最终权重 SHA256 为 `{sha('weights/router.pt')}`。部署文件 SHA256 为 `{sha('plans/deployment.json')}`。"]
    if measured:
        orig=Path(read('latency/result.json')['root']).relative_to(D)
        l+=['',f'[五路计时原件]({orig}/requests.jsonl) · [计时汇总](latency/result.json)']
    md='\n'.join(l);put('RETURN.md',md)
    check(Path('RETURN.md').read_text()==md and all(k in md for k in ('R20','BS2-42','P42','U36','F60','B1')),'report')
    put('state/report.json',dict(ts=time.time(),closed=closed,timed=measured,sha256=sha('RETURN.md')))
if __name__=='__main__':
    with lock('report') as ok:
        if ok:report(sys.argv[1]=='publish')
