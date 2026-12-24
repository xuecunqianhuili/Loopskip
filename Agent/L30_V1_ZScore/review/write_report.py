"""Release narrative for the audited L30-V1 run, with tables rendered from the paired records."""
from datetime import datetime, timezone, timedelta
from common import OUT, SHA, STATS, STEPS, DIT, COMMIT, HARNESS, SUITES, read, TIMING_CASES, action_blocks
from evidence import MAIN, CONTROL, C

BJT=timezone(timedelta(hours=8))
def local(value):
    stamp=datetime.fromisoformat(value) if isinstance(value,str) else datetime.fromtimestamp(value,BJT)
    return stamp.astimezone(BJT).strftime('%m-%d %H:%M:%S')

def table(header, rows, left=1):
    return '\n'.join(['|'+'|'.join(header)+'|','|'+'|'.join([':---']*left+['---:']*(len(header)-left))+'|']+
                     ['|'+'|'.join(str(x) for x in row)+'|' for row in rows])

def pval(p):
    return f'{p:.5g}'

def display_pair(key, r, scope):
    q=r['pairs'][key][scope]
    return [key.replace(' vs ',' − '),q['W'],q['L'],q['both_win'],q['both_fail'],q['unmatched'],
            f"{q['W']-q['L']:+d}",pval(q['p_exact'])]

def action_section(r):
    early=[(k,r['results'][k]['first_100_long']) for k in MAIN]
    rows=[[k,*[f"{m[n]:.6f}" for n in ('boundary_mse','inside_mse','second_diff_mse')],
           f"{m['translation_l2']:.4f}",f"{m['rotation_l2']:.4f}",f"{m['switches']:.3f}"] for k,m in early]
    paired=r['both_failed_long']['E1b vs B0_N5']
    a,b=early[2][1],early[0][1]
    assert paired['n']==44
    return f"""### 重规划边界与块内的动作变化

为避免失败局普遍更长造成偏差，对每个配置的 500 个 Long 初态都取前 100 个控制步，成功局和失败局一并纳入。以发给环境的前六维动作指令为准。先对各维的一阶差分平方取均值，再按位置分别求均值。每局有 9 个重规划边界（第 10 至 11 步、第 20 至 21 步等）和 90 个块内相邻步。抖动用六维二阶差分均方。平移与旋转幅值分别为三维 L2 的逐步均值。最后对各局等权平均。

{table(['配置','边界变化均方','块内变化均方','抖动','平移幅值','旋转幅值','夹爪切换次数'],rows)}

E1b 的边界变化均方为 B0_N5 的 **{a['boundary_mse']/b['boundary_mse']:.2f} 倍**，块内为 **{a['inside_mse']/b['inside_mse']:.2f} 倍**。K=1 的 E1a 已出现类似幅度。把 K=2 的 N 从 5 调到 4 后，边界变化均方降低了 {1-early[4][1]['boundary_mse']/a['boundary_mse']:.1%}。这些是执行指令的变化，不能直接解释为机械臂的实际位移或失败原因。

再只看 B0_N5 和 E1b 都失败的 {paired['n']} 个相同初态，两边均执行 700 步。E1b / B0_N5 的边界变化均方为 {paired['E1b']['boundary_mse']:.6f} / {paired['B0_N5']['boundary_mse']:.6f}，抖动为 {paired['E1b']['second_diff_mse']:.6f} / {paired['B0_N5']['second_diff_mse']:.6f}。两种统计口径下差异方向相同。该子集由结局筛选，仅作行为描述。所有评测均关闭跨块衔接。"""

def report(s):
    r=s['review']
    ev=s['evaluations']
    f=s['training']['M1']['finished']
    t=r['timestamps']
    tm=s['latency']
    lat=tm['batch1']
    b4=tm['batch4']
    diag=s['diagnostics']
    params=diag['parameters']
    beta=params['beta2']
    m=diag['metrics']
    pm=r['probe_averages']
    stats=read(STATS)
    gate=s['gate1']
    fp=gate['fp32_model']
    dry=gate['performance']
    measured=dry['models']['M1']
    h=s['history']
    scores={**h,**ev}
    groups=[*MAIN,'LoopedWAM-E K4 N2','R04 E1','R04 E3','R05 B',CONTROL]
    labels={'B0_N5':'B0_N5 · 官方 LoopedWAM-E，N=5','E1a':'E1a · M1，K=1 N=5','E1b':'**E1b · M1，K=2 N=5**',
            'E1d':'E1d · M1，K=1 N=7','E1c':'**E1c · M1，K=2 N=4**','LoopedWAM-E K4 N2':'官方 LoopedWAM-E，N=2'}
    def scoreline(k):
        z=scores[k]
        return [labels.get(k,k)+('（历史）' if k not in MAIN else ''),
                *[z['suites'][q]['successes'] for q in SUITES],f"{z['successes']:,}",f"{z['successes']/2000:.2%}"]
    # The written interpretation is specific to these locked results.
    assert [scores[k]['successes'] for k in groups]==[1921,1463,1457,1393,1518,1922,1923,1913,1917,1927]
    assert s['decision']['A'] and s['decision']['best']=='E1c' and not s['decision']['any_met']
    assert all(z['overall']['unmatched']==z['long']['unmatched']==0 for z in r['pairs'].values())
    ph=['前者 − 后者','挽回 W','新败 L','共胜','共败','未配对','净胜','双侧 p']
    primary=list(s['paired'])
    def compact(k):
        a=r['pairs'][k]
        def row(part):
            v=a[part]
            return f"{v['W']} / {v['L']} / {pval(v['p_exact'])}"
        return [k.replace(' vs ',' − '),row('overall'),row('long')]
    total_sec=sum(ev[k]['wall_s'] for k in MAIN)
    dz=lat['E1b']['total_ms']['mean']-lat['E1a']['total_ms']['mean']
    now=local(t['verified'])
    out=[f"""# L30-V1 实验报告｜局部循环对 LIBERO 闭环成功率的影响

**未达到 1,970/2,000（98.50%）。** 主配置 E1b 为 **1,457/2,000（72.85%）**，还差 513 局。M1 最高为 E1c 的 **1,518/2,000（75.90%）**，还差 452 局。五组共 10,000 局已全部验收，后台于北京时间 2026-{now} 完成核对。

{table(['配置','Spatial /500','Object /500','Goal /500','Long /500','总计 /2,000','成功率'],[scoreline(k) for k in groups])}

**同一份权重，固定 N=5 多跑一轮，未观察到闭环提升。** E1b 比 E1a 总计少 6 局（−0.30 个百分点，p=0.756），Long 少 8 局（−1.60 个百分点，p=0.451），单次规划增加 {dz:.2f} ms（+{dz/lat['E1a']['total_ms']['mean']:.1%}）。这个结果不足以证明第二轮有益，也不能证明两档等效。

**本次更有用的线索来自去噪步数。** 固定 K=2，N=4 比 N=5 多 61 局，Long 多 40 局。固定 K=1，N=7 比 N=5 少 70 局。E1b 在相近延迟下比 E1d 多成功 64 局，但 E1d 已低于 E1a。没有 K=1、N=4 的闭环数据，无法确认在 N=4 时第二轮有多少贡献。

**下一轮暂缓 K=3 和动态跳层。** 先用相同 EMA 补 K=1、N=4，复查重规划边界的动作变化、训练与部署输入的一致性，再用独立 Dense 对照分离训练配方与循环结构的影响。本轮按变更后的计划仅正式训练 M1，未训练 M0。下文 M1 的 K=1 均指联合训练后的基础路径。

## 关键证据与止损判断

{table(['比较方向','全量 W / L / p','Long W / L / p'],[compact(k) for k in primary],left=1)}

- **成本**　训练 {f['total_wall_s']/3600:.2f} 小时，{f['gpu_hours']:.2f} GPU·小时。E1b 单请求的视觉 / 动作 / 总延迟为 79.35 / 365.59 / 445.01 ms。其 2,000 局用时 {ev['E1b']['wall_s']/60:.2f} 分钟，八卡合计 {ev['E1b']['requests_s']:.2f} 次规划/秒。五组闭环累计 {total_sec/3600:.2f} 小时。
- **机制**　五个去噪时刻等权平均，δ₂ 为 {pm['delta2']:.2%}，速度修正为 {pm['velocity_correction']:.2%}，β₂ 通道均值 {beta['mean']:.5f}。训练分布内 FM 均方误差从 {pm['K1_fm']:.6f} 降至 {pm['K2_fm']:.6f}，降幅 {1-pm['K2_fm']/pm['K1_fm']:.2%}。第二轮单层丢弃后，损失增量由大到小为 {'、'.join(map(str,diag['rank_by_mean_fm_increase']))}。
- **A 触发**　E1b − E1a = −6 局，低于 +8 局，且 p=0.756 大于 0.1。
- **B、C 无法判定**　取消 M0 后没有独立训练的 E0b 和 E0a。作为延迟参考，E1d 比 E1b 少 64 局。作为外部参照，E1a 比 B0_N5 少 458 局。两者都不能替代原 Dense 实验。
- **D 未过线**　主配置距门槛 25.65 个百分点，M1 最佳配置距门槛 22.60 个百分点。E1c 与官方 B0_N5 仍相差 403 局。Long 前 100 步的重规划边界上，E1b 动作变化均方是 B0_N5 的 3.75 倍，块内为 1.04 倍，详见第 3 节。

## 1　闭环比较与统计口径

使用独立 `{HARNESS}`，提交 `{COMMIT}`。`easywam` 仅为解释器环境名。每组 4 套件 × 10 任务 × 50 个官方初态（0–49）。种子 42，先执行 30 步空动作，再计控制步，四套件上限依次为 400、400、400、700。H=32，E=10。每次规划在 CPU 以种子 42 重新生成形状为 [1,32,7] 的标准高斯初噪声，混批内每个会话使用相同初噪声，动作缓冲独立。关闭跨块衔接、视频门、路由和推理期动态跳层。

配对键是套件、任务 ID、初态序号和稳定后的状态 SHA256。W 为前者独赢，L 为后者独赢。每一行均满足「前者成功数 = 后者成功数 + W − L」。对不一致局进行精确双侧 McNemar 检验，另以 SciPy 二项检验复算。p 值为未作多重比较校正的逐项结果。每项来自同一个训练种子，同任务的 50 个初态可能相关，不能据此推断跨种子稳定性。

### 1.1　预定比较

**全量 2,000 局**

{table(ph,[display_pair(k,r,'overall') for k in primary])}

**Long 500 局**

{table(ph,[display_pair(k,r,'long') for k in primary])}

R05 C 仅作跨代参考。官方 LoopedWAM-E 使用原生共享核心、Kₐ=4 与 Min-Max。它与 M1 的架构、初始化后的训练过程、动作坐标均不同。E1b 相对 B0_N5 的 −464 局无法归因于 Z-score 或局部循环中的某一项。

### 1.2　补充分析｜固定轮数后改变 N

以下为完成后用原有记录补算的探索性比较，没有补跑或挑选失败局。

{table(['比较','Spatial','Object','Goal','Long','总净胜','全量 W / L / p','Long W / L / p'],[[compact(k)[0],*[f"{v[u]['W']-v[u]['L']:+d}" for u in ['spatial','object','goal','long','overall']],*compact(k)[1:]] for k,v in r['pairs'].items() if v['scope']=='post_hoc'])}

E1c 相对 E1a 的 +55 局，可以沿同一份权重分成两段。先固定 N=5 从 K=1 改成 K=2，少 6 局。再固定 K=2 从 N=5 改成 N=4，多 61 局。Long 上对应 −8 和 +40，合计 +32。该分解描述已测路径，不假设 K 和 N 的效应可独立相加。E1b 相对 E1d 的 +64 局中，Long 只占 +9 局（p=0.460）。"""]

    def latency_row(k):
        rec=lat[k]
        a=rec['total_ms']
        _,loop,n=TIMING_CASES[k]
        return [k,f"{loop}/{n}",action_blocks(k),f"{rec['vis_ms']['mean']:.2f}",f"{rec['act_ms']['mean']:.2f}",
            f"{rec['act_per_step_ms']['mean']:.2f}",*[f"{a[key]:.2f}" for key in ('mean','p50','p95','max')],
            f"{rec['peak_alloc_gib']:.2f} / {rec['peak_reserved_gib']:.2f}"]
    def runtime_row(k):
        v=ev[k]
        d=t['runs'][k]
        a=r['results'][k]
        return [k,local(d['started']),local(d['ended']),f"{v['wall_s']/60:.2f}",f"{v['episodes_s']*60:.2f}",
                f"{a['planning_requests']:,}",f"{v['requests_s']:.2f}",f"{v['mean_batch']:.3f}"]
    out.append(f"""## 2　延迟、吞吐和运行成本

### 2.1　单请求部署延迟

同机 0 号 {tm['protocol']['device']}，FP32 权重、BF16 autocast、关闭 CUDA Graph。每档预热 25 次，CUDA Event 计时 100 次。输入为已在设备上的双视图、状态、缓存文本及初噪声。计时从 VAE 编码到输出物理坐标动作张量，包含一次视觉预填和 N 次动作去噪，不含网络、输入搬运和仿真。各分项为均值，单位 ms，显存为该进程峰值分配 / 预留，单位 GiB。

{table(['配置','K/N','动作块','视觉','动作总计','每步动作','总均值','P50','P95','最大','显存'],[latency_row(k) for k in lat])}

每档每次规划都执行 30 个视觉块。M1 的动作块数为 N×[30+10×(K−1)]。官方 E 的动作核心结构不同，表中 K 对应其自身的 Kₐ。E1b 相对 K=1 的 N=7 和 N=6 分别相差 16.32 和 38.38 ms，因此按预定规则只对 N=7 做 2,000 局评测。E1d_N6 只有实测延迟，B0_N2 的成功率使用历史结果。E1c 比 E1a 多 19.07 ms，比 E1b 少 73.16 ms。E1c 与 B0_N5 相差 7.13 ms，成功率仍低 20.15 个百分点。

### 2.2　整轮闭环吞吐

8 张卡按配置顺序执行，每卡 1 个常驻服务和 4 个环境。任务整体分片，每个服务只运行一种模型和 K/N 组合。动态合批上限 4，最长等待 15 ms。下表计入服务启动、仿真、队列、任务分片和尾部等待。时间均为北京时间，跨午夜的起止日期单独列出。

{table(['配置','开始','结束','分钟','局/分','规划请求','规划/秒','实际平均批量'],[runtime_row(k) for k in MAIN],3)}

单卡固定 batch=4 的独立测速为每秒规划请求数，和上表的八卡混批吞吐分列。

{table(['配置',*list(b4)],[['请求/秒',*[f"{v['requests_per_s']:.2f}" for v in b4.values()]]])}

B0_N5 共执行 {r['results']['B0_N5']['steps']:,} 个控制步，E1b 共执行 {r['results']['E1b']['steps']:,} 步。较多失败局跑满上限，使 E1b 的规划请求增加 {r['results']['E1b']['planning_requests']/r['results']['B0_N5']['planning_requests']-1:.1%}。共享显卡负载也会影响整轮用时，因此不能把墙钟比值当成单请求延迟比。

## 3　Long 失败与跨套件差距

E1b 相对 B0_N5 在 Spatial、Object、Goal、Long 分别少 48、125、83、208 局。Long 占总缺口的 {208/464:.1%}，和 Object 合计占 {333/464:.1%}。Long 的 10 个任务均落后于 B0_N5。单任务最大的差距还包括 Goal 0「打开中间抽屉」的 10/50 对 50/50，以及 Object 7「牛奶放入篮子」的 16/50 对 50/50。

### 3.1　Long 各任务成功数

每格分母为 50，任务 ID 从 0 开始。最后两列分别固定 N 和固定 K。完整英文任务名、百分比和失败初态列表见 `failure_analysis_long.md`。

{long_table(ev)}

同为 N=5 时，K=2 相对 K=1 的 Long 任务有 3 个提高、6 个降低、1 个持平。固定 K=2 将 N=5 调为 4 后，8 个提高、1 个降低、1 个持平。E1b 在任务 8 只有 6/50 成功，任务 1 与任务 0 分别为 18/50 和 17/50。这三个任务合计贡献 Long 相对 B0_N5 的 93 局缺口。

### 3.2　失败局和指令

{failure_table(ev)}

全部 Long 失败都到达 700 步。表内按失败局等权平均，只使用发给环境的动作和公开结束信号。各组失败初态构成不同，因此另做下列等长比较。

{action_section(r)}

E1b 在 {r['results']['E1b']['steps']*6:,} 个实际连续指令标量中，有 {r['results']['E1b']['outside_six']} 个绝对值超过 1，B0_N5 为 {r['results']['B0_N5']['outside_six']} / {r['results']['B0_N5']['steps']*6:,}。这里统计环境接收的指令，尚未经过环境内部物理边界处理。五组均未出现零值夹爪命令。日志没有显示大范围超界，少数超界发生的时机仍需逐局检查。""")

    def tp(i):
        x=m[f't{i+1}']
        d=x['delta2']
        vc=x['velocity_correction']
        return [f"{diag['times'][i]:.0f}",*[f"{z[key]:.3%}" for z in (d,vc) for key in ('mean','p50','p90')],
                f"{x['K1_fm']['mean']:.6f}",f"{x['K2_fm']['mean']:.6f}"]
    def errrow(k):
        y=m['ode_final']
        return [k,*[f"{y[k+'_'+kind+'_'+err]['mean']:.7f}" for kind in ('translation','rotation','gripper') for err in ('l1','mse')]]
    def skiprow(i):
        data=m[f'skip_{i}']
        return [i,f"{data['relative_velocity_l2']['mean']:.3%}",f"{data['fm_increase']['mean']:+.7f}"]
    q=beta['quantiles']
    out.append(f"""## 4　循环机制探针

**IN_DIST_PROBE，训练分布内诊断。** 数据没有独立验证集。每条指令选取两个固定、无 padding 的窗口，共 80 个，训练时均保留。仅在最终 EMA 上只读前向。诊断固定 N=5，不使用闭环成功信号选点。以下数值不能当作留出集泛化结果。

### 4.1　第二轮修正和离线 FM

沿 K=2 的 ODE 轨迹，在同一动作输入和相同时间计算两路速度。δ₂ 是第 20 层混合后隐状态相对第一轮的 L2 变化，速度修正以第一轮速度范数为分母。两项分母均加 1e−8。FM 列使用真实示范与相同噪声构成的直线插值轨迹，表内为有效维度的未加权均方误差。时间使用训练代码的 0–1,000 刻度。

{table(['t','δ₂ 均值','P50','P90','速度修正均值','P50','P90','K=1 FM','K=2 FM'],[tp(i) for i in range(5)])}

五个时间点等权平均的 FM 下降 {pm['K1_fm']-pm['K2_fm']:.6f}。按训练中的时间权重分别计算再对五点取均值，K=1 与 K=2 为 {pm['K1_fm_weighted']:.6f} 和 {pm['K2_fm_weighted']:.6f}。在最后一个时刻 t=200，K=2 未加权误差略高。δ₂ 从首步的 4.41% 降至末步的 2.00%，说明循环在改变隐状态，实际速度变化仅约 1%–1.5%。

### 4.2　完整 ODE 后的动作误差

两路从同一噪声独立积分，最后恢复物理动作坐标，与真实示范逐维比较。平移和旋转分别对各自三维平均，夹爪统计 0/1 坐标中的连续预测，未做环境二值化。

{table(['分支','平移 L1','平移 MSE','旋转 L1','旋转 MSE','夹爪 L1','夹爪 MSE'],[errrow(k) for k in ('K1','K2')])}

K=2 的六项误差均稍低。离线窗口固定观测，闭环会把动作执行后的新观测送回策略。这些小幅离线改进没有在固定 N=5 的逐局检验中表现为成功率提升。

### 4.3　参数与第二轮逐层丢弃

最终 EMA 的 β₂ 均值 {beta['mean']:.6f}，标准差 {beta['std']:.6f}，最小 / 最大值 {beta['min']:.6f} / {beta['max']:.6f}。P05、P25、P50、P75、P95 依次为 {'、'.join(f'{x:.6f}' for x in q.values())}。‖A_re‖_F = {params['A_re']:.6f}，‖B_re‖_F = {params['B_re']:.6f}，‖e₂‖₂ = {params['e2']:.6f}。出口混合系数仍接近初值 0.5，再入矩阵和轮次偏置已偏离零。

仅在离线诊断时，每次单独略过第二轮的一层，第一轮和第 21–30 层保留。在同一条真实动作插值轨迹上与完整 K=2 相比，按 80 个窗口与五个时刻求均值，按 FM 增量降序排列。

{table(['第几层（从 1 起）','速度相对 L2 变化','FM 增量'],[skiprow(i) for i in diag['rank_by_mean_fm_increase']])}

十层单独丢弃均使平均 FM 增大。第 19、16、20 层最敏感，第 14、12 层扰动较小。即使最小增量也高于完整第二轮相对 K=1 的平均 FM 改进，不宜据此直接认定某层可以安全跳过。正式评测始终按固定 K 执行。""")

    st=gate['data']
    a=r['accepted']
    tail=read(C/'tail_speed.json')
    lr=a['last_1000_logged_means']
    init=s['initialization']
    def epoch_row(x):
        return [x['epoch'],*[f"{x[y]:.5f}" for y in ('loss_total','loss_k1','loss_k2','grad_norm')],
                f"{x['delta2_batch']:.3%}",f"{x['beta2_mean']:.6f}",f"{x['norm_B_re']:.4f}",f"{x['norm_e2']:.4f}"]
    out.append(f"""## 5　训练与验收

### 5.1　模型和目标

使用 [Wan-AI 官方 Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) 全部 30 个独立视觉块。视觉宽度 1,536，FFN 8,960。30 个独立动作块的宽度为 512，FFN 2,048。动作层权重按同编号 Wan 层插值并按输入宽度缩放，动作输入输出和本体接口按种子 42 新建。没有加载旧策略或旧优化器。M1 共 {init['M1']['total']:,} 个参数，可训 {init['M1']['trainable']:,} 个，循环新增 {init['M1']['by_module']['loop']:,} 个。视觉及动作专家以示范动作 FM 联合微调。固定 VAE 和 UMT5，冻结不连至动作损失的视觉末层分支和视频生成头。

每个观测做一次视觉前向，缓存每层投影后的 K、V，K 已经过归一化和 RoPE。动作在联合注意力中读取同编号视觉 KV 和动作自身 KV，文本与本体经交叉注意力进入。第一轮运行动作第 1–20 层。第二轮入口为 `h10 + B_re A_re RMSNorm(h20)`，复用第 11–20 层，在相同的动作位置与噪声时间下读同层视觉 KV。仅第二轮中段的 3,072 维时间条件加入 e₂。出口为 `h20 + sigmoid(b₂) ⊙ (第二轮输出 − h20)`。两个分支的第 21–30 层均使用原始时间条件。

初始 A_re 为 128×512 的随机矩阵，B_re、e₂ 和 b₂ 初始化为零，β₂ 初值为 0.5。K 指每个去噪步中这十层的总执行次数。K=1 执行 30 个动作块，K=2 执行 40 个，两档推理各只解码一个后段。训练时两个后段沿 batch 维合批，监督权重为 0.4 / 0.6，完整反传。没有教师蒸馏、视频预测损失或额外训练的路由模块。本版没有受训的 K≥3 接口。

### 5.2　数据、坐标与训练预算

LIBERO-fastwam LeRobot v3.0，路径 `{stats['path']}`。四个 train 分片共 {stats['episodes']:,} 条示范、{stats['sample_count']:,} 个有效原始帧。每帧只计一次，以 FP64 计算总体均值和标准差，排除填充和评测数据。动作第 0–5 列及本体全部 8 列使用 `z=(x−μ)/max(σ,10⁻⁶)`。本体最后两列为连续夹爪关节位置，无触发方差下限的列。动作第 6 列保持二值，训练编码 2g−1，反变换后按 sign(1−2g) 转成环境命令，0.5 对应 0。连续归一化动作不做中间限幅。

令 u 在 [0,1) 均匀采样，时间输入为 1,000u。以标准化后的目标动作 a_z 和标准高斯 ε 构造 `xᵤ=(1−u)a_z+uε`，速度目标为 `ε−a_z`，不对速度或高斯噪声再做位置标准化。FM 按有效动作掩码和仓库时间权重计算。推理从 u=1 到 0 做 N 次 Euler 更新，完成积分后仅执行一次逆变换。

按更新预算训练 10 轮、每轮 2,170 步。8 卡 × 每卡微批 8 × 累积 2 = 全局 128。每轮末批有 81 个真实窗口，余下 47 个位置由掩码排除，未丢弃尾部数据。固定种子 42，按轮次生成样本排列。fused AdamW 使用 β=(0.9,0.95)、ε=1e−8、权重衰减 0.01、梯度裁剪 1。峰值学习率 3e−5，前 651 步预热，余弦衰减至峰值的 1%。EMA 衰减为 min(0.999, (step−1)/(step+9))。

### 5.3　门禁与实测性能

- Gate 0 和 Gate 1 均通过。全量 FP32 正反变换最大误差为动作 {st['action']['max_abs_error']:.3g}、本体 {st['state']['max_abs_error']:.3g}。近零方差、padding、夹爪符号和四类统计绑定异常均通过测试。
- 初始化时，全宽 FP32 下 K=1、K=2 相对 M0 的输出最大差均为 0。第 15 层视觉 KV 收到来自两分支的非零梯度。首次反传 ‖grad(B_re)‖={fp['backward_1']['grads']['B_re.weight']:.6f}、‖grad(e₂)‖={fp['backward_1']['grads']['e2']:.6f}，一次临时更新后 ‖grad(b₂)‖={fp['backward_2']['grads']['b2']:.4g}。测试权重未带入正式训练。
- 早期关闭激活重计算的试跑遇到显存不足，后续通过的 100 步试跑与正式训练启用重计算。通过试跑的最低显存余量为 {measured['min_free_gib']:.2f} GiB。M1 试跑 {measured['step_s']:.3f} 秒/步，较取消前保留的 M0 试跑 {dry['retired_dense_dry_run']['step_s']:.3f} 秒/步慢 {dry['slowdown']:.2%}。微批 8 的后段合批和串行实测分别为 {tail['packed_ms']:.2f}、{tail['serial_ms']:.2f} ms，FP32 最大差 {tail['fp32_max_error']:.3g}。
- 正式训练开启 BF16 AMP、TF32、SDPA、融合 AdamW 和优化器状态分片。DDP 首微批 `no_sync()`，仅第二个微批同步梯度，关闭未用参数搜索，启用桶视图。每个微批视觉各层 KV 投影一次，两个动作分支共享。每卡 2 个数据加载进程，最大数据等待占比 {f['max_data_wait']:.3%}。
- 北京时间 {local(t['start'])} 启动训练，{local(t['ema'])} 导出完成。训练计时 {f['total_wall_s']/3600:.3f} 小时，含周期性保存，最后导出与校验另计。实测平均 {f['total_wall_s']/STEPS:.3f} 秒/步，峰值分配 / 预留为 {max(x['peak_alloc_gib'] for x in f['device_metrics']):.2f} / {f['peak_reserved_gib']:.2f} GiB。共享负载导致阶段性减速，训练完整跑满 {f['step']:,} 步。

### 5.4　逐轮趋势

{table(['轮次','总损失','K=1','K=2','梯度范数','δ₂','β₂','‖B_re‖','‖e₂‖'],[epoch_row(x) for x in r['epochs']])}

表内为第 1 步及每 10 步记录值的分轮均值，含 {a['rows']:,} 条日志。所有数值有限，各行总损失均与两分支的 0.4 / 0.6 加权和一致。最后 1,000 步日志平均总损失为 {lr['loss_total']:.6f}，两分支为 {lr['loss_k1']:.6f} 和 {lr['loss_k2']:.6f}。训练损失后期趋平。单一训练种子和分布内探针不足以判定泛化误差来源。""")

    out.append(f"""## 6　如何据此决定下一轮

1. **先补缺失的 K=1、N=4 对照。** 固定本轮 EMA、动作初噪声与 2,000 个初态，与 E1c 逐局配对。这样才能判断 N=4 时重复中间十层是否仍有价值。暂缓扩展 K=3 或动态跳层。
2. **优先复核从观测到执行的整条路径。** 在相同输入上逐项核验相机翻转及缩放、首帧潜码分布、本体姿态表示、连续动作幅值与夹爪符号。围绕 Goal 0、Object 7、Long 8/1/0，在相同规划边界比较前一块的未执行预测与新块开头。边界差异已在 K=1 出现，单独调整二轮再入不能覆盖全部问题。该建议只涉及后续诊断，本轮未加跨块平滑。
3. **把配方差距和结构收益分开测。** 待接口核对后，若要回答最初的 Dense-30 问题，需要同初始化、预算与数据顺序的独立 M0。再分别对照归一化、视觉训练状态和监督目标。现有官方 E 与 R05 C 可定位落差，无法充当上述单变量对照。

## 7　交付、核验与复现

实验根目录 `{OUT}`。基于仓库起点 `90abcd412fb41598a4292b3224ef90a0bcf3a873`。保留开工前的工作树记录和旧版报告。仅 M1 做了正式训练。没有按任务选择权重，没有因中间得分更换配置或重跑正常失败。

**权重与统计量**

{table(['对象','路径','SHA256'],[
    ['Wan 原始权重',f'`{DIT}`',f'`{SHA}`'],
    ['初始化快照','`weights/initial.pt`',f"`{init['init_sha256']}`"],
    ['M1 原始断点、EMA 与优化器','`training/M1/latest.pt`',f"`{f['raw_sha256']}`"],
    ['M1 评测 EMA','`training/M1/ema.pt`',f"`{f['ema_sha256']}`"],
    ['M1 统计文件','`stats_zscore.json`',f"`{s['stats_file_sha256']}`"],
    ['官方 E',f"`{s['official']['path']}`",f"`{s['official']['sha256']}`"],
    ['官方统计文件',f"`{s['official']['stats']}`",f"`{s['official']['stats_sha256']}`"]
],3)}

统计量内容摘要为 `{s['stats_sha256']}`，按去除自身摘要字段的规范 JSON 计算，区别于上表的文件字节摘要。两种摘要和统计量原文均绑定到 M1 权重。导出 EMA 的 {a['tensors']:,} 个张量与最后原始断点中的 EMA 逐一相等，优化器步数为 21,700。四组 M1 配置的计划文件均指向同一 SHA256。

**验收范围**

- 重新读取本轮 {r['evaluation_sqlite']} 个 SQLite、{r['evaluation_sqlite']} 份逐任务 JSON 和两张 CSV，覆盖 {r['evaluation_episodes']:,} 局。另对 R05 C 的 40 个数据库和 2,000 局历史记录复核配对。全部比较的未匹配数为 0。
- 复核 {r['action_steps']:,} 个控制步的动作序列、形状、有限性与逐局 SHA256，核对每 10 步规划位置、参数、批大小和运行卡号。五组均使用物理卡 0–7，基础设施错误 0，失败均保留。重新计算单请求和固定批的 {r['timing_rechecked']:,} 条 CUDA Event 计时统计。
- 首 30 分钟监控通过，后续按 1,800 秒巡检，另有阶段切换记录。共 {r['periodic_checks']} 条定时巡检。B0_N5 完成后原调度器沿用训练显存门槛而等待。只在没有评测子进程时交接调度器，随后使用 20 GiB 和实测预留峰值加 10 GiB 中较高的启动门槛。没有回滚训练或重复 B0_N5。详情见 `checks/evaluation_handoff.json`、`logs/baseline/` 和 `logs/events.jsonl`。

**文件索引**

|内容|相对实验根目录的文件|
|:---|:---|
|总表、补充配对和行为统计|`summary_metrics.json`，主分析在 `paired`，补充分析在 `review`|
|结构、环境、训练验收|`audit_architecture.md`、`zscore_check.json`、`checks/training_acceptance.json`、`checks/delivery.json`|
|训练曲线与历史日志|`train_metrics.csv`、`logs/train_M1.log`、`logs/monitor.jsonl`、`logs/watch.jsonl`、`logs/controller.log`|
|部署基准与闭环|`latency_benchmark.json`、`logs/timing_*.json`、`plans/`、`recordings/`、`results/`|
|40 任务、2,000 初态、循环诊断|`per_task_results.csv`、`per_episode_pairing.csv`、`probes_loop_diagnostics.json`、`failure_analysis_long.md`|
|代码与复现|`code_diff.patch`、`reproduce_commands.sh`、`src/`、`review/`|

在实验目录执行 `bash reproduce_commands.sh verify` 可重查记录、权重、报告和交付摘要，使用 CPU，不启动训练或评测。`bash reproduce_commands.sh --help` 列出分阶段复现入口。保留现有结果，在独立干净副本中复现训练。主报告与 `{OUT.parent}/RETURN.md` 字节一致。""")
    return '\n\n'.join(out)+'\n'

def long_table(ev):
    names=['字母汤罐和番茄酱放入篮子','奶油奶酪和黄油放入篮子','开炉并放上摩卡壶','黑碗放进底层抽屉并关好',
           '两只杯子分别放在左右盘子上','书放进收纳架后格','白杯放到盘中，布丁放在盘右侧','字母汤罐和奶油奶酪放入篮子',
           '两只摩卡壶放上炉灶','黄白杯放进微波炉并关门']
    titles=[*MAIN,CONTROL]
    rows=[]
    for i,n in enumerate(names):
        w={k:ev[k]['suites'][SUITES[-1]]['per_task'][i] for k in titles}
        rows.append([f"{i} · {n}",*w.values(),f"{w['E1b']-w['E1a']:+d}",f"{w['E1c']-w['E1b']:+d}"])
    return table(['Long 任务',*titles,'E1b−E1a','E1c−E1b'],rows)

def failure_table(ev):
    rows=[]
    for c in (*MAIN,CONTROL):
        f=ev[c]['fails_long']
        assert all(i['steps']==700 for i in f)
        rows.append([c,len(f),*[f"{sum(x[k] for x in f)/len(f):.6f}" for k in ('translation_l2','rotation_l2','second_diff_mse','switches')]])
    return table(['配置','失败局数','平移幅值','旋转幅值','抖动','夹爪切换次数'],rows)

def detailed_long(s):
    # Derive the same full list from action-checked episode records, with the matched comparison up front.
    names={v['task']:v['language'] for v in read(C/'task_inputs.json')['tasks'] if v['suite']==SUITES[-1]}
    ev=s['evaluations']
    titles=[*MAIN,CONTROL]
    summary=[[f"{i} · {names[i]}",*[f"{ev[k]['suites'][SUITES[-1]]['per_task'][i]*2}%" for k in titles]] for i in range(10)]
    details=[[c,x['task'],x['init'],x['steps'],*[f"{x[k]:.7g}" for k in ('translation_l2','rotation_l2','second_diff_mse')],x['switches']] for c in titles for x in ev[c]['fails_long']]
    return '\n\n'.join([
        '# LIBERO-Long｜逐任务成功率、配对行为及失败清单',
        '每格 50 局。B0_N5 为官方 LoopedWAM-E，E1a、E1b、E1d、E1c 分别为同一份 M1 EMA 的 (K,N) = (1,5)、(2,5)、(1,7)、(2,4)。R05 C 仅作跨代参考。全表按任务 ID 和初态编号排列。',
        table(['Long 任务',*titles],summary),
        '## 按失败局统计',
        '各组均跑满 700 控制步后计失败，不含起始 30 步稳定动作。各局等权，仅使用公开结束信号和送往环境的策略动作。平移与旋转列分别为三维命令 L2 逐步均值，抖动为前六维动作二阶差分均方。夹爪切换次数按相邻命令变化计数。',
        failure_table(ev),action_section(s['review']),'## 失败清单',
        f'共 {len(details):,} 条，含 R05 C 历史失败。每条原始记录可按配置、任务和初态从 per_episode_pairing.csv 追溯。',
        table(['配置','任务','初态','步数','平移幅值','旋转幅值','抖动','夹爪切换'],details)
    ])+'\n'
