"""Rebuild the manuscript tables from accepted data without performing any new inference."""
from acceptance import *
import io
from timeline import build
from progress import update

def records(name):
    return {x['case']:x for x in rows(name)}
def csv_file(name,seq):
    s=io.StringIO(newline='')
    out=csv.DictWriter(s,list(seq[0]),lineterminator='\n')
    out.writeheader();out.writerows(seq)
    write(R/name,s.getvalue())
def join(l):
    return '、'.join(l) or '无'
def table(cols,seq):
    def line(x):return '|'+'|'.join(str(z) for z in x)+'|'
    return '\n'.join([line(cols),line(['---']+['---:']*(len(cols)-1)),*(line(x) for x in seq)])+'\n'
def two(v):return 'NA' if v in ('NA',None,'') else f'{float(v):.2f}'
def change(v):return 'NA' if v in ('NA',None,'') else f'{float(v):+.2f}'
def pval(v):
    from decimal import Decimal
    return f'{Decimal(v):.5g}'
def report():
    check=read(C/'acceptance.json')
    assert check and check['status']=='PASS'
    for path,h in check['signatures'].items():assert digest(D/path)==h,path
    for h,k in [('rev_stats','tables'),('bench','files')]:
        for name,v in read(C/(h+'.json'))[k].items():
            assert digest(R/(name if name.endswith('.csv') else name+'.csv'))==v,name
    P=read(A/'paths.json')
    order=list(read(A/'comparisons.json')['calls'])
    F=read(A/'frozen.json')
    bm=read(C/'bench.json')
    S=records('summary')
    B=records('b1')
    raw=records('latency_decomposition')
    module={(int(r['batch']),r['case'],r['module']):r for r in rows('module_latency')}
    pairs={(r['left'],r['right'],r['scope']):r for r in rows('paired')}
    tp={(r['left'],r['right'],r['scope']):r for r in rows('paired_time')}
    bat={(r['case'],r['reference']):r for r in rows('b1_paired')}
    timeline=build()
    q=lambda k:float(S[k]['success_pct'])
    t=lambda k:float(B[k]['mean_ms'])
    a=lambda k:float(raw[k]['action_ms'])
    ref=lambda k:'F60' if P[k]['N']==2 else 'F150'
    pct=lambda k:100*(1-P[k]['action_blocks']/P[ref(k)]['action_blocks'])
    speed=lambda k:t('F150')/t(k)
    ms=lambda k,m:float(module[1,k,m]['mean_ms'])
    mode=lambda k:'S24 分散' if k=='S36' else 'D15 部分' if k=='P75' else '全深度' if k==ref(k) else '整轮'
    pareto=lambda k:not any(q(x)>=q(k) and t(x)<=t(k) and (q(x)>q(k) or t(x)<t(k)) for x in order)
    curve=sorted([k for k in order if pareto(k)],key=t)
    score=[];tiers=[];main=[];views=[]
    for k in order:
        b=B[k];s=S[k];r=ref(k)
        grade=[];uncertain=[]
        for name,(floor,mul) in F['targets'].items():
            meets=q(k)>=floor and speed(k)>=mul
            crosses=float(b['speed_vs_F150_lo'])<mul<=float(b['speed_vs_F150_hi'])
            if meets:grade.append(name)
            if crosses:uncertain.append(name)
            tiers.append(dict(case=k,target=name,required_success_pct=floor,required_speed=mul,success_pct=q(k),
                speed=speed(k),speed_lo=b['speed_vs_F150_lo'],speed_hi=b['speed_vs_F150_hi'],point_meets=meets,speed_interval_crosses=crosses))
        score.append(dict(case=k,method=mode(k),N=P[k]['N'],depths=' '.join(P[k]['modes']),calls=int(s['action_blocks']),
            skip_pct=pct(k),success_pct=q(k),Long=int(s['Long']),episode_mean_s=s['episode_mean_s'],
            planning_mean_s=s['planning_mean_s'],B1_ms=t(k),B1_speed=speed(k),B1_speed_same_N=t(r)/t(k),
            achieved=join(grade),speed_crossing=join(uncertain),nondominated=pareto(k)))
        main.append([k,'R10F' if k=='F150' else 'R14A' if k in F['references'] else '新跑',
             ' '.join(v.removeprefix('D') for v in P[k]['modes']),int(s['action_blocks']),
             *[s[name] for name in ('Spatial','Object','Goal','Long')],f"{s['success']} ({q(k):.2f}%)",
             two(t(k)),two(b['p95_ms']),f"{t(r)/t(k):.3f}×",f"{speed(k):.3f}×",two(s['episode_mean_s']),two(s['planning_mean_s'])])
        x=dict(case=k,reference=r,method=mode(k),skip_pct=pct(k),step_budget_delta_pp=q(r)-q('F150'),
            skip_delta_pp=q(k)-q(r),total_delta_pp=q(k)-q('F150'),
            realized_skip_pct=100*(t(r)-t(k))/t(r),realized_total_pct=100*(t('F150')-t(k))/t('F150'),
            mean_requests=float(s['requests_per_episode']),d_requests=float(s['requests_per_episode'])-float(S[r]['requests_per_episode']),
            projected_serial_b1_s=t(k)*float(s['requests_per_episode'])/1000,
            observed_cumulative_b4_s=float(s['planning_mean_s']))
        views.append({**x,**raw[k]})
    csv_file('goals.csv',tiers)
    csv_file('frontier.csv',score)
    csv_file('budget.csv',views)
    primary=pairs['S36','P36','all']
    scope=lambda x:f"{change(x['delta_pp'])} pp [{two(x['ci_low_pp'])}, {two(x['ci_high_pp'])}]"
    state='显著高于' if float(primary['mcnemar_p'])<.05 and int(primary['net'])>0 else '显著低于' if float(primary['mcnemar_p'])<.05 else '未显著区别于'
    lines=['# LooSkip R14B｜F5 静态跳层与去噪计算分配',
        f"**COMPLETE · 13/13 组 · 26,000 局**　新跑 20,000 局，验签复用 6,000 局。B1 同场 120 轮，B1/B4 分项 {bm['profile_B1_rounds']}/{bm['profile_B4_rounds']} 轮。北京时间 {timeline['total']['end_bjt']} 完成验收。",
        f"**主检验**　S36 {state} P36。差 {scope(primary)}，仅 S36 成功 {primary['W']} 局，仅 P36 成功 {primary['L']} 局，双侧精确 p = {pval(primary['mcnemar_p'])}。",
        '四套件各 500 局，总计每路 2,000 局。B1 为毫秒，整局与累计规划为每局平均秒数，均含失败。路径按调用先后列出，数字为 D 深度，S24 单列。两列倍数均为同轮参照总均值除以候选总均值。',
        table(['路径','来源','逐步路径','调用','Spatial','Object','Goal','Long','总成功','B1 均值','p95','同 N','对 F150','整局','规划'],main)]
    verdict=D/'review/interpretation.md'
    if verdict.exists():lines.append(verdict.read_text())
    lines+=['## 分散跳块与整轮分配',
      'S36 和 P36 的第一步均为 D12，第二步入口相同。第二步都调用 24 块，每个共享核心全规划各执行 4 次。S24 调整了物理块出现的轮次及其视觉 K/V 来源，两种影响在本对照中无法分离。P90、P90-B 与 U90 各执行每个核心 10 次。',
      '只有 S36 − P36 的总体 2,000 对按双侧 0.05 判断。Long 与其他比较均为探索性，未显著不能判等效。表中 pp 为百分点，W 和 L 依次为仅左、仅右成功。95% 区间按每个任务内的成对初态重抽 10,000 次，PCG64 统计种子 1420261224。',
      table(['左 − 右','全量 W/L','全量差和区间','p','Long W/L','Long 差和区间','Long p'],
        [[x+' − '+y,f"{u['W']}/{u['L']}",scope(u),pval(u['mcnemar_p']),f"{v['W']}/{v['L']}",scope(v),pval(v['mcnemar_p'])]
         for x,y in read(A/'comparisons.json')['contrasts_ordered'] for u,v in [(pairs[x,y,'all'],pairs[x,y,'Long'])]]),
      '逐任务、四套件、Long 2/4/6/8 以及共同成功和共同失败见 [完整配对](results/paired.csv)。每个配对核对任务、初态、稳定状态、首帧、波槽及协议，完整分母参与检验。动作改变后的观测允许自然分叉。']
    lines+=['## 去噪步数和跳层分别节省多少',
      f"全深度 F150 → F60 的 B1 均值节省 {two(t('F150')-t('F60'))} ms，其中独立插桩动作段节省 {two(a('F150')-a('F60'))} ms，成功率变化 {change(q('F60')-q('F150'))} pp。这里包含原生时间网格和 d 的联动。",
      'N=2 每行先从 F150 到 F60，再从 F60 到候选。N=5 直接对 F150。节省为参照减候选，正数表示更快。毫秒差相加，倍数相乘。成功率变化为候选减参照。动作调用削减分母为同 N 全深路径。',
      table(['路径','类型','调用削减','减步 ms','跳层 ms','同 N 降幅','总省 ms','减步动作 ms','跳层动作 ms','减步 pp','跳层 pp','总差 pp'],
         [[v['case'],v['method'],f"{v['skip_pct']:.0f}%",two(v['step_budget_saved_ms']),two(v['skip_saved_ms']),f"{v['realized_skip_pct']:.1f}%",two(v['total_saved_ms']),two(v['step_budget_action_saved_ms']),two(v['skip_action_saved_ms']),change(v['step_budget_delta_pp']),change(v['skip_delta_pp']),change(v['total_delta_pp'])] for v in views]),
      'F60 和 U60 都执行 60 次动作块，比较涉及两步深算、五步浅算、时间网格和步长。P75 同时改变分配和部分块身份。只有 P75、S36 含轮内删块。其他跳层项均只删整轮。',
      '[分解数据与各段倍数](results/budget.csv) · [同步 B1](results/b1.csv) · [逐轮顺序、设备和时钟](results/b1_rounds.csv) · [配对节省、方向、区间和中位数比](results/b1_paired.csv)']
    lines+=['## 同场延迟、瓶颈与规划次数',
      '同一次请求的视觉只算一次。视觉列不含 VAE。动作列含投影和实际执行的块，步长条件及求解器另记。其余列等于插桩总时间扣掉动作、视觉和 VAE。括号为各自占插桩总时间的比例。无插桩 B1 单列，插桩差为插桩减无插桩。',
      table(['路径','动作 ms','视觉 ms','VAE ms','其余 ms','插桩差 ms','每局请求','对同 N 请求差','对同 N 累计规划差 s'],
        [[k,*[f"{ms(k,m):.2f} ({ms(k,m)*100/ms(k,'total'):.1f}%)" for m in ['action','vision','vae','other_excluding_action_vision_vae']],
          change(ms(k,'total')-t(k)),two(v['mean_requests']),change(v['d_requests']),change(float(S[k]['planning_mean_s'])-float(S[ref(k)]['planning_mean_s']))] for v in views for k in [v['case']]]),
      f"计时设备为 {bm['device']}，UUID {join(bm['uuid'])}。每卡每路预热至少 20 次。120 个稳定首帧来自每任务的 0、17、34 号初态。每轮 13 路轮转起点、正逆交替，未删慢样本。计时从本地预处理前同步开始，到环境动作回到 CPU 后同步结束。包含缓存文本查找，分词及文字编码预计算。一次性准备成本在会话日志中。B4 的模块耗时为整批毫秒。",
      '主时延不插桩。模块另用同流事件和 CPU 单调时钟回放，保留插桩扰动。共享负载可能影响同轮顺序和区间，B4 含环境与等待且各组运行时段不同。不能把累计规划时间的变化直接解释为模型加速。',
      '[计时说明](review/timing.md) · [分项摘要](results/timing.md) · [B1 与 B4 模块](results/module_latency.csv) · [逐步动作](results/action_steps.csv) · [插桩扰动](results/profile_overhead.csv) · [原始回放](results/bench_raw/)']
    lines+=['## 部署目标和非支配路径',
      '以同场 B1 均值最小、全量成功率最高为两个目标。非支配路径按延迟从低到高排列。Long 与整局耗时列作补充。',
      table(['路径','B1 ms','总成功率','Long /500','整局 s','对 F150 倍数 [95%]'],
            [[k,two(t(k)),two(q(k))+'%',S[k]['Long'],two(S[k]['episode_mean_s']),f"{speed(k):.3f} [{float(B[k]['speed_vs_F150_lo']):.3f}, {float(B[k]['speed_vs_F150_hi']):.3f}]"] for k in curve]),
      table(['目标','成功率下限','速度下限','点估计均达标','成功率达标且速度区间跨线'],
         [[target,str(p)+'%',f'{m}×',join([d['case'] for d in tiers if d['target']==target and d['point_meets']]),
           join([d['case'] for d in tiers if d['target']==target and d['success_pct']>=p and d['speed_interval_crosses']])]
          for target,(p,m) in F['targets'].items()]),
      '速度区间按同轮重抽 10,000 次，统计种子 14071224。目标只用于判读，未用于选组、停跑或调参。[全部路径](results/frontier.csv) · [分档判定和速度区间](results/goals.csv)']
    lines+=['## 整局、设备与资源时间线',
      '整局从稳定后进入首次规划前到该槽实际终止，排除之后占位。单请求含仍活跃槽的等待和传输。按任务合并规划秒数再除以总请求数。下表时间差均为左减右，负数表示更快。共同成功分母随对照变化。',
      table(['对照','配对数','整局差 s','规划差 s','请求差','共同成功数','成功整局差 s','成功规划差 s','成功请求差'],
        [[x+' − '+y,z['n'],*[change(z['all_'+m]) for m in ('episode_delta_s','planning_delta_s','requests_delta')],z['common_success'],
          *[change(z['common_'+m]) for m in ('episode_delta_s','planning_delta_s','requests_delta')]]
          for x,y in read(A/'comparisons.json')['contrasts_ordered'][:13] for z in [tp[x,y,'all']]]),
      '[逐任务 520 行](results/per_task_time.csv) · [整局宽表](results/task_episode_mean_s.csv) · [规划宽表](results/task_planning_mean_s.csv) · [成功率宽表](results/task_success_pct.csv) · [分套件及 Long 诊断](results/scope_times.csv) · [全部配对耗时](results/paired_time.csv)',
      table(['路径','净计分 s','首末波 s','实局/h','GPU 卡时 h','占位率','整批均值 ms','平均请求 ms','峰值 GiB','设备利用率'],
        [[k,two(s['net_execution_s']),two(s['full_elapsed_s']),two(s['episodes_per_hour']),two(float(s['gpu_active_s'])/3600),f"{100*float(s['padding_fraction']):.1f}%",
            two(s['batch_mean_ms']),two(s['request_mean_ms']),two(s['peak_GiB']),two(s['util_mean_pct'])] for k in order for s in [S[k]]]),
      '净计分取已接纳波时间区间并集，实局/h 用净计分时间，GPU 卡时按 UUID 分别取并集后求和。历史组保留原时段。利用率为设备监测的采样均值，零读数不代表没有计算。实际占用另见 [设备台账](results/gpu_time.csv) 与 [波台账](results/wave_devices.csv)。',
      table(['阶段','北京时间开始','结束','墙钟 s'],[[label,timeline[k]['start_bjt'] or '—',timeline[k]['end_bjt'] or '—',two(timeline[k]['duration_s'])]
        for label,k in [('准备至入口通过','preparation'),('历史重放与冷检','cold_and_replay'),('队列无驻留进程','waiting_without_resident'),('新增正式波','scoring'),('同场计时','timing'),('末次复核','audit'),('总计至验收','total')]]),
      '以上阶段允许重叠。队列无驻留进程包括领取资源和切换间隙。正式波不含加载和两次冷检。[时间线原始汇总](results/timeline.json) · [进程](logs/processes.jsonl) · [容量](logs/capacity.jsonl) · [恢复记录](results/infrastructure.csv)']
    incidents=D/'review/incidents.md'
    lines+=['## 证据与限制',
      f"唯一模型为 R10F 从 R09-F 续训至 10,850 步的 F5 合并 EMA，SHA256 `{F['sha256']}`。统计量 SHA256 `{F['stats_sha256']}`。环境与动作初噪均为 42，每次规划由独立 CPU 生成器重置并复制单份 1×8×7 FP32 高斯。历史未来视觉监督仅用于训练，本轮未加载其预测头、未重复注入 LoRA、未训练 Router 或更新权重。不能估计该监督的独立贡献，也不能外推多噪声鲁棒性。",
      '固定 H=E=8、Kv=4、视觉 30 层、FP32 权重和 BF16 autocast。B4 结束槽使用独立静态占位。每个新组两遍各 8 波冷启动共 64 局次均排除。F150 来自 R10F 经 R14A 复核的完整计分，缺少独立本体与显式视觉槽字段。沿原验收链核对稳定状态和双相机首帧，并在本轮对照真实槽位。F36 和 L30 的历史输入联合摘要含本体，由本轮本体摘要重建。每个历史组均重审 500 波并逐轨迹重放 8 波。',
      f"基础设施异常 {check['infrastructure_attempts']} 次，控制器记录 {check['controller_incidents']} 次异常。原始结果和恢复说明均保留。"+(incidents.read_text() if incidents.exists() else ''),
      '[验收](checks/acceptance.json) · [设计签名](plans/frozen.json) · [逐步时间与槽表](plans/paths.json) · [路径复核](review/paths.md) · [统计和历史证据](review/closed_loop.md) · [原始记录索引](results/index.csv) · [复现说明](review/runbook.md)']
    write(D/'RETURN.md','\n\n'.join(lines)+'\n')
    update()
    print('Report',digest(D/'RETURN.md'),curve)
if __name__=='__main__':report()
