"""Render measured B1 and the separate replay profiles. All times in ms."""
from benchio import *
def data(name):
    with (RES/name).open() as f:return list(csv.DictReader(f))
def num(a):return f'{float(a):.3f}'
def table(columns,rows):
    return ['','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(r)+' |' for r in rows]
def publish():
    a=data('b1.csv');b=data('latency_decomposition.csv')
    q=data('profile_overhead.csv')
    profile=data('module_latency.csv')
    z={(int(r['batch']),r['case'],r['module']):r for r in profile}
    sessions=set()
    samples=[]
    for phase in PHASES:
        for j in range(nr(phase)):
            t=read(target(phase,j))['record']
            sessions.add(t['session'])
            samples.append(t)
    setup=[read(RAW/'sessions'/s/'setup.json') for s in sorted(sessions)]
    lines=['# R14B 同场计时','',
      '部署 B1 每条路径 120 个真实输入，每个输入在同一卡上依次执行全部 13 路。每轮轮转一位，奇数轮反向。每进程、每形状、每路径至少 20 轮预热。没有按耗时删样本。',
      '', '速度是同轮 F150 总均值除候选总均值，正节省表示候选更快。对 120 轮等概率有放回重抽 10,000 次，每轮保留全部路径，报告速度比的百分位数区间。共享卡负载可能随时间变化，区间不能覆盖所有部署环境。正、反顺序位于不同输入上，方向分组仅用于敏感性检查。']
    lines+=table(['路径','均值','p50','p90','p95','样本标准差','快于 F150 轮数','速度及 95% 区间','中位数比','正序 / 逆序'],
      [[r['case'],*[num(r[k]) for k in ['mean_ms','p50_ms','p90_ms','p95_ms','std_ms']],r['faster_rounds_vs_F150'],
        num(r['speed_vs_F150'])+' ['+num(r['speed_vs_F150_lo'])+', '+num(r['speed_vs_F150_hi'])+']',
        num(r['median_ratio_vs_F150']),num(r['forward_speed_vs_F150'])+' / '+num(r['reverse_speed_vs_F150'])] for r in a])
    lines+=['','[每轮数据](b1_rounds.csv) · [部署时延](b1.csv) · [任意两路同轮配对比较](b1_paired.csv) · [输入及顺序](../plans/b1_inputs.json)','',
        '## 分离求解预算和跳层节省','',
        'N=2 先比较 F150 与 F60，再比较 F60 与各路径。第一段包含求解次数和步长条件的变化。N=5 直接对 F150，第一段按恒等变换处理。两段节省按毫秒相加，速度倍数相乘。动作列来自独立插桩中的动作专家，各阶段只使用同一组插桩实测均值。']
    lines+=table(['路径','参照','总毫秒','第一段省时','跳层省时','第一段 × 跳层速度','动作毫秒','动作第一段省时','动作跳层省时'],
        [[r['case'],r['reference'],num(r['total_ms']),num(r['step_budget_saved_ms']),num(r['skip_saved_ms']),
            num(r['step_budget_speed'])+' × '+num(r['skip_speed']),num(r['action_ms']),num(r['step_budget_action_saved_ms']),num(r['skip_action_saved_ms'])] for r in b])
    lines+=['','[按实测均值的完整分解](latency_decomposition.csv)','',
      '## 模块复测及计时扰动','',
      'B1 使用同一批 120 条首帧，B4 按原四槽回放 48 个完整真实首批。B4 数值为一整批，未除以 4。逐请求核对开关插桩后的归一化动作、反归一化动作和离散命令。B4 的 F60 还核对实际计分波首帧输出。']
    for batch in (1,4):
        lines+=['',f'### B{batch} 毫秒','',
            '视觉不含 VAE 与动作专家、VAE 参数互斥，含 VAE 的视觉仅作另一种汇总。其余列为全部插桩时间扣除动作与含 VAE 视觉。']
        rows=[]
        for k in CASES:
            t=lambda name:float(z[batch,k,name]['mean_ms'])
            total=t('total')
            other=total-t('action')-t('vision_with_vae')
            v=next(x for x in q if int(x['batch'])==batch and x['case']==k)
            rows.append([k,num(v['control_mean_ms']),num(total),f"{float(v['delta_pct']):+.2f}%",
                       num(t('action')),num(t('vae')),num(t('vision')),num(t('vision_with_vae')),num(other),
                       f"{100*t('action')/total:.2f}% / {100*t('vision_with_vae')/total:.2f}% / {100*other/total:.2f}%"])
        lines+=table(['路径','无插桩','插桩','扰动','动作','VAE','视觉不含 VAE','视觉含 VAE','其余','动作 / 含 VAE 视觉 / 其余'],rows)
    lines+=['','[每模块分位数及相对同档全深路径节省](module_latency.csv) · [逐步拆分](action_steps.csv) · [配对扰动](profile_overhead.csv) · [模块逐轮](module_rounds.csv) · [原始 CPU 与 GPU 时间线](bench_raw/)','',
      '## 设备与一次性成本']
    rows=[]
    for setup_row in setup:
        sid=setup_row['session']
        probes={s['probe']['utc']:s['probe'] for s in samples if s['session']==sid}
        peers=set()
        for p in probes.values():peers.update(set(p['sample'].get('pids',[]))-{setup_row['pid']})
        def span(field):
            v=[]
            for p in probes.values():
                try:v.append(float(p.get('telemetry',{})[field]))
                except (ValueError,KeyError):pass
            return f'{min(v):g}–{max(v):g}' if v else 'NA'
        rows.append([str(setup_row['gpu']),setup_row['uuid'],str(len(peers)),span('clocks.current.sm'),span('utilization.gpu'),span('memory.free'),
          num(setup_row['model_setup_ns']*1e-6),num(sum(setup_row['static_preparation_ns'].values())*1e-6),num(sum(t['load_ns'] for t in setup_row['texts'])*1e-6)])
    lines+=table(['卡','UUID','同卡其他 PID 数','SM MHz','利用率 %','空余 MiB','加载模型','准备 13 路','载入 40 条文本'],rows)
    lines+=['','设备为 '+ '、'.join(sorted({x['device'] for x in setup}))+'。按会话列示，遥测每五轮抽样一次。完整频率、温度、功耗、并发进程及 CPU 负载随轮次记录。','',
        '[计时边界与模块字典](../review/timing.md) · [每个计时进程的准备和预热](bench_raw/sessions/)']
    store(RES/'timing.md','\n'.join(lines)+'\n',replace=True)
