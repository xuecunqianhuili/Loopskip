"""Generate the Chinese report and R12 interface only from reviewed evidence."""
import os,csv,json,sys,subprocess,math
from protocol11 import *
from decision11 import selection,DEC
R=RESULTS
def read_table(name):
    with (R/f'{name}.csv').open() as f:return list(csv.DictReader(f))
def fmt(value,digits=2):
    return 'NA' if value=='NA' else f'{float(value):.{digits}f}'
def pairline(x):
    return f"|{x['model']}|{x['noise_seed']}|{x['comparison']}|{x['both_success']}|{x['both_failure']}|{x['W']}/{x['L']}|{x['discordant']}|{int(x['net']):+d}|{fmt(x['delta_pp'])}|[{fmt(x['ci95_lo_pp'])}, {fmt(x['ci95_hi_pp'])}]|{float(x['mcnemar_p']):.5g}|"
def diagnosis(sel,by):
    out={}
    for m,e in sel['evidence'].items():
        dc={}
        for n in (42,43):
            slow,ref=by[f'{m}_S{n}'],by[f'C3_S{n}']
            delta=int(slow['success'])-int(ref['success'])
            dl=int(slow['Long'])-int(ref['Long'])
            checks={}
            for route in 'AB':
                v=by[f'{m}_{route}{n}']
                score=int(v['success'])
                long=int(v['Long'])
                checks[route]=dict(success=score,long=long,basic=score>=1900 and long>=450,
                    desired=score>=1920 and long>=455,latency_150ms=float(v['B1_mean_ms'])<=150,
                    vs_slow_pp=(score-int(slow['success']))/20,speedup=float(v['speedup']),
                    vs_C3_total=score-int(by[f'C3_{route}{n}']['success']),vs_C3_long=long-int(by[f'C3_{route}{n}']['Long']))
            dc[str(n)]=dict(slow_delta_vs_C3=delta,slow_long_delta_vs_C3=dl,slow_guard=delta>=-5 and dl>=-2,fast=checks)
        assert dc['42']['slow_guard']==e['guard']
        reasons=[]
        if not any(q['basic'] for q in dc['42']['fast'].values()):reasons.append('NO_BASIC_FAST_42')
        if dc['42']['slow_delta_vs_C3'] < -5:reasons.append('SLOW_TOTAL_LOSS_GT_5')
        if dc['42']['slow_long_delta_vs_C3'] < -2:reasons.append('SLOW_LONG_LOSS_GT_2')
        out[m]=dict(failed_42=reasons,checks=dc,per_weight_fast_42=e['fast'],
            weight=str(model_path(m)),sha256=e['sha256'],gate=str(C/f'gates_{m}.json'),gate_sha256=digest(C/f'gates_{m}.json'))
    return out

def cross(sel,by):
    model,fast=sel['model'],sel['fast']
    if not model:
        detail=diagnosis(sel,by)
        assert all(x['failed_42'] for x in detail.values())
        return dict(status='NO_QUALIFIED_PAIR',reason='42 无整套合格组合，43 只核对各项指标，未改选',diagnosis=detail)
    pairs={}
    for n in (42,43):
        s,a=by[f'{model}_S{n}'],by[f'{model}_{fast}{n}']
        base=by[f'C3_S{n}']
        pairs[str(n)]=dict(success=int(a['success']),long=int(a['Long']),basic=int(a['success'])>=1900 and int(a['Long'])>=450,
            desired=int(a['success'])>=1920 and int(a['Long'])>=455,latency=float(a['B1_mean_ms'])<=150,
            fast_minus_slow=int(a['success'])-int(s['success']),delta_pp=(int(a['success'])-int(s['success']))/20,
            slow_guard=int(s['success'])>=int(base['success'])-5 and int(s['Long'])>=int(base['Long'])-2,
            speedup=float(a['speedup']))
    a,b=pairs.values()
    direction=lambda z:(z>0)-(z<0)
    same=direction(a['fast_minus_slow'])==direction(b['fast_minus_slow'])
    faster=a['speedup']>1 and b['speedup']>1
    return dict(status='REPRODUCED' if b['basic'] and b['slow_guard'] and same and faster else 'MISMATCH',
        same_success_gap_direction=same,speed_advantage_both=faster,values=pairs,
        interpretation='逐项报告绝对差与方向。未预设差值幅度容差，方向只作描述。')
def handoff(sel,by,cr):
    m=sel['model']
    gates=C/f'gates_{m or "C3"}.json'
    g=read(gates)
    assert g['feature_reuse_bitwise']==list('SCAB')
    pl=locked(MAN)
    fast=sel['fast']
    info=dict(status=sel['status'],validation_43=cr,model=m,fast=fast,selection=str(SEL),selection_sha256=digest(SEL),evidence_42=sel['evidence'],
        weight_path=str(model_path(m)) if m else None,weight_sha256=digest(model_path(m)) if m else None,
        H=8,E=8,Kv=4,normalization='native min/max',stats=str(STATS),stats_sha256=OFFICIAL_STATS_SHA,
        input=dict(images=['B',3,224,448],proprio=['B',8],action=['B',8,7],camera=pl['protocol']['camera']),
        paths={r:dict(**pl['paths'][r],path_sha256=pl['path_sha256'][r]) for r in ('S',fast)} if m else {},
        entry=dict(source=str(OUT/'src/paths11.py'),source_sha256=g['paths_sha256'],module='paths11.Resident',
                   initialization='Resident(model, weight_path, noise_seed=42)',same_observation='frame = policy.prefill(policy.inputs(images, states, prompts), features=True)',
                   slow="policy.act(frame, 'S')",fast=f"policy.act(frame, '{fast}')" if fast else None,
                   prompts='DEFAULT_PROMPT.format(task=instruction)',output='physical [B,8,7], before to_libero_actions gripper sign'),
        feature_access='frame.features',feature_positions=dict(video_loop_3='slot 20 after _post',video_loop_4='slot 26 after _post',
                    text='ctx before proprio',text_mask='mask',proprio='context[:, -1:]'),
        features={k:dict(dtype=v['dtype'],shape=['B']+v['shape'][1:]) for k,v in g['features'].items()},
        same_frame_bitwise=g['feature_reuse_bitwise'],feature_test=str(gates),feature_test_sha256=digest(gates),
        performance={k:v for k,v in by.items() if m and v['model']==m and v['path'] in ('S',fast)},
        evidence={p:str(R/(p+'.csv')) for p in ('summary','paired','per_task_time','latency','transition','paired_time','complementarity')},
        caution='仅限当前帧。禁止跨规划复用、禁止将官方评测轨迹、输赢或任务编号用于路由训练。共享卡速度暂定。')
    info.update(qualified=bool(m),diagnostics=diagnosis(sel,by))
    if not m:
        info.update(diagnostic_plans=pl['paths'],diagnostic_performance=by,
                    diagnostic_calls={q:f"policy.act(frame, '{q}')" for q in 'SAB'},
                    disposition='未通过 42 入选条件。无部署权重与快路，禁止将两份权重拼接为候选。')
    return info

def report():
    sel=locked(SEL)
    assert sel==selection()
    models=list(sel['evidence'])
    summary=read_table('summary')
    by={x['case']:x for x in summary}
    cr=cross(sel,by)
    pair=[x for x in read_table('paired') if x['scope']=='all']
    pair_times=[x for x in read_table('paired_time') if x['scope']=='all']
    assert {(x['model'],x['noise_seed'],x['comparison']):x['both_success'] for x in pair}=={
            (x['model'],x['noise_seed'],x['comparison']):x['n_both_success'] for x in pair_times}
    comp=[x for x in read_table('complementarity') if x['scope']=='all']
    noise=[x for x in read_table('noise') if x['scope']=='all']
    lat={x['case']:x for x in read_table('latency')}
    assert len(summary)==len(by)==len(models)*8 and len(pair)==len(models)*10
    decision=locked(DEC)
    d=decision['scores']
    trained=sel['training']
    intro=f"C3 的 A42 为 {d['A']['success']}/{d['A']['long']}，B42 为 {d['B']['success']}/{d['B']['long']}（总成功 / Long 成功）。"
    intro+=('两者均未达到基本线，已完成一次共享 LoRA 修复。' if trained else '至少一条达到基本线，训练未触发。')
    if sel['model']:
        xx=sel['evidence'][sel['model']]
        intro+=f" 42 锁定 **{sel['model']} 的 S + {sel['fast']}**。43 复核 **{cr['status']}**。"
    else:
        intro+=' **NO_QUALIFIED_PAIR**。'
        if trained:
            mv=cr['diagnosis']['M1']['checks']
            v=mv['42']
            if sel['evidence']['M1']['fast']=='A':
                a=v['fast']['A']
                av=mv['43']['fast']['A']
                intro+=f" M1-A42 达到基本线（{a['success']} / {a['long']}），距总分期望线差 {1920-a['success']} 局。M1-A43 为 {av['success']} / {av['long']}，{'达到' if av['basic'] else '未达到'}基本线。"
            intro+=f" M1-S42 比 C3-S42 总成功 {v['slow_delta_vs_C3']:+d} 局，Long {v['slow_long_delta_vs_C3']:+d} 局，慢路容差{'通过' if v['slow_guard'] else '未通过'}。M1-S43 的同项容差{'通过' if mv['43']['slow_guard'] else '未通过'}。"
        intro+=' 本轮只交付诊断，43 未改选，不向 R12 推荐部署组合。'
    out=['# R11｜LIBERO 固定慢路与快路', '',intro,'',
        f"[逐任务耗时，共 {len(summary)*40} 行](results/per_task_time.csv) · [共同成功局配对耗时](results/paired_time.csv) · [原始记录复核](checks/final_validation.json)。每个任务 50 局，整局均值含失败与超时。B1 为共享卡实测。",'',
        '|权重|噪声|路径|总成功 / 2000|Long / 500|B1 均值 / p95 ms|同场倍速|整局均值 s|累计规划均值 s|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        out.append(f"|{r['model']}|{r['noise_seed']}|{r['path']}|{r['success']}|{r['Long']}|{fmt(r['B1_mean_ms'])} / {fmt(r['B1_p95_ms'])}|{fmt(r['speedup'],3)}×|{fmt(r['mean_wall_s'],3)}|{fmt(r['mean_planning_s'],3)}|")
    out.extend(['',f"全量实测 {len(summary)*2000:,} 局，历史计分复用 0 局，自检 {len(summary)*64} 局次另计。共享卡 B1 速度暂定，独占精测未完成。可单独查看 42 的 [320 行逐任务汇总](results/per_task_time_42.csv)与[配对耗时](results/paired_time_42.csv)。",''])
    for x in pair:
        if x['model']=='C3' and x['comparison']=='B-A':
            out.append(f"**C3 B−A，{x['noise_seed']}**　W/L 为 {x['W']}/{x['L']}，差 {fmt(x['delta_pp'])} 个百分点，95% 区间 [{fmt(x['ci95_lo_pp'])}, {fmt(x['ci95_hi_pp'])}]，双侧精确 p={float(x['mcnemar_p']):.5g}。")
            out.append('')
    out.extend(['## 开发决策与噪声复核','',
        '基本线要求总成功至少 1,900 且 Long 至少 450。期望精度线为 1,920 和 455。B1 均值目标 150 ms 单独判断。42 用于开发，43 仅更换动作噪声，初态完全相同，不能视为独立测试集或合并为 4,000 个独立样本。',''])
    for m in models:
        z=sel['evidence'][m]
        a,b=z['scores']['A'],z['scores']['B']
        save_pct=100*(1-z['ms']['B']/z['ms']['A'])
        level={'desired':'期望精度','basic':'基本可用',None:'无可用快路'}[z['level']]
        out.append(f"**{m}**　42 的最高档为{level}，入档路径为 {', '.join(z['pool']) or '无'}。B 比 A 总成功 {b['success']-a['success']:+d} 局，Long {b['long']-a['long']:+d} 局，B1 均值节省 {save_pct:.2f}%。同档仅在三项分别不低于 −5 局、−2 局、5% 时优先 B。")
        if m=='M1':out.append(f"M1 慢路相对 C3 的 42 容差核对为{'通过' if z['guard'] else '未通过'}。")
        out.append('')
    if sel['model']:
        for n,z in cr['values'].items():
            out.append(f"噪声 {n} 下，锁定快路{'达到' if z['basic'] else '未达到'}基本线，{'达到' if z['desired'] else '未达到'}期望精度，{'达到' if z['latency'] else '未达到'} 150 ms 目标。相对 S 成功率差 {z['delta_pp']:+.2f} 个百分点，速度 {z['speedup']:.3f}×。"+(f" M1 慢路容差{'通过' if z['slow_guard'] else '未通过'}。" if trained else ''))
            out.append('')
        out.extend(['复核分别报告差值与方向。没有预设差值幅度的等效容差，方向一致也不能证明等效。43 未改变选型。',''])
    if trained:
        detail=diagnosis(sel,by)['M1']
        out.extend(['### M1 相对同噪声 C3 的变化','',
            '下表按相同初态与同一路径比较两份权重。慢路容差要求总成功最多少 5 局且 Long 最多少 2 局。43 核对两项精度线与速度，只使用 42 锁定的决策。','',
            '|噪声|路径|总成功变化|Long 变化|慢路容差或快路基本线|期望精度|150 ms 目标|相对同权重 S 成功率差|',
            '|---|---|---:|---:|---|---|---|---:|'])
        ok=lambda b:'通过' if b else '未通过'
        for n,q in detail['checks'].items():
            out.append(f"|{n}|S|{q['slow_delta_vs_C3']:+d}|{q['slow_long_delta_vs_C3']:+d}|{ok(q['slow_guard'])}|—|—|—|")
            for route,f in q['fast'].items():
                out.append(f"|{n}|{route}|{f['vs_C3_total']:+d}|{f['vs_C3_long']:+d}|{ok(f['basic'])}|{ok(f['desired'])}|{ok(f['latency_150ms'])}|{f['vs_slow_pp']:+.2f} 个百分点|")
        out.append('')
        a=read(C/'train_M1.json')
        out.extend(['### 条件补训','',
            f"仅用 v3.0 的 40 任务、1,712 示范，277,713 个窗口。每卡微批 {a['micro']}，累积 {32//a['micro']}，因排除物理 7 号卡，使用四卡 DDP 和八个原采样分片，全局批量 128。2,170 次更新后只合并末步 EMA，未使用官方评测样本。训练净时长 {a['elapsed']/60:.2f} 分钟，{'达到' if a['goal_3600s'] else '未达到'}每轮一小时目标。见[恢复回归](checks/regression11.json)、[训练记录](checks/train_M1.json)、[曲线](logs/train_M1.csv)、[合并](checks/merge_M1.json)。",''])
    out.extend(['## 分解去噪步数、循环和跳层的影响','',
        'C−S 只改变去噪步数，A−C 在两步下把核心循环减为两轮，B−A 只额外跳过三个原槽，每次规划共少执行六块。A−S 和 B−S 反映整体取舍。只有 C3 的 42 全量 B−A 是主检验，43 单列复核，其余比较用于描述。',''])
    for model in models:
        for seed in (42,43):
            v=[by[f'{model}_{route}{seed}'] for route in 'SCAB']
            changes=[int(y['success'])-int(x['success']) for x,y in zip(v,v[1:])]
            saving=[float(x['B1_mean_ms'])-float(y['B1_mean_ms']) for x,y in zip(v,v[1:])]
            out.extend([f"**{model}，噪声 {seed}**　依次减少去噪步、减少循环、增加跳层时，总成功分别变化 {changes[0]:+d}、{changes[1]:+d}、{changes[2]:+d} 局，同场 B1 均值分别节省 {saving[0]:.2f}、{saving[1]:.2f}、{saving[2]:.2f} ms。",''])
    if trained:
        nets={(x['model'],int(x['noise_seed']),x['comparison']):int(x['net']) for x in pair}
        def gap(m,p):
            return ' 和 '.join(f"{nets[m,n,p]:+d}" for n in (42,43))
        largest=[min(('C-S','A-C','B-A'),key=lambda p:nets['C3',n,p]) for n in (42,43)]
        detail='C3 两次降幅最大的一步都是 A−C。' if largest==['A-C','A-C'] else ''
        out.extend([detail+f"C 是分解影响的对照，不属于预设的快路候选。C3 的 C−S 在 42 和 43 分别为 {gap('C3','C-S')} 局。A−C 在补训前为 {gap('C3','A-C')} 局，补训后为 {gap('M1','A-C')} 局。补训后的 B−A 为 {gap('M1','B-A')} 局。",''])
    out.extend([
        '|权重|噪声|比较|双成|双败|W / L|分歧|净胜|百分点|95% 配对区间|双侧 p|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    out.extend(pairline(x) for x in pair)
    out.extend(['','X−Y 的 W 表示仅 X 成功，L 表示仅 Y 成功。先核对双向唯一键集合，再逐一核验稳定后完整状态、双视角首帧、本体、UUID、EGL、worker、波和槽位。每任务 50 对，每套件 500 对。双侧精确 McNemar 检验在无分歧时取 1。统计种子 42，在每个任务内对初态成对有放回抽样 50 个，重复 10,000 次取百分位区间。p 大于 0.05 不能证明等效。','',
        '分套件、前三套件、Long 2/4/6/8 见[配对结果](results/paired.csv)，[逐任务比较](results/per_task.csv)保留指令。前 100 步基于实发命令，边界取相邻命令跨越第 8 步的倍数处，前六维差值平方按元素平均。夹爪统计命令变化次数。','',
        '|组合|Spatial|Object|Goal|前三|Long 2/4/6/8|边界均方|块内均方|夹爪翻转均值|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in summary:out.append(f"|{r['case']}|{r['Spatial']}|{r['Object']}|{r['Goal']}|{r['first_three']}|{r['Long_2_4_6_8']}|{fmt(r['long_boundary_mse'],6)}|{fmt(r['long_inside_mse'],6)}|{fmt(r['long_switches'])}|")
    out.extend(['','## 速度与整局时间','',
        '单请求在相同物理卡和 10 个固定观测上，逐路预热 20 次，SCAB 与 BACS 交替，10 轮各 10 次。同步墙钟覆盖双相机预处理、VAE、视觉、动作和夹爪转换。分段 CUDA Event、主机和内核时间分开报告。B4 使用每槽单调时钟，自稳定结束起至本槽终止，含排队和同步。每局累计规划为实际请求发出至动作可用的逐次求和，结束后的占位不计入。','',
        '|组合|B4 批均值 / p50 / p95 ms|真实请求均值 / p50 / p95 ms|占位率|进程组峰值 MiB|净执行 / 含中断 min|含中断局/小时|',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for k,r in lat.items():
        tri=lambda p:' / '.join(fmt(r[p+'_'+v+'_ms']) for v in ('mean','p50','p95'))
        out.append(f"|{k}|{tri('batch')}|{tri('request')}|{100*float(r['padding_rate']):.1f}%|{r['nvml_peak_MiB']}|{float(r['net_s'])/60:.2f} / {float(r['full_elapsed_s'])/60:.2f}|{fmt(r['full_episodes_per_hour'],1)}|")
    out.extend(['','超过一小时的组为 '+('、'.join(k for k,r in lat.items() if float(r['full_elapsed_s'])>3600) or '无')+'。各组均保留正常失败和超时。',''])
    out.extend(['### 同初态共同成功局的耗时','',
        '下表仅纳入两侧都成功的同初态局，时间差按 X 减 Y 计算，负值表示 X 较快。分母随对比变化。B4 整局时间还受控制步数、同步占位和共享负载影响，单请求加速不能直接换算成整局节省。','',
        '|权重|噪声|X−Y|共同成功局|整局 X / Y（秒）|整局差（秒）|累计规划 X / Y（秒）|累计规划差（秒）|',
        '|---|---:|---|---:|---:|---:|---:|---:|'])
    for t in pair_times:
        out.append(f"|{t['model']}|{t['noise_seed']}|{t['comparison']}|{t['n_both_success']}|{fmt(t['x_wall_s'],3)} / {fmt(t['y_wall_s'],3)}|{float(t['delta_wall_s']):+.3f}|{fmt(t['x_planning_s'],3)} / {fmt(t['y_planning_s'],3)}|{float(t['delta_planning_s']):+.3f}|")
    primary=next(t for t in pair_times if (t['model'],t['noise_seed'],t['comparison'])==('C3','42','B-A'))
    b,a=by['C3_B42'],by['C3_A42']
    db1=float(b['B1_mean_ms'])-float(a['B1_mean_ms'])
    dall=float(b['mean_wall_s'])-float(a['mean_wall_s'])
    out.extend(['',f"C3 的 42 主比较中，B−A 的单请求均值差为 {db1:+.2f} ms，全部 2,000 局的整局均值差为 {dall:+.2f} 秒。只看共同成功的 {int(primary['n_both_success']):,} 局，整局均值差为 {float(primary['delta_wall_s']):+.2f} 秒，累计规划时间差为 {float(primary['delta_planning_s']):+.2f} 秒。两组的共享负载和执行时段不同，不能将这部分时间差单独归因于跳层。",'',
        '逐任务表由 CPU 读取逐槽单调时钟和请求日志复算。`mean_wall_s` 是每个初态从稳定结束至本槽终止的时长均值。`mean_planning_s` 先对每局请求耗时求和，再对 50 局取均值。`mean_request_ms` 按真实请求数加权。`success_mean_wall_s` 只统计成功局，分母为 `success_n`，没有成功局时记 NA。','',
        '### 运行与性能审计',''])
    out.extend(['C42 在物理 3 号卡加载模型时，两个进程因共享显存变化退出，均未提交首波。初次监控漏报使恢复延后，随后每 90 秒复查。其余 1,504 局按原签名保留，最后两片共 496 局在原卡依次补齐。净执行时间为至少一个评测进程在运行的时间，含中断时间从首次正式启动至末次正式进程结束。[资源记录](logs/eval_admission.jsonl)和[逐次运行记录](logs/execution.jsonl)保留在工作目录。',''])
    if (LOG/'released.jsonl').exists():
        out.extend(['物理 0 号卡余量不足期间，已完成 A42 的分片在通过 B42 的 32 对自检后[先行执行 B42](logs/released.jsonl)。每个 worker 均先 A42 后 B42，0 号卡的 252 局原位续跑。A42 和 B42 的含中断时间有重叠，不可直接相加计算项目总历时。',''])
    for m in models:
        for n in (42,43):
            p=R/f'b1_{m}_{n}.json';v=read(p)
            out.append(f"[{m} {n} 轮次配对](results/{p.name})中，A 到 B 的平均节省为 {v['A_to_B_saved_ms']:.2f} ms（{v['A_to_B_saved_pct']:.2f}%），B 较快的轮数为 {v['paired']['B-A']['faster_rounds']}/10。")
            out.append('')
    out.extend(['[单请求性能审计](review/profiler/审计.md)和[调度复核](review/profiler/调度复核.md)使用一次独立剖析。没有开启 CUDA Graph。整体加速含减少去噪步、减少循环及额外跳层的贡献。共享资源波动也会改变墙钟。','',
        '## 两路互补与跨噪声变化','',
        '|权重与快路|噪声|仅快|仅慢|至少一路成功|同向 / 反转 / 变平 / 新增|两噪声均仅慢|',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for x in comp:
        count=lambda k:f"{x[k]} ({float(x[k+'_rate'])*100:.2f}%)"
        out.append(f"|{x['model']} {x['fast']}|{x['noise_seed']}|{count('fast_only')}|{count('slow_only')}|{count('union')}|{x['same_direction']} / {x['reversed']} / {x['flattened']} / {x['new_disagreement']}|{x['slow_only_both']}|")
    out.extend(['','转移按 42 到 43 的方向统计，两行共用同一组转移计数。[四类转移矩阵](results/transition.csv)记录仅快、仅慢、双成和双败。至少一路成功仅是事后整局二选一参照，不能解释为逐次路由成绩或上界。官方轨迹、任务编号与输赢禁止作为 Router 训练标签。','',
        '|路径|双成功|翻转数|翻转率|','|---|---:|---:|---:|'])
    for x in noise:out.append(f"|{x['model']} {x['path']}|{x['both_success']}|{x['flips']}|{100*float(x['flip_rate']):.2f}%|")
    out.extend(['','## 复核与接口','',
        f"历史 R09 逐槽时间含重置和稳定，S42、S43 均完整重跑。逐局历史差异分别为 {read(C/'history_C3_S42.json')['differences']}、{read(C/'history_C3_S43.json')['differences']}。每组两遍冷启动共 32 对均逐位一致，前四波重启后保留。按用户追加要求排除物理 7 号卡。逻辑 worker 7 的 62 波固定到物理 3，和 worker 3 分别启动独立进程，波号与槽号不变。全部正式组使用新映射，资源不足每 90 秒复查。协议与路径分开签名。",'',
        f"当前[物理映射](plans/rebinding.json) SHA256（拓扑字段）为 `{CURRENT_TOPO}`。旧八卡 S42 实测及自检已[独立归档](review/eight_gpu/RETURN.md)，未混入新尺统计。换卡前后 S42 的 2,000 局[逐局核对](review/S42_rebinding.json)一致，248 局的物理卡字段按预定映射变化。正式 S42 的第 62 波在物理 1 号卡显存不足时中断，首次提交前已[原位恢复](logs/recovery.jsonl)。C3 的 42 单请求沿用本实验拓扑变更前在同一物理 0 号卡实测的 400 次请求，已[逐项复核固定观测](review/b1_C3_42_reuse.json)。性能剖析仅执行一次。",'',
        '所有路径均为 H=E=8、原生 Min-Max、FP32 权重与 BF16 autocast。视觉每次规划执行 30 层。S/C 动作原槽为 0–29，A 为 0–2 与 15–29，B 仅删除 21、23、25。动作每次规划执行 150、60、36、30 层。首帧共用一次视觉 prefill 后，导出原槽 20、26 的视觉特征和文本、本体特征不改变各路输出。只在当前观测复用，未生成路由数据或训练路由器。','',
        '[同帧调用入口](src/paths11.py)为 `Resident.prefill(..., features=True)` 和 `Resident.act(frame, route)`。在 `frame.features` 中，原槽 20、26 残差更新后的 `video_loop_3`、`video_loop_4` 均为 [B,392,1536]。拼入本体前的 `text` 为 [B,128,4096]，`text_mask` 为 [B,128]，末位 `proprio` 为 [B,1,4096]。两份权重均已通过同帧复用逐位核对。接口中的部署权重和快路留空，两份权重的路径、性能及证据仅供诊断。','',
        '每组目录保留 2,000 局原始记录与 7 张分表。组内配对表只列涉及该路径的比较，跨噪声转移表列出同一权重的 A、B 分别与 S 的转移。[阶段快照](RETURN_STAGE_15.md)保留了第 15 组完成时的结果。','',
        '[G0 资产](checks/G0.json) · [C3 G1/G2](checks/gates_C3.json) · [M1 G1/G2](checks/gates_M1.json) · [清单](plans/manifest.json) · [42 决策](plans/decision_42.json) · [锁定选型](plans/selection_42.json) · [延迟](results/latency.csv) · [R12 接口](results/R12_handoff.json) · [独立复核](checks/final_validation.json)','',
        f"工作目录 `{OUT}`。使用 `bash reproduce_commands.sh inspect` 查看状态，`resume` 或 `eval` 续跑，`verify` 从原始波与日志重算。",'',
        f"清单 SHA256 `{digest(MAN)}`。选型 SHA256 `{digest(SEL)}`。"])
    return '\n'.join(out)+'\n',handoff(sel,by,cr)
def main():
    subprocess.run([sys.executable,'src/pair_review11.py'],check=True)
    doc,info=report()
    atomic(R/'R12_handoff.json',info)
    tmp=OUT/'tmp/RETURN.md'
    tmp.write_text(doc)
    tmp.replace(OUT/'RETURN.md')
if __name__=='__main__':main()
