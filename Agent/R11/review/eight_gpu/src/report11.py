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
def cross(sel,by):
    model,fast=sel['model'],sel['fast']
    if not model:return dict(status='NO_QUALIFIED_PAIR',reason='C3 无基本可用快路，M1 未同时满足快路和慢路约束')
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
    return info

def report():
    sel=locked(SEL)
    assert sel==selection()
    models=list(sel['evidence'])
    summary=read_table('summary')
    by={x['case']:x for x in summary}
    cr=cross(sel,by)
    pair=[x for x in read_table('paired') if x['scope']=='all']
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
    else:intro+=' **NO_QUALIFIED_PAIR**，不建议推进路由训练。'
    out=['# R11｜LIBERO 固定慢路与快路', '',intro,'',
        '|权重|噪声|路径|总成功 / 2000|Long / 500|B1 均值 / p95 ms|同场倍速|整局均值 s|累计规划均值 s|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        out.append(f"|{r['model']}|{r['noise_seed']}|{r['path']}|{r['success']}|{r['Long']}|{fmt(r['B1_mean_ms'])} / {fmt(r['B1_p95_ms'])}|{fmt(r['speedup'],3)}×|{fmt(r['mean_wall_s'],3)}|{fmt(r['mean_planning_s'],3)}|")
    out.extend(['',f"全量实测 {len(summary)*2000:,} 局，历史复用 0 局，自检 {len(summary)*64} 局次另计。共享卡 B1 速度暂定，独占精测未完成。按任务的整局与规划耗时见[逐任务表](results/per_task_time.csv)，共同成功子集见[配对时间表](results/paired_time.csv)。",''])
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
        a=read(C/'train_M1.json')
        out.extend(['### 条件补训','',
            f"仅用 v3.0 的 40 任务、1,712 示范，277,713 个窗口。每卡微批 {a['micro']}，累积 {16//a['micro']}，八卡全局批量 128。2,170 次更新后只合并末步 EMA，未使用官方评测样本。训练净时长 {a['elapsed']/60:.2f} 分钟，{'达到' if a['goal_3600s'] else '未达到'}每轮一小时目标。见[恢复回归](checks/regression11.json)、[训练记录](checks/train_M1.json)、[曲线](logs/train_M1.csv)、[合并](checks/merge_M1.json)。",''])
    out.extend(['## 按固定顺序分解收益','',
        'C−S 只改变去噪步数，A−C 在两步下把核心循环减为两轮，B−A 只额外跳过三个原槽，每次规划共少执行六块。A−S 和 B−S 反映整体取舍。只有 C3 的 42 全量 B−A 是主检验，43 单列复核，其余比较用于描述。','',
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
        f"历史 R09 逐槽时间含重置和稳定，S42、S43 均完整重跑。逐局历史差异分别为 {read(C/'history_C3_S42.json')['differences']}、{read(C/'history_C3_S43.json')['differences']}。每组两遍冷启动共 32 对均逐位一致，前四波重启后保留。分片始终绑定原物理设备，资源不足每 90 秒复查。协议与路径分开签名。",'',
        '所有路径均为 H=E=8、原生 Min-Max、FP32 权重与 BF16 autocast。视觉每次规划执行 30 层。S/C 动作原槽为 0–29，A 为 0–2 与 15–29，B 仅删除 21、23、25。动作每次规划执行 150、60、36、30 层。首帧共用一次视觉 prefill 后，导出原槽 20、26 的视觉特征和文本、本体特征不改变各路输出。只在当前观测复用，未生成路由数据或训练路由器。','',
        '[G0 资产](checks/G0.json) · [C3 G1/G2](checks/gates_C3.json) · [清单](plans/manifest.json) · [42 决策](plans/decision_42.json) · [锁定选型](plans/selection_42.json) · [延迟](results/latency.csv) · [R12 接口](results/R12_handoff.json) · [独立复核](checks/final_validation.json)','',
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
