"""Release completed paired groups, counts and ETA for pending groups. Times are in Beijing."""
from status_c import *
import csv,itertools
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(lines,names,values):
    lines.extend(['','|'+'|'.join(names.split())+'|','|'+'|'.join(['---']*len(names.split()))+'|'])
    for v in values:
        assert len(v)==len(names.split()),v
        lines.append('|'+'|'.join(map(str,v))+'|')
    lines.append('')
def small(t):
    return t[5:16].replace('T',' ') if t else '等卡'
def intervals(ls):
    ranges=[]
    for _,grp in itertools.groupby(enumerate(ls),lambda z:z[1]-z[0]):
        vals=[v for i,v in grp]
        ranges.append(str(vals[0]) if len(vals)==1 else f'{vals[0]}–{vals[-1]}')
    return '、'.join(ranges)
def num(r,k,places=2):
    return '—' if k not in r else f'{float(r[k]):.{places}f}'
def report(s,final=False):
    baseline=read(CHECK/'baseline.json')['groups']
    allcases=read(PL/'comparisons.json')['pairs']
    groups=s['groups']
    verified=[c for c in s['verified'] if get(CHECK/'audit_c.json',{}).get('groups',{}).get(c,{}).get('status')=='PASS']
    score={**baseline}
    # Per-episode raw historical timings are used only to describe B4 wall time.
    previous=rows(RES/'baseline_index.csv')
    for c in baseline:
        values=[float(q['episode_s']) for q in previous if q['case']==c]
        assert len(values)==2000
        score[c]['episode_mean_s']=sum(values)/2000
    if verified:
        score.update({r['case']:r for r in rows(RES/'summary.csv') if r['case'] in verified})
    timing=s['timing_verified']
    tested=120 if 'b1' in timing else 40 if 'first40' in timing else 0
    br=RES/'bench'
    base=br if tested==120 else br/'first40'
    b1={r['case']:r for r in rows(base/'b1.csv')} if tested else {}
    paired={(r['case'],r['reference']):r for r in rows(base/'b1_paired.csv')} if tested else {}
    if final:assert s['accepted'] and verified==GROUPS and 'all' in timing
    trace=read(CHECK/'actual_trace.json')
    title='最终验收' if final else '22:00 验收进度'
    mark=read(CHECK/'acceptance.json')['beijing'] if final else s['beijing']
    L=[f'# LooSkip R14C · 静态轮内 Block Skip · {title}','',
       f"北京时间 {mark[:19].replace('T',' ')} ｜ 已复核 {len(verified)}/2 组 ｜ 有效新局 {4000-s['remaining']:,}/4,000",
       '', '## 实测掩码与原槽','',
       '每格依次列出四轮，* 表示 123456，– 表示整轮跳过。原槽从 0 起，区间含两端。']
    entries=[]
    for c in GROUPS:
        t=trace[c]
        for j,q in enumerate(t['traces']['4'][c]['steps'],1):
            ids=q['slot']
            assert ids==q['read_k']==q['read_v']
            mask=[''.join(str((i-3)%6+1) for i in ids if start<=i<start+6) for start in (3,9,15,21)]
            entries.append([c,j,'`'+' / '.join('*' if v=='123456' else v or '–' for v in mask)+'`',intervals(ids),len(ids)])
    table(L,'路径 步 核心掩码 实际执行原槽 调用',entries)
    L+=['[模块及 K/V 记录](checks/actual_trace.json) 显示，BS5 第 2 轮拆在第 3、4 步，BS2 第 1 轮拆在第 1、2 步。两组各有两个半轮，总调用 90、42，每个共享块分别 10、5 次。原槽累计计数与各自整轮参照一致。','',
       '## 闭环与同场时延','',
       ('B1 为本轮同步端到端均值、p50、p95，单位 ms，'+('120 轮。' if tested==120 else '40 轮初测。')) if tested else 'B1 待本轮交错计时复核。','各套件 500 局。四条参照仅复用已验收闭环。整局为稳定后至本槽终止的平均秒数，含超时。']
    data=[]
    for c,r,f in allcases:
        for k in (c,r,f):
            if k not in score:continue
            x=score[k]
            n=int(x['success'])
            y=b1.get(k,{})
            data.append([k,f'{n}/2000 ({n/20:.2f}%)',*[x[m] for m in ('Spatial','Object','Goal','Long')],
              ' / '.join(num(y,a,1) for a in ['mean_ms','p50_ms','p95_ms']) if y else '—',
              num(paired.get((k,f),{}),'speed',3)+'×' if y else '—',num(x,'episode_mean_s')])
    table(L,'路径 总成功 Spatial Object Goal Long B1均值/p50/p95 对全深 整局秒',data)
    if final and (RT/'cutoff.json').exists():
        close=read(RT/'cutoff.json')
        L+=[f"22:00 已提交 {4000-close['remaining']:,} 局。BS5-90 为 {close['formal_waves'][A]} 波，BS2-42 为 {close['formal_waves'][B]} 波。余下 {close['remaining']} 局于截止后完成。见[准点记录](RETURN_2200.md)。",'']
    if len(verified)<2:
        table(L,'待验收 有效波 剩余局 预计计分完成（北京）',[[c,str(groups[c]['waves'])+'/500',groups[c]['remaining'],small(s['ETA'][c]) if groups[c]['remaining'] else '等待复核'] for c in GROUPS if c not in verified])
        rate=s['recent_waves_per_hour']
        L+=[f"当前分配 {len(s['owners'])} 卡，近 15 分钟有效 {s['recent_waves']} 波，约 {rate:.1f} 波/小时。窗口不足时按启动时长折算，样本不足 8 波或 4 分钟时用 R14B 同档卡时外推。第 496–499 波各自从初态 48、49 重置，单独按 R14B 对应波耗时和当前已等待时间估计。优先 BS5，估计剩余门禁和计时各需 {s['gate_worker_s']/60:.1f}、{s['benchmark_worker_s']/60:.1f} 卡分钟，另留约 3 分钟复核。预计全部完成 {small(s['finish_estimate'])}，共享负载和卡数变化会影响估计。",'']
    if verified:
        Pairs=[r for r in rows(RES/'paired.csv') if r['scope'] in ('all','Long') and r['left'] in verified]
        Times=[r for r in rows(RES/'paired_time.csv') if r['scope'] in ('all','Long') and r['left'] in verified]
        L+=['## 逐局配对','', '差值取拆分路径减参照。W 和 L 分别是仅拆分成功和仅参照成功的局数。两项同预算比较均为探索性分析。']
        table(L,'对比 范围 W/L 净胜 差值百分点 95%区间 双侧精确p',[
            [x['left']+' − '+x['right'],x['scope'],x['W']+'/'+x['L'],f"{int(x['net']):+d}",f"{float(x['delta_pp']):+.2f}",
             '['+num(x,'ci_low_pp')+', '+num(x,'ci_high_pp')+']',f"{float(x['mcnemar_p']):.5g}"] for x in Pairs])
        for c,r,f in allcases:
            if c not in verified:continue
            v=[x for x in Pairs if x['left']==c and x['right']==r]
            a,long=sorted(v,key=lambda x:-int(x['n']))
            direction='持平' if not int(a['net']) else '提高' if int(a['net'])>0 else '降低'
            caveat='总体差异未达 0.05，不能据此判等效。' if float(a['mcnemar_p'])>=.05 else '总体精确检验的未校正 p 值低于 0.05。'
            L+=[f"**{c} 对 {r}** 的成功率点估计{direction}，总体 {float(a['delta_pp']):+.2f} 个百分点，Long {float(long['delta_pp']):+.2f} 个百分点。{caveat}",'']
        if tested==120:
            L+=['**同去噪步数的全深参照**','']
            table(L,'路径 全深 总体差百分点 Long差百分点 B1节省ms 同场倍速',[
              [c,f,f"{(int(score[c]['success'])-int(score[f]['success']))/20:+.2f}",f"{(int(score[c]['Long'])-int(score[f]['Long']))/5:+.2f}",num(paired[c,f],'saved_ms'),num(paired[c,f],'speed',3)+'×'] for c,r,f in allcases if c in verified])
        L+=['按套件、任务、官方初态、稳定后状态哈希配对，核对波槽、首帧及初噪。按任务保留 50 对，任务内成对重抽 10,000 次，取百分位区间。统计种子 1420261224。双侧精确 McNemar 未作多重校正。F150 未留存直接本体和联合输入哈希，稳定状态与首帧可核。','',
            '拆分同时改变逐步深度与轮内块布局，无法单独识别互补性，也没有评测动态路由。相对同 N 全深路径的时延变化包含减少完整轮的贡献。','']
    if tested:
        L+=['## 同观察 B1 配对','', '六路同轮同卡，预热各 20 次，按正逆次序交替。差值为参照减新路径，倍速为参照均值除新路径均值。']
        if len(verified)<2:
            table(L,'已测路径 轮数 均值ms p50ms p95ms',[[c,tested,*[num(b1[c],k) for k in ('mean_ms','p50_ms','p95_ms')]] for c in GROUPS])
        table(L,'路径 参照 轮数 节省ms 倍速 95%倍速区间',[[c,r,tested,num(q,'saved_ms'),num(q,'speed',3)+'×','['+num(q,'speed_lo',3)+', '+num(q,'speed_hi',3)+']'] for c,r0,f in allcases for r in (r0,f) for q in [paired[c,r]]])
        if tested==120:
            for c,r,f in allcases:
                q=paired[c,r]
                note='倍速区间含 1。' if float(q['speed_lo'])<=1<=float(q['speed_hi']) else ''
                L+=[f"{c} 相对 {r} 节省 {float(q['saved_ms']):+.2f} ms，95% 区间 [{float(q['saved_lo_ms']):.2f}, {float(q['saved_hi_ms']):.2f}] ms。{note}",'']
            L+=['无插桩六路在 3 号共享卡交错测量，模块分解另在 1 号共享卡回放。表中节省与倍速只使用同一遍无插桩时延。','']
        L+=['[无插桩数据]('+str((base/'b1.csv').relative_to(D))+') · [配对表]('+str((base/'b1_paired.csv').relative_to(D))+')','']
    if verified:
        L+=['## 四槽闭环耗时','', '整组净时为正式波运行区间的并集，跨度含中断。占位率按已终止槽占批内总槽次数计算。请求耗时包括同步等待。']
        table(L,'路径 整局p95秒 规划秒/局 次/局 步/局 请求ms 波均秒 占位率 净时/跨度分钟 净局/小时',
            [[c,*[num(q,k) for k in ('episode_p95_s','planning_mean_s','requests_per_episode','control_steps_mean','request_mean_ms','wave_mean_s')],f"{100*float(q['padding_fraction']):.2f}%",f"{float(q['net_execution_s'])/60:.1f} / {float(q['full_elapsed_s'])/60:.1f}",num(q,'episodes_per_hour',1)] for c in verified for q in [score[c]]])
        L+=['共同成功的配对差值取新路径减参照。B4 的参照闭环分时段运行，受负载及同波等待影响。']
        table(L,'对比 范围 共同成功 整局差秒 规划差秒 请求次数差 控制步差',[
            [x['left']+' − '+x['right'],x['scope'],x['common_success'],*[num(x,'common_'+k) for k in ('episode_delta_s','planning_delta_s','requests_delta','steps_delta')]] for x in Times])
        L+=['[逐任务时长](results/per_task_time.csv) · [分套件](results/scope_times.csv) · [按任务配对](results/paired.csv) · [配对耗时](results/paired_time.csv) · [逐波设备](results/wave_devices.csv) · [逐局索引](results/index.csv)','']
    if 'all' in timing:
        L+=['## 模块计时','', 'B1 的 120 轮和 B4 的 48 个首批均另行插桩。GPU 使用同流 CUDA Events，按请求末端同步。模块时长仅用于该次回放内的分解。','',
            '[输入、文本、VAE、视觉、条件、动作、分派、求解、后处理与其他](results/bench/timing.md) · [模块明细](results/bench/module_latency.csv) · [逐步和逐轮](results/bench/action_steps.csv) · [插桩开销](results/bench/profile_overhead.csv)','']
    else:L+=[f"独立插桩回放进度为 B1 {s['benchmark']['profile1']}/120，B4 {s['benchmark']['profile4']}/48。",'']
    L+=['## 门禁与可恢复性','',
        'R10F 第 10,850 步合并 F5 EMA，原生 Min-Max，FP32 权重，BF16 autocast。H=E=8，视觉每次规划仅一次 30 层。环境与初噪均为 42，CPU 每次重置并复制到四槽。原生时间网格，步长 0.2 或 0.5。无跨步拼接。','',
        'easywam 与 R14B 的 harness 提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8 一致。每任务 50 个官方初态，先稳定 30 步，控制上限按表中顺序为 400、400、400、700。每波 4 个固定槽，终止后静态占位。','',
        '原生整轮、显式慢实现逐位验证通过，BS5 前两步与 P90-B 相同。复测波为 0、62、124、186、248、310、372、434。两遍独立冷启动，每组排除 64 局。']
    table(L,'路径 冷检A/B 逐位一致 已校验物理卡 运行签名SHA256',[[c,' / '.join(map(str,groups[c]['repeats'])),'通过' if groups[c]['gate'] else '待复核',','.join(str(read(p)['gpu']) for p in sorted(CHECK.glob('path_gpu*_'+c+'.json'))),'`'+groups[c]['signature']+'`'] for c in GROUPS])
    L+=[f"工作进程失败记录 {s['worker_failures']} 条，调度异常 {s['exceptions']} 条，隔离设备 {len(s['quarantine'])} 张。正常失败和超时均计入。",'']
    L+=['调度器两次热更新，按近 15 分钟有效提交估算余量，并减少换卡后重复的模拟器重置。两组的计分服务独立运行，更新不改路径或计分签名。见[调度日志](logs/controller.jsonl)。','']
    if s['worker_failures'] or s['exceptions']:
        L+=['[异常与恢复](incidents.md)','']
    L+=['[锁定代码与路径](plans/frozen.json) · [资产哈希](checks/protocol.json) · [历史证据](checks/baseline.json) · [调度状态](STATUS.json) · [恢复脚本](reproduce_commands.sh)','',
       '在本目录运行 `bash reproduce_commands.sh inspect` 查看状态，`bash reproduce_commands.sh resume` 按签名补齐缺波，`bash reproduce_commands.sh verify` 在两组及计时全齐后独立验收。']
    if final:
        L+=['','**完成时间与审计**','']
        table(L,'路径 最后一波提交（北京） 全组计分分钟 预留显存峰值GiB 自检局 排除的正式失败局',[
            [c,s['ETA'][c][11:19],f"{float(score[c]['manager_net_s'])/60:.2f}",num(score[c],'peak_reserved_GiB',3),64,0] for c in verified])
        L+=['每波按配置、逻辑波和运行签名原子提交。每组共 2,000 个唯一初态键，四套件各 500 局，40 个任务各 50 局。计分分钟含加载与退出，整局计时排除终止后占位。正式结果保留所有超时。','']
    if final:L+=['','[独立复核](checks/audit_c.json) · [统计复算](checks/stats.json) · [最终验收](checks/acceptance.json) · [22:00 记录](RETURN_2200.md)']
    return '\n'.join(L)+'\n'
def update():
    with (RT/'report.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        s=progress()
        final=s['accepted']
        out=report(s,final)
        if final:
            write(D/'RETURN.md',out)
            write(D/'LIVE.md',out)
        else:
            write(D/'LIVE.md',out)
            if not (RT/'cutoff.json').exists():
                write(D/'RETURN_2200.md',out)
                if time.time()>=DEADLINE:write(RT/'cutoff.json',s)
        print(s['beijing'],s['formal_waves'],s['ETA'],s['timing_verified'],s['verified'],flush=True)
if __name__=='__main__':update()
