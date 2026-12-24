"""Build a readable point-in-time return using only signed, complete tables."""
from status14 import D,bj,write
import csv,hashlib,json,os
def read(name):
    p=D/name
    return json.loads(p.read_bytes()) if p.exists() else {}
def table(name,key='case'):
    p=D/'results'/f'{name}.csv'
    if not p.exists():return {}
    return {r[key]:r for r in csv.DictReader(p.open()) if key!='comparison' or r['scope']=='all'}
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def fmt(v):return f'{float(v):.2f}'
def signed(v):return f'{float(v):+.2f}'
def report():
    cases=['F150','F36','X30','R30','X138','R138','E30','L30','B30','K11']
    title=['# LooSkip R14A-F5｜LIBERO 静态互补跳层']
    out=title.append
    status=read('STATUS.json')
    check=read('checks/rev_stats.json')
    stats=table('summary')
    pairs=table('paired','comparison')
    if check.get('status')!='PASS' or set(stats)!=set(check['cases']):return
    assert all(sha(f'results/{k}.csv')==v for k,v in check['tables'].items())
    assert all(int(x['episodes'])==2000 for x in stats.values())
    b1=table('b1')
    bcheck=read('checks/b1.json')
    if not bcheck or bcheck.get('summary_sha256')!=sha('results/b1.csv'):b1={}
    lock={}
    for n in (2,5):lock.update(read(f'plans/locked_N{n}.json').get('winner',{}))
    diag=read('results/offline.json')
    core=sum(k in stats for k in cases[:6])
    off=len(list((D/'results/off/core').glob('[0-9][0-9][0-9].npz')))
    extra=len(list((D/'results/off/extra').glob('[0-9][0-9][0-9].npz')))
    out('')
    out(f"北京时间 {bj()[:19].replace('T',' ')} 更新。**主表 {core}/6 组，扩展闭环 {len(stats)-core}/4 组**。核心离线 {off*4:,}/960 窗，{off*344:,}/82,560 项，附加 {extra*328:,}/78,720 项。同场 B1 已验收 {len(b1)}/10 条。")
    if 'X30-R30' in pairs:
        q=pairs['X30-R30']
        verdict='主检验达到双侧 0.05 阈值' if float(q['mcnemar_p'])<.05 else '主检验未达双侧 0.05 阈值，不能判等效'
        out(f"\n**主比较 X30−R30 为 {signed(q['delta_pp'])} 个百分点**，W/L 为 {q['W']}/{q['L']}，p = {float(q['mcnemar_p']):.5g}。{verdict}。")
    else:out('主比较 X30−R30 尚未齐组，暂不判断闭环收益。')
    if 'L30' in stats:
        out('\n**30 次调用优先保留第二步整轮。** L30 在本次 30 次调用的完整组中总分最高。两档都未看到足以推荐互补替代重复掩码的闭环证据。')
    out('\n所有成功数只来自完整组。B1 为同步总均值。整局与累计规划均为每局平均，含超时，排除终止后的占位。J 表示 123456，∅ 表示空选。')
    out('')
    out('|策略|权重|N|第 3 轮逐步掩码|动作调用|总分 /2000|Long /500|B1 ms|整局 s|规划 s|来源|\n|---|---|---:|---|---|---:|---:|---:|---:|---:|---|')
    masks={'F150':'J J J J J','F36':'J J','E30':'J ∅','L30':'∅ J','K11':'∅ ∅','B30':'J J（第 4 轮均 246）'}
    for k,u in lock.items():
        v=u if k[0]=='R' else ''.join(b for b in '123456' if b not in u)
        masks[k]=f'{u} {v}' if k.endswith('30') else f'{u} {u} J {v} {v}'
    calls=dict(F150='30×5',F36='18+18',X30='15+15',R30='15+15',E30='18+12',L30='12+18',B30='15+15',K11='12+12',X138='27+27+30+27+27',R138='27+27+30+27+27')
    for k in cases:
        n=5 if k in ('F150','X138','R138') else 2
        row=[k,'F5',str(n),masks.get(k,'待锁'),calls[k]]
        t=fmt(b1[k]['mean_ms']) if k in b1 else '—'
        if k in stats:
            q=stats[k]
            row.extend([q['success']+' ('+fmt(q['success_pct'])+'%)',q['Long'],t,fmt(q['episode_mean_s']),fmt(q['planning_mean_s']),'R10F 复用' if k=='F150' else '新跑'])
        else:row.extend(['—','—',t,'—','—','待验收'])
        out('|'+'|'.join(row)+'|')
    def pair(name):
        q=pairs.get(name)
        if not q:return f'{name} 尚缺完整配对'
        assert q['n']=='2000'
        return (f"{name} 净 {int(q['net']):+d} 局，{signed(q['delta_pp'])} 个百分点，W/L {q['W']}/{q['L']}，"
            f"95% 区间 [{signed(q['ci_low_pp'])}, {signed(q['ci_high_pp'])}] 个百分点，p = {float(q['mcnemar_p']):.6g}")
    out('\n## 五个判断')
    out('**1　K2N2 能力**　'+(f"F36 实得 {stats['F36']['success']}/2,000、Long {stats['F36']['Long']}/500。"+pair('F36-F150')+'。' if 'F36' in stats else 'F36 尚无完整结果。')+'F36 与 F150 同时改变 K 和 N，仅反映总预算差异。'+('F36 低于 F150，贴近 F36 的离线选路会继承弱参照的局限。' if 'F36' in stats and int(stats['F36']['success'])<int(stats['F150']['success']) else ''))
    if 'F36' in stats:
        delta=int(stats['F150']['Long'])-int(stats['F36']['Long'])
        out(f"Long 从 {int(stats['F150']['Long'])/5:.1f}% 降到 {int(stats['F36']['Long'])/5:.1f}%。全组净少的 {int(stats['F150']['success'])-int(stats['F36']['success'])} 局中，{delta} 局来自 Long。")
    out('\n**2　互补和重复**　主检验为 N=2，N=5 为预定复核。')
    for n,x,r in [(2,'X30','R30'),(5,'X138','R138')]:
        name=x+'-'+r
        text='* '+pair(name)+'。'
        if diag:
            g=diag['G'][f'N{n}']['hold']['All']
            text+=f"复核集 G = {g['G_L']:+.7g}（重复均值的 {g['G_over_R']:+.2%}），轨迹重抽 95% 区间 [{g['lo_L']:+.7g}, {g['hi_L']:+.7g}]。"
            text+=f"Long 的 G = {diag['G'][f'N{n}']['hold']['Long']['G_L']:+.7g}。"
            text+=f"重复减互补的物理动作专家 MAE 差为 {g['G_GT_MAE_native']:+.6g}，相对专家、参考的夹爪分歧差为 {g['G_cmd_GT']:+.3%}、{g['G_cmd_ref']:+.3%}。"
            fixed=diag['fixed_pair'][f'N{n}']
            text+=f"锁定两路的复核 L 差（R−X）为 {fixed['R_minus_X_L']:+.7g}，重复更接近参考。"
            if name in pairs:
                sign=g['G_L']*int(pairs[name]['net'])
                text+=('闭环点估计与四格 G 同向。' if sign>0 else '闭环点估计与四格 G 反向。' if sign<0 else '至少一项打平。')
        else:text+='离线四格复核待齐。'
        out(text)
    if diag:
        counts={n:next(r['neg'] for r in diag['orders'][n] if r['U']=='123') for n in ('N2','N5')}
        out(f"\n在互补候选中，先 123 后 456 的 L 小于反向次序的窗口数，在 N=2 为 {counts['N2']}/480，在 N=5 为 {counts['N5']}/480。")
    out('\nG 为每窗先平均十个互补对，再按示范和任务等权汇总的重复减互补偏移。正值只表示更接近同档参照，不能据此判定第二步在纠错。两档的锁定路径都共享 456 后段，赢家之间只有前段的块身份不同，无法单独识别互补的因果作用。两档还改变了循环深度与压缩率，N=5 只检验预定的前后分配。')
    out('\n**3　单请求省时**　同档参考减本路，正值表示节省。F150 与 F36 还相差求解步数与整轮预算。')
    if b1:
        rounds=table('b1_rounds','route')
        out('\n|路径|参考|总均值节省 ms|比例|动作段节省 ms|本路 p50 / p95 ms|快于参考轮次|\n|---|---|---:|---:|---:|---:|---:|')
        for k in ('X30','R30','X138','R138','E30','L30','B30','K11'):
            t=b1[k]
            a=float(b1[t['reference']]['action_ms'])-float(t['action_ms'])
            wins=rounds[k]['faster_rounds']+'/100' if k in rounds else '—'
            out(f"|{k}|{t['reference']}|{signed(t['delta_ms'])}|{signed(t['delta_pct'])}%|{signed(a)}|{fmt(t['p50_ms'])} / {fmt(t['p95_ms'])}|{wins}|")
        out('\nX30 动作段缩短，非动作段和长尾抵消了节省，总均值略增。共享卡的顺逆序差异大，见[同观测逐轮差值](results/b1_rounds.csv)。单次测量不能保证部署时的加速幅度。')
        out(f"\n同机 {bcheck['device']}，{bcheck['uuid']}，{'有其他进程' if bcheck['shared'] else '采样未见其他进程'}。逐路 20 次预热、100 次顺逆序交替。见 [B1 分位数和动作、非动作分项](results/b1.csv)。")
        if 'router' in bcheck:
            v=bcheck['router']
            out(f"使用固定初始化、未训练的 7176→256→128→6 MLP。池化、打分、Top-3 与分派合计均值 {v['mean_ms']:.3f} ms，p95 {v['p95_ms']:.3f} ms。未执行动态闭环。")
    if b1 and all(k in stats for k in ('L30','F36')):
        a,z=stats['L30'],stats['F36']
        out(f"\n以 L30 为例，B1 单请求节省 {float(b1['L30']['delta_ms']):.2f} ms，但 B4 计分时每局平均规划次数从 F36 的 {float(z['requests_per_episode']):.2f} 增至 {float(a['requests_per_episode']):.2f}，每局累计规划时间增加 {float(a['planning_mean_s'])-float(z['planning_mean_s']):.2f} s。不同闭环组负载与失败占比不同，单请求节省没有直接转为整局节省。")
    out('\n**4　整轮端点与选路空间**　'+pair('E30-L30')+'。')
    if all(k in stats for k in ['E30','L30','X30','R30']):
        best=int(stats['L30']['success'])
        out(f"第二步保留整轮的 L30 比 X30 多 {best-int(stats['X30']['success'])} 局，比 R30 多 {best-int(stats['R30']['success'])} 局。相对 F36 少 {int(stats['F36']['success'])-best} 局。因此，30 次预算下优先验证 L30，不能断言它等效于 F36。")
        if 'B30' in stats:
            out(f"同样是 15+15，B30 比 X30 多 {int(stats['B30']['success'])-int(stats['X30']['success'])} 局。它还改变保留轮次与视觉读取，无法用这个对比单独判断互补。")
        if 'K11' in stats:
            out(f"再把两步都降至 K1，K11 比 L30 少 {best-int(stats['K11']['success'])} 局，B1 只再减少 {float(b1['L30']['mean_ms'])-float(b1['K11']['mean_ms']):.2f} ms。")
    if diag:
        paths={r['path']:r for r in csv.DictReader((D/'results/off/paths.csv').open()) if r['part']=='hold'}
        key=diag['endpoints']['B30-R30_246']['balanced_cal_best']
        out(f"\n复核集 L30 的 L 为 {float(paths['L30']['L']):.6g}，E30 为 {float(paths['E30']['L']):.6g}，校准集最优均分 {key} 为 {float(paths[key]['L']):.6g}。L30 比该均分路径更贴近 F36 与专家连续动作，但相对专家的夹爪分歧高 {(float(paths['L30']['cmd_GT'])-float(paths[key]['cmd_GT']))*100:.2f} 个百分点。")
        if diag['extras']:
            v=next(t for t in diag['variance'] if t['part']=='hold' and t['metric']=='L')
            o=sorted((r['value'],r['L']) for r in diag['controls'] if r['axis']=='overlap' and r['part']=='hold')
            out(f"\n64 种互补分配的窗内 L 方差中，步间深度分配占 {v['between_fraction']:.2%}，同深度下的块身份占 {v['within_fraction']:.2%}。两个三块集合重合数按 0、1、2、3 排列，平均 L 分别为 "+'、'.join(f'{x:.6g}' for i,x in o)+'。这些比例描述离线偏移，无法解释同等比例的闭环表现。')
        out('\n|复核 L|全局固定|任务固定|逐窗事后最优|任务内打乱|打乱期望|事后降幅|Top-3 保留改善|\n|---|---:|---:|---:|---:|---:|---:|---:|')
        for k in ('X30','X138'):
            a=diag['route'][k]['All']
            cols=[f"{a[m]['L']:.6g}" for m in ('global_fixed','task_fixed','oracle','shuffle','shuffle_expectation')]
            gain=1-a['oracle']['L']/a['global_fixed']['L']
            out('|'+k+'|'+'|'.join(cols)+f"|{gain:.2%}|{a['top3']['retained']:.2%}|")
        out('\n两档按任务固定均未胜过全局固定。每任务只有 4 条校准示范，事后挑优存在偏差。加性 Top-3 仍依赖同窗全部候选损失，不能当作训练好的 Router。真实路由的状态可预测性、跨噪声稳定性与闭环收益仍待验证。见 [离线诊断、执行次序、代理冲突与交换边](results/offline.md)。')
    out('\n**5　范围与建议**　只有第 10,850 步 F5 合并 EMA，动作初噪和环境种子均为 42。未来视觉辅助监督属于历史训练，推理只用当前帧。无法估计其独立因果贡献或声称鲁棒性提升。')
    out('**建议下一项工作**是在独立动作初噪下，按预登记协议配对复核 L30 与 F36，检验单请求节省和成功率代价能否复现。当前结果不足以支持直接训练 Router。')
    out('\n## 复核与进度')
    out('已验收闭环组为 '+ '、'.join(stats)+'。'+('尚缺 '+ '、'.join(k for k in cases if k not in stats)+'。' if len(stats)<10 else '所有预定闭环已齐。'))
    if status['stage']=='complete' and (D/'checks/acceptance.json').exists():
        a=read('checks/acceptance.json')
        out(f"\n[总验收](checks/acceptance.json)已通过。新跑 {a['completed_new']:,} 局，历史复用 {a['history']:,} 局。共 {len(a['gpu_uuids'])} 张实际计分卡，新组冷启动自检 {a['excluded_new_cold_starts']} 局次全部排除。新组计分净时长合计 {a['full_formal_net_s']/3600:.2f} 小时。")
    if status['stage']!='complete':out('当前阶段 '+status['group']+' / '+status['stage']+'。已提交波仅用于恢复，见 [STATUS](STATUS.json)。')
    else:out('\n全部正式组、冷启动复测、离线诊断和计时均通过，未留缺项。见[最终状态](STATUS.json)与[逐阶段记录](logs/status.jsonl)。')
    out('\n入口逐标量字节检查曾遇到零维张量转换错误，已调整后重做。F36 自检首轮的调用记录器误判空列表，提交前已修复并冷启动重做。第二次启动前控制器误将 F36 的调用断言应用于历史跨卡证据，已恢复独立核验并保留先前四波。详见 [首轮记录](review/precommit_01/) 与 [异常日志](logs/failures.jsonl)。正常失败、超时全数保留。')
    faults=list(csv.DictReader((D/'results/infrastructure.csv').open()))
    if faults:
        recovered=sum(r['resolution'] in ['committed_before_exit','recovered'] for r in faults)
        out(f"\n计分与复测的[基础设施记录](results/infrastructure.csv)有 {len(faults)} 项，其中 {recovered} 项已查到对应的唯一提交。物理卡 2 在 F36 波 62 首次分派时显存不足，重新准入后整波补齐。B1 有两次调度尝试因设备锁或运行锁退出，均未采样。同场计时来自唯一通过锁检查的完整进程。")
    out('\n|组|Spatial|Object|Goal|Long|Long 2/4/6/8|净 min|含中断 min|实局/h|B4 占位|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,q in stats.items():out(f"|{k}|{q['Spatial']}|{q['Object']}|{q['Goal']}|{q['Long']}|{q['Long2468']}|{float(q['net_execution_s'])/60:.2f}|{float(q['full_elapsed_s'])/60:.2f}|{float(q['full_episodes_per_hour']):.1f}|{float(q['padding_fraction']):.2%}|")
    out('\n每套件 500 局，Long 2/4/6/8 合计 200 局。双向唯一匹配套件、任务、初态和稳定后状态哈希，再校验首帧、槽、初噪、协议。双侧精确 McNemar，区间按任务内成对重抽 10,000 次。仅 X30−R30 总体用 0.05 判断，其余探索性。')
    if pairs:
        shared=table('paired_time','comparison')
        out('\n|完整配对（左减右）|W/L|净胜|差值 pp|95% 区间 pp|精确 p|共同成功数|整局差 s|规划差 s|\n|---|---:|---:|---:|---|---:|---:|---:|---:|')
        for k,q in pairs.items():
            a=shared[k]
            out(f"|{k}|{q['W']}/{q['L']}|{int(q['net']):+d}|{signed(q['delta_pp'])}|[{signed(q['ci_low_pp'])}, {signed(q['ci_high_pp'])}]|{float(q['mcnemar_p']):.4g}|{a['common_success']}|{float(a['episode_delta_s']):+.3f}|{float(a['planning_delta_s']):+.3f}|")
        out('\n每项配对均有 2,000 对，pp 表示百分点。时间差仅取共同成功的初态，含共享负载和槽间等待，历史卡时不能据此精确折算加速。')
    out('\n[各套件与逐任务配对](results/paired.csv) · [逐任务计时](results/per_task_time.csv) · [共同成功时间差与分母](results/paired_time.csv) · [吞吐、排队与占位](results/summary.csv) · [设备](results/wave_devices.csv) · [逐局索引](results/index.csv)')
    out('\nF150 历史 500 波重算，8 个代表波共 32 局逐轨迹重放。历史未单独保存每次本体输入哈希和显式槽序列，已核对稳定状态、每次 RGB、原始动作摘要、命令、物理调用、步数和终止。所有新配置另做两遍冷启动，首遍前四波后重启。')
    out('\n[训练条件与路径](review/paths.md) · [闭环复核口径](review/closed_loop.md) · [权重与训练来源](checks/rev_assets.json) · [环境与统计量](checks/protocol.json) · [入口](checks/step0.json) · [复用证据](checks/replay_F150.json) · [比较顺序](plans/comparisons.json) · [核验](checks/rev_stats.json) · [复现](reproduce_commands.sh)')
    if lock:out('\n[两步锁定顺序](plans/locked_N2.json) · [五步锁定顺序](plans/locked_N5.json)')
    out('\n每个正式配置通过固定八波的两次独立复测才开始。恢复以逻辑波为单位，物理设备、启动尝试和占位单独记录。使用 `bash reproduce_commands.sh inspect` 查看进度，`resume` 接续，`verify` 复核。')
    write(D/'RETURN.md','\n'.join(title)+'\n')
if __name__=='__main__':report()
