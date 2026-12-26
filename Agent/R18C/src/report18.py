"""Only materialize results after the independent official and B1 audits."""
import csv,json,sys,math,statistics
from collections import Counter
from pathlib import Path
from common import read,digest
from evalproto import atomic
def tab(head,rows):
    line=lambda r:'| '+' | '.join(str(z) for z in r)+' |'
    return '\n'.join([line(head),line(['---']*len(head))]+[line(row) for row in rows])
def ci(z):return f"[{z['low95_pp']:+.2f}, {z['high95_pp']:+.2f}]"
def iv(x):return f'[{x[0]:+.2f}, {x[1]:+.2f}]'
def speed(x):return f"{x['ratio']:.3f}× [{x['ratio_ci95'][0]:.3f}, {x['ratio_ci95'][1]:.3f}]"
def pc(x):return f'{x:.2%}'
def csvrows(name):
    with (Path('results')/(name+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def text(ro,p,b):
    if ro:assert Path(p).read_text()==b,p
    else:atomic(Path(p),b.encode(),True)
def report(ro=False):
    s=read('results/summary.json')
    j=read('checks/stats_audit.json');w=read('checks/waves_audit.json')
    r=read('results/resources.json');lat=read('results/latency.json')
    h=read('checks/history18.json');dep=read('plans/deployment.json')
    assert all(z['status']=='PASS' for z in (j,w,r,lat,h))
    assert s['episodes']==w['episodes']==j['episodes']==2000 and s['success']==w['success']==j['success']
    assert s['requests']==w['requests']==j['requests']==s['full_last'] and not s['violations']
    allscores={z['method']:z for z in s['scores']}
    pairs={(x['right'],x['scope']):x for x in s['paired']}
    x=pairs['F150','all'];lg=pairs['F150','Long'];b=pairs['BS5-90','all'];p=pairs['P90-B','all']
    assert x['net']==s['success']-1941 and x['left']=='R18C'
    cases=lat['cases'];extras=lat['extra']
    order=['libero_spatial','libero_object','libero_goal','libero_10']
    names=['Spatial','Object','Goal','Long']
    budgets={'F150':150,'BS5-90':90,'P90-B':90,'R18C':90,'F60':60,'BS2-42':42,'P42':42,'R17':42}
    def pairline(v):
        return f"{v['W']} 胜 {v['L']} 负，净 {v['net']:+d} 局（{v['pp']:+.2f} 个百分点，95% 区间 {ci(v)}，p = {v['p_exact']:.5g}）"
    def same_n(keys):
        rows=[]
        for k in keys:
            d=allscores[k];v=cases[k]
            rows.append([k,budgets[k],f"{d['total']}/2000 · {pc(d['total']/2000)}",d['libero_10'],
                         f"{v['mean_ms']:.2f}",f"{v['p50_ms']:.2f}",f"{v['p95_ms']:.2f}",f"{cases[keys[0]]['mean_ms']/v['mean_ms']:.3f}×"])
        return tab(['策略','逻辑调用','总成功','Long / 500','B1 均值 ms','p50','p95','同 N 全深耗时 / 本行耗时'],rows)
    def saving(key):
        z=extras[key]
        return f"**{speed(z)}**，节省 **{-z['mean_ms']:.2f} ms**，占全深延迟 **{z['saving_pct']:.2f}%**"
    def evidence(v):
        if v['p_exact']>=.05 or v['low95_pp']<=0<=v['high95_pp']:
            return '配对证据不足以确认差异，也不能据此认定等效'
        return '本样本的配对检验与区间支持'+('正净差' if v['net']>0 else '负净差')
    sections=[];add=sections.append
    add('# R18C-N5-90｜冻结 R17 路由器，迁移到五步原生网格')
    add(f"""**五步主比较**　R18C 成功 **{s['success']:,}/2,000（{pc(s['success']/2000)}）**，相对 F150 为 {pairline(x)}。同 N 加速比为 {saving('R18C_F150')}。

**同预算 90 次**　R18C 相对 BS5-90 净 {b['net']:+d} 局，相对 P90-B 净 {p['net']:+d} 局。Long 成功 {s['suite_success']['libero_10']}/500，相对 F150 为 {pairline(lg)}。""")
    add('### 五步 · d = 0.2')
    add(same_n(['F150','P90-B','BS5-90','R18C']))
    add('### 两步 · d = 0.5')
    add(same_n(['F60','P42','BS2-42','R17']))
    add(f"两步 F60 / R17 为 {saving('R17_F60')}。表内 B1 使用本轮同卡配对计时，区间按完整输入轮次重抽。仅 R18C 为本轮新增闭环。")
    add('## 迁移结论')
    add(f"""相对 F150，{evidence(x)}。相对同预算 BS5-90，{evidence(b)}。相对 P90-B，{evidence(p)}。这些比较只适用于本次冻结映射与指定初态。

R17 的 Selector 来自两步动作误差监督，Gate 保留 R16 隐藏层，最后一层由 R17 的单次干预终局差拟合。本轮 16 个张量逐位不变。每次用当次 30 层视觉、文本和本体形成 7,176 维输入，保留 20 个提案得分与 7,184 维 Gate 输入。Gate 严格为正时执行原提案，其余执行空集。仅在第 3、4 次去噪对原槽 9–14 做互补分配，第 5 次全深。没有强制 123、额外两步推理、跨请求缓存、重训、打标、阈值调整或路径搜索。

五步 150→90 的端到端差包含整轮缩减、轮内分配和路由开销，不能将其全部归给 Selector。两步为 60→42，路由作用在第 1 轮。预算比例和路由位置均不同，跨 N 的绝对差不能用于单独归因。""")
    add('## 逐局配对')
    add(tab(['方法','总成功']+names,[[k,z['total']]+[z[q] for q in order] for k,z in allscores.items()]))
    add(tab(['R18C 减参照','范围','W/L','同胜','同败','净局数','百分点','95% 区间（百分点）','双侧精确 p'],
        [[z['right'],z['scope'],f"{z['W']}/{z['L']}",z['common_success'],z['common_failure'],f"{z['net']:+d}",f"{z['pp']:+.2f}",ci(z),f"{z['p_exact']:.6g}"] for z in s['paired']]))
    add('W 指仅 R18C 成功。按套件、任务、初态号、稳定后状态哈希一对一配对，同时核对波槽、首帧、噪声和保留的输入与本体。F150 缺少直接输入和本体哈希，其余共同字段已核。每任务内配对重抽 50 个初态，共 20,000 轮，种子 42。双侧精确 McNemar 检验以分歧局为分母，无分歧时 p 为 1。主比较为全量 R18C 减 F150，其他结果作辅助分析。')
    add('## 同场 B1 差值与比值')
    add(f"GPU {lat['gpu']}，A800，UUID {lat['uuid']}。40 任务各用 0、17、34 号初态的真实输入。每条预热 20 次，正式同步计时 120 次。每轮共用同一输入和噪声，八条路径正逆交错，每一方法在每个顺序位置出现 15 次。完整轮次配对重抽 20,000 次，种子 42。差值为目标减参照，负数表示目标更快。比值为参照均值除以目标均值，节省比例以参照为分母。")
    add(tab(['目标','参照','目标 − 参照 ms [95% 区间]','参照 / 目标 [95% 区间]','节省 % [95% 区间]'],
        [[k.split('_')[0],k.split('_')[1],f"{z['mean_ms']:+.2f} {iv(z['mean_ci95_ms'])}",speed(z),f"{z['saving_pct']:+.2f} {iv(z['saving_ci95_pct'])}"] for k,z in extras.items()]))
    delta=cases['F150']['mean_ms']-cases['F60']['mean_ms']
    add(f"F150 / R17 只作跨 N 的总系统参考。沿 F150 → F60 → R17 拆分均值，减少三次全深去噪的时间差为 {delta:.2f} ms，两步内进一步由 60 改至 42 次调用的时间差为 {-extras['R17_F60']['mean_ms']:.2f} ms。后者包含路由与跳层。")
    mod={(z['case'],z['source'],z['module']):float(z['mean_ms']) for z in csvrows('module_latency')}
    topics=[('host','input','图像及本体准备'),('host','lookup','文本查找'),('stream','vae','VAE'),('stream','vision_prefill','视觉主干'),('stream','pool','特征池化'),('stream','normalize','标准化'),('stream','selector','Selector'),('stream','gate','Gate'),('stream','path_copy','路径复制'),('stream','dispatch','分派'),('host','path_host_wait','主机等待'),('stream','scheduler','求解网格')]
    topics.extend([('aggregate',f'action_step_{i}',f'动作步 {i}（含更新）') for i in range(1,6)])
    topics.extend([('stream',f'{i}.update',f'求解更新 {i}') for i in range(1,6)])
    topics.extend([('stream','inverse_minmax','反归一化'),('host','gripper','夹爪映射'),('host','final_sync','最终同步')])
    add(tab(['插桩回放均值 ms','计时域','R18C','R17'],[[z,domain]+[f'{mod[k,domain,m]:.3f}' if (k,domain,m) in mod else '—' for k in ('R18C','R17')] for domain,m,z in topics]))
    add('主计时从预处理开始，含同步、分派、动作和后处理。上表为独立插桩回放，主机和设备时间可重叠，更新已包含在各动作步，不可逐行相加。所有八条路径的分项见 [模块表](results/module_latency.csv)。')
    add('## 路由与批量执行')
    add(tab(['范围','实际请求','拆分率','非 123 次 / 总请求','开 / 关','连续非空换块','掩码变化 / 机会','变化率','常用掩码与次数'],
        [[nm,z['requests'],pc(z['split_fraction']),pc(z['non123_fraction']),f"{z['opens']}/{z['closes']}",z['nonempty_changes'],
          f"{z['switches']}/{z['adjacent']}",pc(z['switch_rate']) if z['switch_rate'] is not None else '—',z['common_masks']]
         for nm,z in [('全量',s)]+[(nm,s['by_suite'][q]) for nm,q in zip(names,order)]]))
    ratio='无拆分' if s['non123_given_split'] is None else pc(s['non123_given_split'])
    common=max(s['routing'],key=lambda z:z['executed'])
    add(f"""共 {s['splits']:,} 次接受，非空且非 123 为 {s['non123_exec']:,} 次，占拆分请求 {ratio}。使用了 {s['distinct_masks']} 种掩码，最常见的 {common['mask']} 占 {pc(common['execution_rate'])}。同局相邻机会只计实际规划，开关变化 {s['gate_changes']:,} 次，提案变化 {s['proposal_changes']:,} 次。第 5 步全深 {s['full_last']:,}/{s['requests']:,}，违规 {s['violations']}。同一真实 B1 输入下，五步与两步特征存在逐位差异的轮次为 {len(lat['feature_difference_rounds'])}/120，详见 [计时原始索引](results/latency.json)。""")
    add(tab(['掩码','提案数','提案频率','实际次数','实际频率','涉及局','涉及任务'],[[z['mask'],z['proposed'],pc(z['proposal_rate']),z['executed'],pc(z['execution_rate']),z['episodes'],z['tasks']] for z in s['routing']]))
    hist='、'.join(f'{k} 次调用有 {n} 批' for k,n in sorted(w['calls_histogram'].items()))
    add(f"""每请求固定 90 次逻辑调用，合计 {s['logical_calls']:,} 次。B4 物理调用按活跃槽集合核验为 90 加并集大小减交集大小。共 {s['batches']:,} 批、{s['physical_calls']:,} 次物理调用，均值 {s['mean_physical']:.3f} 次/批，混合批占 {pc(s['mixed_fraction'])}，占位率 {pc(s['padding_fraction'])}。{hist}。

正式闭环墙钟 {r['eval_wall_s']/3600:.3f} 小时，每小时 {r['eval_episodes_per_h']:.1f} 局。调度等待 {r['eval_wait_s']:.1f} 秒，含加载与复放共 {r['eval_worker_h']:.3f} 卡时，波内 {r['eval_wave_card_h']:.3f} 卡时。单独计时任务墙钟 {r['stages']['latency']['wall_s']:.1f} 秒。平均整局 {s['mean_s']:.3f} 秒，p95 为 {s['p95_s']:.3f} 秒，含所有超时。从稳定结束计至本槽终止，排除后续占位。共享负载影响整局耗时，不能用 B4 吞吐推算 B1。""")
    add('## 签名、门禁与复现')
    add(f"""R10F 合并 F5 EMA 第 10,850 步，原生 Min-Max，FP32 权重及 BF16 autocast。环境和规划噪声种子均为 42。空集与 123 分别对齐 P90-B 和 BS5-90，验证五步的原槽、视觉 K/V、速度和中间状态。全 21 计划、静态占位、混合槽、逐卡复放、半写中断恢复及双冷启动均通过，64 局自检不计分。训练和打标数均为 0。

R17 权重 SHA256 为 {dep['router_sha256']}。R18C 运行签名为 {read('plans/run.json')['signature']}。记录包含 500 个固定波、40 个任务、每任务 50 个唯一初态。全部正常失败和超时保留。

[部署](plans/deployment.json) · [只读验收](checks/acceptance.json) · [逐局](results/episodes.csv) · [逐请求](results/requests.csv) · [批次](results/batches.csv) · [路由分布](results/routing.csv) · [任务耗时](results/per_task_time.csv) · [配对](results/paired.csv) · [逐局配对](results/pairs_by_episode.csv) · [同场原始样本](results/b1_samples.csv) · [同场差值](results/b1_paired.csv) · [卡时](results/resources.json)""")
    add('在 /home/jmguo/code/LooSkip/Agent/R18C 运行 bash reproduce_commands.sh --verify 可只读复核。异常中断时运行 bash launch.sh 自动验签接续，已验收的 DONE 只返回报告路径。')
    text(ro,'review/diagnosis.md','\n\n'.join(sections[:10])+'\n')
    text(ro,'RETURN.md','\n\n'.join(sections)+'\n')
    print('R18C full signed report checked',x,flush=True)
if __name__=='__main__':report('--verify' in sys.argv)
