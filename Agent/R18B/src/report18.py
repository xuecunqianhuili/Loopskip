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
    s=read('results/summary.json');j=read('checks/stats_audit.json');r=read('results/resources.json')
    w=read('checks/waves_audit.json');lat=read('results/latency.json');hist=read('checks/history18.json')
    assert j['status']==r['status']==w['status']==lat['status']==hist['status']=='PASS'
    assert s['episodes']==j['episodes']==w['episodes']==2000 and s['success']==w['success']==j['success']
    assert s['prefix_anomalies']==j['prefix_anomalies']==s['violations']==0
    count=s['success'];x=s['suite_success'];main,lg=s['paired'][:2]
    assert main['left']=='R17' and main['right']=='R18B' and main['scope']=='all' and lg['scope']=='Long'
    assert main['net']==1944-count==s['discord_net']+s['agreement_net']
    B={z['right']:z for z in s['paired'] if z['scope']=='all'}
    b,p=B['BS2-42'],B['P42'];cases=lat['cases'];extra=lat['extra']
    b1=cases['R18B']['mean_ms'];old=cases['R17']['mean_ms'];gap=extra['R17']
    evidence=main['p_exact']<.05 and main['low95_pp']*main['high95_pp']>0
    if main['net']>0:sign='原提案在本样本多赢 '+str(main['net'])+' 局'
    elif main['net']<0:sign='固定 123 在本样本多赢 '+str(-main['net'])+' 局'
    else:sign='两种执行方式在本样本总分持平'
    if evidence:note='配对检验和区间均支持这一方向'
    else:note='配对结果未显示清晰的选块增量，不能据此断言等效'
    if evidence and main['net']<0:rec='在这两种动态方法中建议保留 R18B，理由是固定 123 在同一开关下有配对优势'
    elif evidence:rec='在这两种动态方法中建议保留 R17，理由是执行原提案有配对优势'
    elif main['net']<=0 and gap['mean_ci95_ms'][1]<0:rec='在这两种动态方法中建议保留 R18B，样本成功数未减少且同场延迟较低，真实成功率差仍有不确定性'
    else:rec='在这两种动态方法中建议暂保留原 R17，当前证据不足以确认改用固定 123 能稳定改善成功率或在保持成功率的同时降低延迟'
    low,high=gap['mean_ci95_ms']
    timing_note='区间跨过零，本次没有观察到明确的单请求提速' if low<=0<=high else ('同场测量中固定 123 更快' if high<0 else '同场测量中执行原提案更快')
    summary=f"""# R18B｜开关保持 R17，接受后固定执行 123

{tab(['总成功','Spatial','Object','Goal','Long','平均整局','R18B B1','同场 R17 B1'],[[f"{count}/2,000 · {pc(count/2000)}"]+[f"{x[k]}/500" for k in ('libero_spatial','libero_object','libero_goal','libero_10')]+[f"{s['mean_s']:.2f} s",f"{b1:.2f} ms",f"{old:.2f} ms"]])}

**主比较 R17 − R18B**　{main['W']} 胜 {main['L']} 负，净 **{main['net']:+d} 局**（{main['pp']:+.2f} 个百分点），任务内配对重抽 95% 区间 **{ci(main)} 个百分点**，双侧精确 McNemar p = {main['p_exact']:.6g}。Long 为 {lg['W']} 胜 {lg['L']} 负，净 {lg['net']:+d} 局。

**实际干预**　{s['overrides']:,} 次，涉及 {s['override_episodes']:,} 局。首次分歧异常 {s['prefix_anomalies']} 局。另 {s['no_intervention_episodes']} 局无覆盖，命令、控制步数和终局全部一致。同场 B1 的 R18B − R17 为 {gap['mean_ms']:+.2f} ms，95% 区间 {iv(gap['mean_ci95_ms'])} ms。{timing_note}。

1. 在原 Gate 条件下，{sign}，{note}。
2. 固定 123 后按输入动态开关，相对始终 BS2-42 净 {b['net']:+d} 局，相对始终 P42 净 {p['net']:+d} 局。
3. {rec}。"""
    sections=[summary];add=sections.append
    order=['libero_spatial','libero_object','libero_goal','libero_10'];short=['Spatial','Object','Goal','Long']
    add('## 正式成绩和配对')
    add(tab(['方法','总成功 / 2000']+[f'{k} / 500' for k in short],[[z['method'],z['total']]+[z[k] for k in order] for z in s['scores']]))
    add('各行按左减右。W 为仅左成功，L 为仅右成功。区间和差值的单位为百分点。主比较固定为全量 R17 − R18B，其他比较用于解释。')
    add(tab(['左 − 右','范围','W/L','同胜','同败','净局数','差值','95% 区间','精确 p'],[[z['left']+' − '+z['right'],z['scope'],f"{z['W']}/{z['L']}",z['common_success'],z['common_failure'],f"{z['net']:+d}",f"{z['pp']:+.2f}",ci(z),f"{z['p_exact']:.6g}"] for z in s['paired']]))
    add('每项按任务、初态号、套件及稳定后状态哈希一对一配对。另核对原波槽、首帧、初噪及存档中的首个输入和本体哈希。F150 缺少后两项，保留其可比字段。每个任务内成对重抽 50 个初态，共 20,000 轮，种子 42，按分位数报告区间。双侧精确 McNemar 检验仅用分歧对，零分歧时 p=1。未检出显著差异不能证明等效。')
    add('## 静态分组与选块增量')
    groups=s['groups']
    add(tab(['P42 / BS2-42','局数','R17 成功','R18B 成功','W/L','R17 − R18B'],[[g,z['n'],z['R17'],z['R18B'],f"{z['W']}/{z['L']}",f"{z['net']:+d}"] for g in ('11','10','01','00') for z in [groups[g]]]))
    reduced=[g for g in ('11','10','01','00') if groups[g]['net']<0]
    add(f"""两个静态方法结局不同的 77 局贡献 {s['discord_net']:+d} 局，结局相同的 1,923 局贡献 {s['agreement_net']:+d} 局，合计 {main['net']:+d} 局。R17 在双败组挽回的 6 局中有 {s['retained_rescues']} 局 R18B 也成功。R17 在双胜组损失的 16 局中有 {s['retained_damage']} 局 R18B 也失败。{'固定执行后组内净胜的组为 '+'、'.join(reduced)+'。' if reduced else '没有分组出现固定执行的正净胜。'}分组只描述样本构成，不能由终局相同推断路由相同。""")
    f=csvrows('first_differences');assert len(f)==2000
    def split(field,scale,off):
        v=Counter()
        for z in f:
            if z['intervention']=='0':continue
            col=z[field];t=int(z['first_mask_difference'])*scale+off
            key='none' if not col else 'later' if int(col)>t else 'same' if int(col)==t else 'early'
            v[key]+=1
        assert not v['early'] and sum(v.values())==s['override_episodes']
        return [v['same'],v['later'],v['none']]
    diff=[['规划动作',*split('first_action_difference',1,0)],['实际执行命令',*split('first_command_step_difference',8,0)],['后续输入',*split('first_input_difference',1,1)]]
    add('## 首次分歧与同前缀核验')
    add(f"""以历史 R17 第一次接受非 123 提案的位置 t 定义干预机会。每个原槽在 t 之前核验输入、执行掩码、规划动作和已执行命令，含 t 的同输入前缀核验了 {s['prefix_heads_checked']:,} 个原提案、最高分、分差、Gate 分数和接受位。全部 {s['override_episodes']} 个有机会的局均在 t 首次改用 123，W/L 为 {s['intervention_W']}/{s['intervention_L']}。其余 {s['no_intervention_episodes']} 局中 {s['R17_pure_P42']} 局全程 P42，另 {s['no_intervention_switching']} 局仅在空集与 123 之间选择，均与原 R17 全程一致。主分母始终为 2,000。""")
    add(tab(['仅有覆盖机会的局','最早可能时刻即不同','更晚不同','无可比差异'],diff))
    add('规划动作、执行命令和后续输入的最早可能时刻分别为 t、8t 和 t+1，序号从 0 起。仅比较双方均有的条目。终止后没有观测的情形不虚构差异。分开后分别根据各自观测重新规划，不再要求同序号路由一致。逐请求表 r17_same_input 是 R18B 当前输入在原规则下的路径，未执行额外动作前向。')
    add('## 开关、覆盖和物理调用')
    add(tab(['范围','请求','接受率','开 / 关','变化 / 相邻','变化率','掩码种数','非空换块','末步 27 / 30 层次数','27 / 30 层占比','违规','非 123 提案 / 涉及局','覆盖 / 涉及局'],[[nm,z['requests'],pc(z['accept_rate']),f"{z['opens']}/{z['closes']}",f"{z['switches']}/{z['adjacent']}",pc(z['switch_rate']),z['distinct_masks'],z['nonempty_changes'],f"{z['split_last']}/{z['full_last']}",f"{pc(z['split_fraction'])} / {pc(z['full_fraction'])}",s['violations'],f"{z['non123_proposals']}/{z['non123_episodes']}",f"{z['overrides']}/{z['override_episodes']}"] for nm,z in [('全量',s)]+[(short[i],s['by_suite'][k]) for i,k in enumerate(order)]]))
    add(f"""原提案相邻变化 {s['proposal_changes']:,} 次。实际末步 27 层占 {pc(s['split_fraction'])}，30 层占 {pc(s['full_fraction'])}，每套件违规均为 0。R17 的 40,451 个请求中接受 8,489 次，Gate 开关变化 3,516 次，另有 2,246 次连续非空换块。两方法均保留原 Selector 与以原提案为条件的 Gate，轨迹分开后接受率可以不同。

每请求逻辑调用固定 42 次，合计 {s['logical_calls']:,} 次。B4 共 {s['batches']:,} 批，其中混合批 {s['mixed_batches']:,}（{pc(s['mixed_fraction'])}），同质批次调用 42 次，混合批次调用 45 次，整批物理调用累计 {s['physical_calls']:,} 次，平均 {s['mean_physical']:.3f} 次/批。占位 {s['padding']:,} 个槽次，比例 {pc(s['padding_fraction'])}。""")
    add('## 同卡同步 B1')
    add(f"设备 GPU {lat['gpu']}，UUID `{lat['uuid']}`。40 个任务各取已锁定的 0、17、34 号初态真实输入。同轮六种方法共用相同输入和噪声，轮换并正逆平衡，每条预热 20 次，再计时 120 次。主计时不插桩，从输入处理到后处理及同步结束。按完整轮次重抽 20,000 次，种子 42。差值为 R18B 减参照，均值比为参照除以 R18B。")
    add(tab(['方法','均值 ms [95% 区间]','p50','p95','差 ms [95% 区间]','均值比 [95% 区间]'],[[k,f"{v['mean_ms']:.2f} [{v['mean_ci95_ms'][0]:.2f}, {v['mean_ci95_ms'][1]:.2f}]",f"{v['p50_ms']:.2f}",f"{v['p95_ms']:.2f}",f"{z['mean_ms']:+.2f} {iv(z['mean_ci95_ms'])}" if z else '—',speed(z) if z else '—'] for k in ['F150','F60','P42','BS2-42','R17','R18B'] for v,z in [(cases[k],extra.get(k))]]))
    mod={(z['case'],z['source'],z['module']):float(z['mean_ms']) for z in csvrows('module_latency')}
    add(tab(['插桩回放均值 ms','计时域','R17','R18B'],[[label,domain]+[f'{mod[k,domain,name]:.3f}' for k in ('R17','R18B')] for domain,name,label in [('host','input','图像及本体准备'),('host','lookup','文本查找'),('stream','vae','VAE'),('stream','vision_prefill','视觉主干'),('stream','pool','特征池化'),('stream','normalize','标准化'),('stream','selector','Selector'),('stream','gate','Gate'),('stream','path_copy','路径复制与覆盖'),('stream','dispatch','分派'),('host','path_host_wait','主机等待'),('aggregate','action_step_1','动作第一步'),('aggregate','action_step_2','动作第二步'),('stream','scheduler','原生网格'),('stream','1.update','求解更新 1'),('stream','2.update','求解更新 2'),('stream','inverse_minmax','反归一化'),('host','gripper','夹爪映射'),('host','final_sync','最终同步')]]))
    add('模块回放与主计时分离，主机时间可与设备重叠，动作步包含该步更新，表内条目不可直接相加。F150 与 F60 的差异包含去噪步数变化，不归因于选块。原始计时保留每轮输入键、顺序、实际路径、UUID、同卡其他进程和负载采样轮号。')
    add('## 批量评测耗时与资源')
    add(f"""正式评测墙钟 {r['eval_wall_s']/3600:.3f} 小时，{r['eval_episodes_per_h']:.1f} 局/小时，因无可用评测进程累计等待 {r['eval_wait_s']:.1f} 秒，评测进程合计 {r['eval_worker_h']:.3f} 卡时（含加载、逐卡复核与退出），其中实际波内 {r['eval_wave_card_h']:.3f} 卡时。两轮冷启动各耗时 {r['stages']['repeatA']['wall_s']:.1f}、{r['stages']['repeatB']['wall_s']:.1f} 秒。B1 独立任务 {r['stages']['latency']['wall_s']:.1f} 秒，与主流程重叠的时段只计一次。

R18B 从稳定结束至本槽终止，含失败和超时，均值 {s['mean_s']:.3f} 秒，p95 为 {s['p95_s']:.3f} 秒，成功局均值 {s['success_mean_s']:.3f} 秒。平均每局累计规划 {s['mean_planning_s']:.3f} 秒，{s['mean_requests']:.3f} 次规划、{s['mean_control_steps']:.2f} 控制步。与 R17 共同成功 {s['R17_common_success']} 局，其上 R17 与 R18B 分别平均 {s['R17_common_s']:.3f} 和 {s['R18B_common_s']:.3f} 秒。共享负载、控制步数和测量时段均有影响，整局墙钟不能替代同场 B1。""")
    add('## 复核与适用边界')
    add(f"""只改动 [执行器](src/dynamic18.py) 在原 Gate 输出后送给分派器的编号。空集为 0，组合表中 123 的编号为 1。F5、Min-Max、R17 Router 全部冻结，训练和新增标签数均为 0。R17 权重 SHA256 为 `{hist['r17_router']}`。本次部署清单 SHA256 为 `{s['deployment_sha256']}`。B1 和原位 B4 各自与原版比较了特征、20 个分数、提案、分差、Gate 输入及输出、开关、原槽 K/V、速度和环境命令。覆盖接受其他提案、接受 123、拒绝、换槽及占位。零分拒绝，非有限值报错。隔离中断测试、逐卡及两个独立冷启动均已通过，64 局自检全部排除。

封版前修复了两处检查问题。对共享 harness 显式指定 Git 目录和工作树做只读验签，未更改全局配置。BF16 逐位检查改用原始字节视图，避免直接转换为 NumPy 的类型错误。原始失败记录保存在 [执行日志](logs/failures.jsonl)，两次问题均发生在正式计分之前。此次运行签名为 `{read('plans/run.json')['signature']}`。

此结果限定在当前提案网络、Gate、固定 123 和确定性协议。不能推断可删除 Selector，不能推断为 123 重训 Gate 的表现，也不能外推到其他固定组合。未追加训练、打标、基线全评或其他掩码试验。""")
    add("""[部署与签名](plans/deployment.json) · [代码差异](review/r17_to_r18b.diff) · [首次分歧](results/first_differences.csv) · [分组](results/groups.csv) · [配对](results/paired.csv) · [逐局](results/episodes.csv) · [逐请求](results/requests.csv) · [40 任务](results/per_task_time.csv) · [B4](results/batches.csv) · [同场计时](results/b1_samples.csv) · [模块](results/module_latency.csv) · [资源](results/resources.json) · [独立验收](checks/acceptance.json)

只读复核与幂等入口如下。

```bash
cd /home/jmguo/code/LooSkip/Agent/R18B
bash reproduce_commands.sh --verify
bash launch.sh
```""")
    text(ro,'review/diagnosis.md',summary+'\n\n'+'\n\n'.join(sections[6:13])+'\n')
    text(ro,'RETURN.md','\n\n'.join(sections)+'\n')
    print('report verified',main,flush=True)
if __name__=='__main__':report('--verify' in sys.argv)
