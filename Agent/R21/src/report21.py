"""Render a self-contained Chinese report from audited raw waves. No change to the locked policy."""
import argparse
import csv
import json
import math
import os
import time

from aggregate21 import D, OUT, CASES, EXPECTED, TIERS, REFS, LONG, digest, read, build

NAMES=('Adaptive','Shuffle','R17','BS2-42','P42','F60')
FORCED=('Force39','Force42','Force45')
SHORT={'libero_spatial':'Spatial','libero_object':'Object','libero_goal':'Goal','libero_10':'Long'}

def pct(x):
    return f'{x*100:.2f}%'

def ci(a):
    return f'[{a[0]:+.2f}, {a[1]:+.2f}]'

def table(lines,headers,rows):
    lines.extend(['','| '+' | '.join(headers)+' |','|'+' --- |'*len(headers)])
    for row in rows:
        assert len(row)==len(headers)
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')

def pair(s,ref,scope='all'):
    return next((p for p in s['pairs'] if p['baseline']==ref and p['scope']==scope),None)

def headline(s,lat):
    out=['# R21 · LIBERO 动态计算预算与 Block-Skip']
    if lat is None:
        out.append('\n**B1_PENDING**　闭环核验已通过。同场 B1 尚未完成，未填入历史延迟。')
    display=[]
    for k in NAMES:
        if k in CASES:
            z=s[k]
            cost=z['mean_cost']; per=z['mean_episode_calls']; n=z['n']
            freqs=[pct(z['p'+str(t)]) for t in TIERS]
        else:
            z=s['history'][k]
            cost=z['cost']; per=z['requests']*cost/max(1,z['verified']); n=z['verified']
            freqs=['0%','100%','0%'] if cost==42 else ['—']*3
        b1=f"{lat['cases'][k]['mean_ms']:.2f}" if lat else '待测'
        net=[]
        for ref in ('R17','Shuffle'):
            delta=pair(s,ref)
            if k=='Adaptive':net.append(f"{delta['net']:+d}" if delta else '配对缺口')
            else:net.append('—')
        display.append([k,f"{z['success']}/{n} · {pct(z['success']/max(1,n))}",
            f"{z['long']}/500" if n==2000 else '证据缺口',*freqs,f'{cost:.4f}',f'{per:.2f}',b1,*net])
    table(out,['路径','成功率','Long','39','42','45','调用/请求','调用/局','B1 均值 ms','净胜 R17','净胜 Shuffle'],display)
    a,b=s['Adaptive'],s['Shuffle']
    m=s['budget_match']
    if a['varying_tasks']:
        out.append(f"**预算随观测变化。** Adaptive 在 {a['varying_tasks']}/40 项任务内使用多个档位，其中 {a['switching_tasks']} 项有局内切换。"
                   f"有 {a['switch_episodes']}/2,000 局切换，局内相邻请求的切换率为 {pct(a['switch_rate'])}。")
    else:
        out.append('**未观察到任务内预算变化。** 每项任务内的所有有效请求都使用同一档位。保留这次训练与校准结果。')
    def result(ref):
        z=pair(s,ref)
        if not z:return '有配对证据缺口，不能计算全量净胜。'
        return (f"{z['W']} 胜 {z['L']} 负，净 {z['net']:+d} 局（{z['pp']:+.2f} 个百分点），"
                f"95% 区间 {ci([z['low95_pp'],z['high95_pp']])}，双侧 p={z['p_exact']:.6g}。")
    out.extend(['',f"**主比较**　Adaptive 平均每请求较 R17 {m['delta_R17']:+.4f} 次，"
                f"{'符合' if m['adaptive_R17_ok'] else '超出'}约定的 ±0.10 次范围。"+result('R17'),
                '',f"**随机对照**　Adaptive 平均每请求较 Shuffle {m['delta_Shuffle']:+.4f} 次，"
                f"Shuffle 相对 42 为 {m['shuffle_delta_R17']:+.4f} 次。三档占比差依次为 "+
                '、'.join(f'{x:+.3f}' for x in m['tier_delta_Shuffle_pp'])+
                f" 个百分点，{'满足' if m['adaptive_shuffle_ok'] else '未满足'}预定的近似同预算条件。"+result('Shuffle')])
    conclusions=[]
    for ref,ok in [('R17',m['adaptive_R17_ok']),('Shuffle',m['adaptive_shuffle_ok'])]:
        r=pair(s,ref)
        if not r:continue
        if not ok:
            msg=f'与 {ref} 的预算超差，只能描述两组实际差值。'
        elif r['p_exact']>=.05:
            msg=('在约 42 次调用下，未观察到动态分配相对 R17 的显著成功率提升。' if ref=='R17' else
                 '与预定的单条 Shuffle 随机流相比，也没有显著证据表明按当前观测分配预算能提高成功率。')
        else:
            msg=f"本次配对中 Adaptive 成功率显著{'高于' if r['net']>0 else '低于'} {ref}。"
        conclusions.append(msg)
    if conclusions:
        out.extend(['','**结果解释**　'+''.join(conclusions)+'未显著的差值不能证明无损或等效。'])
    if lat:
        x=lat['extra']
        delta=x['Adaptive']['R17']
        savings=x['Force39']['Force42']
        fast=x['Force39']['R17']
        diff=delta['mean_ms']
        lower,upper=delta['mean_ci95_ms']
        effect='结论仍有不确定性，配对区间包含 0。' if lower<=0<=upper else '配对区间不含 0。'
        out.extend(['',f"**端到端延迟**　同输入强制 39 相对强制 42 为 {savings['mean_ms']:+.2f} ms，"
            f"相对 R17 为 {fast['mean_ms']:+.2f} ms。实际 Adaptive 相对 R17 为 {diff:+.2f} ms，"
            f"95% 区间 {ci(delta['mean_ci95_ms'])} ms。按同场均值，实际分档{'足以' if diff<0 else '未能'}覆盖新增开销。{effect}"])
        overhead=x['Force42']['R17']
        out.extend(['',f"保留 R17 的 42 档动作路径，运行完整新增路由，端到端均值变化为 {overhead['mean_ms']:+.2f} ms，"
                    f"95% 区间 {ci(overhead['mean_ci95_ms'])} ms。强制 39 相对强制 42 的配对区间为 "
                    f"{ci(savings['mean_ci95_ms'])} ms。B1 按 120 份首帧输入平均，闭环预算按全部有效请求平均。"])
    else:
        out.extend(['','**端到端延迟**　待同场 B1 完成后判断省算能否覆盖额外路由开销。'])
    return out

def closed_loop(out,s):
    out.extend(['','## 闭环请求与配对','',
      '每条新策略运行 500 波，每波固定四槽。每一套件 10 项任务，每项使用官方初态 0–49。'
      '先执行 30 步空动作，Spatial、Object、Goal 最多 400 步，Long 最多 700 步。'
      '每次规划执行至多 8 步，遇到终止即停。工程冷启动复跑不计分。'])
    rows=[]
    for k in CASES:
        for q in [v for v in s['by_suite'] if v['case']==k]+[s[k]]:
            rows.append([k,SHORT.get(q.get('suite'),'合计'),f"{q['success']}/{q['n']}",q['requests'],
                *[f"{q['n'+str(t)]} · {pct(q['p'+str(t)])}" for t in TIERS],f"{q['mean_cost']:.4f}",
                f"{q['mean_episode_calls']:.2f}",pct(q['switch_rate']),f"{q['mean_requests']:.2f}",
                f"{q['mean_steps']:.2f}",f"{q['mean_planning_s']:.2f}",f"{q['mean_episode_s']:.2f}",f"{q['p95_episode_s']:.2f}"])
    table(out,['策略','范围','成功','有效请求','39','42','45','调用/请求','调用/局','切换率','规划/局','控制步/局',
               '规划 s/局','整局均值 s','整局 p95 s'],rows)
    out.append('调用/请求 = 42 + 3 × (n45 − n39) / n，n 只含活跃请求。切换率分母为同局相邻请求对数。'
               '整局从稳定初态到成功或超时，计入失败和规划等待。累计规划时间包括批次等待和通信。'
               '逐任务对照见 [40 项任务表](results/tasks.csv)，逐局、逐请求和活跃槽并集分别见 '
               '[episodes.csv](results/episodes.csv)、[requests.csv](results/requests.csv)、[batches.csv](results/batches.csv)。')
    rows=[]
    for k in NAMES:
        if k in CASES:
            z=s[k]; physical=z['physical_calls']
        else:
            z=s['history'][k];physical=z['physical']
        n=z['batches']
        rows.append([k,z['requests'],n,physical,f'{physical/max(1,n):.3f}',pct(z['requests']/max(1,4*n))])
    table(out,['策略','请求','非空 B4 批次','B4 实际调用','调用/批','槽位利用率'],rows)
    out.append('B4 的实际调用按两步分别计算活跃槽的原槽并集，每批为 36 + |∪A| + |∪B|。'
               '终止槽留空，槽位利用率为有效请求数除以四倍非空批次数。每局调用为逐请求逻辑预算之和。')
    table(out,['对照','范围','配对数','W/L','同胜','同败','净局数','百分点','95% 区间（百分点）','双侧 p'],
        [[r['baseline'],r['scope'],r['n'],f"{r['W']}/{r['L']}",r['common_success'],r['common_failure'],
          f"{r['net']:+d}",f"{r['pp']:+.2f}",ci([r['low95_pp'],r['high95_pp']]),f"{r['p_exact']:.6g}"] for r in s['pairs']])
    out.append('正方向均为 Adaptive，W 为仅 Adaptive 成功，L 为仅对照成功。核验套件、任务、初态号、稳定物理状态、波槽、'
               '首帧、本体、首次输入和初噪。各任务内有放回重抽 50 对初态，共 20,000 次，种子 42，取百分位区间。'
               '双侧精确 McNemar 仅使用不一致对。Long 为预定子集，其他参照作描述性比较。')
    if s['pair_gaps']:
        out.extend(['',f"配对证据缺口共 {len(s['pair_gaps'])} 条，受影响的范围未给出全量推断。错配字段见 [summary.json](results/summary.json)。"])
    else:
        out.extend(['','五项对照各 2,000 对均通过验签。[逐局配对](results/pairs_by_episode.csv)及[配对统计](results/paired.csv)保留所有正常超时。'])
    out.extend(['','对 R17，平均预算差绝对值不超过 0.10 次为近似同预算。对 Shuffle，双方还需各自距 42 不超过 0.10 次、'
                '彼此相差不超过 0.10 次，且每档占比相差不超过 2 个百分点。上述条件只用于解释结果，不触发重跑。'
                '一次 Shuffle 仅代表预定随机流。'])

def timing(out,lat):
    out.extend(['','## 同卡同步 B1',''])
    if not lat:
        out.extend(['**B1_PENDING**　可由 `bash launch.sh` 续跑。也可把合格卡编号设为 GPU_ID 后执行以下命令。','',
            '```bash','source env.sh','"$EASY" src/oncard.py "$GPU_ID" src/latency21.py',
            '"$EASY" src/latency21.py --verify','"$EASY" src/report21.py','"$EASY" src/report21.py --readonly','```'])
        return
    assert lat['status']=='PASS'
    out.append(f"设备为共享 A800，UUID 为 `{lat['uuid']}`。每项任务取初态 0、17、34 共 120 个真实输入。"
        '同卡同输入交错正逆序，各路预热 20 次、正式计时 120 次。'
        '同步端到端包含输入、视觉、完整路由、分派、动作、后处理及同步。加速比为 F60 均值除以对应路径均值。'
        '各输入跨路径配对重抽 20,000 次，种子 42。计时期间本实验的闭环队列在其他卡运行，同卡其他作业仍可能影响延迟。'
        '逐次耗时、次序和同卡负载见 [B1 明细](results/b1_samples.csv)。')
    rows=[]
    for k in NAMES+FORCED:
        z=lat['cases'][k]
        assert z['n']==120
        v='—'
        if k!='R17':
            d=lat['extra'][k]['R17']
            v=f"{d['mean_ms']:+.2f} {ci(d['mean_ci95_ms'])}"
        ratio='1.000×'
        if k!='F60':
            j=lat['extra'][k]['F60']
            ratio=f"{j['ratio']:.3f}× {ci(j['ratio_ci95'])}"
        rows.append([k,f"{z['mean_ms']:.2f} {ci(z['mean_ci95_ms'])}",f"{z['p50_ms']:.2f}",f"{z['p95_ms']:.2f}",v,ratio])
    table(out,['路径','均值 ms [95%]','p50 ms','p95 ms','较 R17 ms [95%]','较 F60 加速 [95%]'],rows)
    changes=[lat['extra'][k]['Force42'] for k in ('Force39','Force45')]
    out.append('完整路由后只覆盖最终预算，同一输入下相对强制 42 的变化为 '+
               '、'.join(f"{k} 档 {z['mean_ms']:+.2f} ms {ci(z['mean_ci95_ms'])}" for k,z in zip((39,45),changes))+'。')
    rows=[]
    for k in CASES:
        for t in TIERS:
            z=lat['by_tier'][k][str(t)]
            values=['—']*3 if not z['n'] else [f"{z['mean_ms']:.2f} {ci(z['mean_ci95_ms'])}",f"{z['p50_ms']:.2f}",f"{z['p95_ms']:.2f}"]
            if z['n']:
                d=z['extra_R17'];y=z['extra_F60']
                values.extend([f"{d['mean_ms']:+.2f} {ci(d['mean_ci95_ms'])}",f"{y['ratio']:.3f}× {ci(y['ratio_ci95'])}"])
            else:values.extend(['—','—'])
            rows.append([k,t,z['n'],*values])
    table(out,['实际策略','所选档位','输入数','均值 ms [95%]','p50 ms','p95 ms','较 R17 ms [95%]','较 F60 加速 [95%]'],rows)
    out.append('上表按真实选择分组，各档的输入构成可能不同。强制档位的配对比较覆盖同一组 120 个输入。')
    with (OUT/'module_latency.csv').open(newline='') as f:
        modules={(z['case'],z['module']):float(z['mean_ms']) for z in csv.DictReader(f) if z['source']=='aggregate'}
    def fmt(k,m):
        return f'{modules[k,m]:.3f}' if (k,m) in modules else '—'
    table(out,['插桩回放','视觉 ms','路由 ms','其中预算头 ms','动作 ms','主机等待与同步 ms'],
        [[k]+[fmt(k,m) for m in ('vision_ms','route_ms','budget_ms','action_ms','host_sync_ms')] for k in NAMES+FORCED])
    out.append('插桩回放独立于正式计时，主机等待与 GPU 流可重叠，分项不能直接相加。'
        '详见 [原始轮次](results/latency_raw/)、[逐段耗时](results/module_latency.csv)和[计时统计](results/latency.json)。')

def training(out,deployment,labels,fit,offline):
    t=labels['train']; v=labels['dev']; q=labels['quality']
    old=read('checks/old.json')
    assert old['status']=='PASS' and old['disjoint']['collisions']==0 and old['numerical']['decision_mismatches']==0
    out.extend(['','## 数据、训练与预算校准','',
        f"沿用 R17 的 {t['roots']:,} 条训练根、{v['roots']:,} 条开发根，共 {labels['anchors']:,} 个锚点。"
        f"复核 P42 空干预 {q['smoke_null']} 条、原始非空提案 B {q['smoke_B']} 条，覆盖四套件、早中晚段和夹爪切换。"
        f"另按预定哈希复核 {q['reviewed_suffix']} 条根的 P42 后缀，覆盖 {q['suffix_tasks']} 项任务，差异 {q['mismatches']} 条。"
        f"新增训练分叉 {t['branches']:,} 条、开发分叉 {v['branches']:,} 条。分叉与工程检查均排除在正式计分之外。",
        '', 'A 为 P42，B 为强制执行原始非空提案，F 和 S 为 Fast39 与 Slow45。四路从同一规划前状态出发，'
        '只干预当前块，最多执行 8 个控制步，再用各自的新观测按固定 P42 重规划。'
        'R₄₂ 使用封版 R17 的原始 g，严格大于零取 B，否则取 A。保留平局、负例、同命令与正常超时。'])
    out.extend(['',f"原始训练和开发根与 2,000 个官方初态的碰撞数为 0。全部锚点复用旧 A、B，未替换根。"
        f"用封版 Gate 重算，{old['numerical']['changed_vs_collection_gate']:,} 个锚点的开关与采集时的旧开关不同。"
        f"开发集固定 123 有 {old['dev_123_overlaps']} 条与 U 一致，其余 {old['dev_123_excluded']:,} 条排除。"
        '核验见 [R17 对齐记录](checks/old.json)和[旧锚点索引](results/old.csv)。'])
    if (D/'checks/control_audit.json').is_file():
        audit=read(D/'checks/control_audit.json')
        assert audit['mismatches']==0
        out.extend(['',f"另独立重放 {audit['pairs']} 组，共复核 {audit['controls']:,} 个控制步的物理状态、控制器、随机数状态和时钟。"
            '逐次规划另核对图像与输入哈希。详见 [控制步复核](checks/control_audit.json)。'])
    rows=[]
    for split in ('train','dev'):
        z=labels[split]
        for k in ('B_A','F_A','S_A','F_42','S_42'):
            a=z[k]
            rows.append([split,k.replace('_',' − '),a['nonzero'],a['positive'],a['negative'],a['ties'],
                         a['nonzero_roots'],a['positive_roots'],a['negative_roots']])
    table(out,['划分','终局差','非零锚点','正','负','平','非零根','正根','负根'],rows)
    rows=[]
    for split in ('train','dev'):
        z=labels[split]
        rows.append([split]+[f"{z[k]['anchors']}/{z[k]['roots']}" for k in
          ('any_new_vs_A','any_new_vs_42','new_only','disagreement','all_fail','all_success')])
    table(out,['锚点/根','F 或 S 异于 A','F 或 S 异于 42','A=B 且新增分歧','四路有分歧','共同失败','共同成功'],rows)
    out.append(f"原提案 B 在训练集的 {t['anchors']:,} 个锚点中改变 {t['B_A']['nonzero']} 个终局，"
        f"来自 {t['B_A']['nonzero_roots']} 条独立根。两个新头至少一列非零的训练标签来自 "
        f"{t['any_new_vs_A']['roots']} 条独立根。每个事件按根去重，同一根可同时出现正例和负例。")
    out.extend(['','对冻结的 64 维 SiLU 输出训练两个独立线性头，共 130 个参数。目标为 F − A、S − A。'
        '按任务、根、根内锚点逐层等权。只用训练集计算加权均值和标准差，下限 1e−6。CPU FP64 双列直接求解，'
        '岭系数 1.0，偏置不正则化。折入标准化后按 FP32 部署。'
        '三个调整前分数依次为 f_F、max(0,g)、f_S。按 f_F + η、max(0,g)、f_S − η 取最大，'
        '完全并列依次优先 42、39、45。42 档完全保留原始决策。'])
    rates=' / '.join(pct(x) for x in deployment['proportions'])
    out.extend(['',f"按开发锚点所代表的母轨迹分段规划次数加权，锁定 η = {deployment['eta']:.12g}，"
        f"39 / 42 / 45 占比为 {rates}，开发均值 {deployment['dev_mean']:.6f}。"
        f"以最大余数法生成 {deployment['counts']} 的 10,000 项档位数组。"
        'Shuffle 在每局通过种子 21042 和套件、任务、初态键派生独立的 PCG64 流，按真实规划序号无放回取档。'
        '两组都运行自身完整 Router，Shuffle 只替换预算。开发集已用于 R17 选权和本轮校准，不能作为独立测试。'])
    if deployment['dev_constant']:
        out.extend(['','**开发集退化为常数档。** 保留校准结果，未强制各档均衡。'])
    out.extend(['','FP32 跨进程重载逐样本核验原始 g、两个线性头和预算决定。下表给出折叠部署相对 FP64 求解的误差。'])
    table(out,['划分','Fast 最大绝对误差','Slow 最大绝对误差','FP64 与 FP32 预算差异','FP32 完全并列'],
          [[k,*[f'{v:.3g}' for v in z['max_abs']],z['fp64_vs_fp32_flips'],z['fp32_ties']] for k,z in fit['diagnostics'].items()])
    rows=[]
    labels_by_method={'P42':'P42','Proposal':'强制 B','Fast39':'Fast39','R17':'R17','Slow45':'Slow45','Adaptive':'Adaptive',
        'ShuffleExpected':'同频独立随机期望','ShuffleDeckExpected':'封版档位随机期望','Oracle3':'事后三档择优','Oracle4':'事后四路择优'}
    for k,title in labels_by_method.items():
        def gains(split,unit):
            z=offline[split][unit][k]
            return f"{100*z['gain_A']:+.4f} / {100*z['gain_42']:+.4f}"
        rows.append([title,gains('train','root'),gains('dev','root'),gains('train','request'),gains('dev','request')])
    table(out,['单次干预收益（对 A / 对 R₄₂，百分点）','训练按根','开发按根','训练按请求','开发按请求'],rows)
    out.append('同频独立随机期望采用相应划分和权重下 Adaptive 的频率。事后三档择优在 F、R₄₂、S 中选择，'
        '四路择优在 A、B、F、S 中选择。单次干预择优不能作为逐次在线决策的上限。')

def render(summary,lat,resources,deployment,labels,fit,offline):
    out=headline(summary,lat)
    closed_loop(out,summary)
    timing(out,lat)
    training(out,deployment,labels,fit,offline)
    out.extend(['','## 复现和核验','',
        'F5 为 R10F 第 10,850 步合并 EMA，使用原生 Min-Max、FP32 权重、BF16 autocast，N=2、d=0.5、H=E=8。'
        '双视角 224×448，视觉 30 层只运行一次。两步仅改变第一轮共享核心原槽，保留原 K/V 与求解器。'
        '初噪与环境种子均为 42，每次重建 CPU 生成器，仅抽一次 [1,8,7] 并复制到四槽。',
        '', 'Selector 仅运行一次，保留原始非空提案 U，即使 Gate 拒绝也不清空。V 是 U 在六个物理块中的补集。'
        '两步第一轮的执行集合分别为 Fast（空，V）、Standard-A（空，全部）、Standard-B（U，V）和 Slow（U，全部）。'
        '三档中 U 内每块累计调用 4、5、6 次，V 内每块始终 5 次。每个请求只执行选中的路径。',
        '',f"F5 SHA256 为 `{read('plans/protocol.json')['spec']['reference']['model_sha256']}`。",
        '', 'R17 Router SHA256 为 `2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77`。'
        '评测使用 easywam 和 vla-evaluation-harness 提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。'
        '冻结路径覆盖 20 条 Fast、21 条 Standard 和 20 条 Slow。首轮工程检查覆盖 B1、固定 B4、混合路径、换槽和占位。'
        '两组各取 8 个代表波做两次独立冷启动，合计排除 128 局。',
        '',f"封版签名为 `{deployment['signature']}`。Router SHA256 为 `{deployment['router_sha256']}`。",
        '',f"累计 GPU 进程时长 {resources['total']:.3f} 卡时。分阶段记录见 [gpu_hours.json](results/gpu_hours.json)。"])
    if 'union' in resources:
        out.extend(['',f"同卡重叠进程区间合并后为 {resources['union']:.3f} 卡时。预检为估算，尚未结束或缺少结束记录的进程不计入以上时长。"])
    out.extend(['','采集期间，4、6 号卡各有一个新增进程在领任务前达到本进程显存保护阈值并退出。'
                '后续同卡增开进程时检查连续多次显存余量。两次退出均未生成策略失败记录。'
                '详见 [进程记录](logs/jobs.jsonl)及[异常记录](logs/failures.jsonl)。'])
    table(out,['阶段','卡时'],[[k,f'{v:.4f}'] for k,v in resources['by_stage'].items()])
    out.extend(['[预注册方案](plans/protocol.json) · [原始分叉](collection/) · [分叉索引](results/branch_index.csv) · '
        '[四路标签](results/labels.csv) · [标签统计](results/label_stats.csv) · [复核样本](results/quality_index.csv)',
        '', '[拟合与校准](checks/fit.json) · [离线收益](results/offline.csv) · [冻结部署](plans/deployment.json) · '
        '[权重](weights/router.pt) · [参数](weights/router.json) · [重载核验](checks/reload.json)',
        '', '[闭环原件](recordings/) · [波次验签](checks/waves_audit.json) · [历史证据](checks/history.json) · '
        '[分套件统计](results/by_suite.csv) · [运行状态](STATUS.json) · [启动](launch.sh) · [复现](reproduce.sh)',
        '', '在 R21 目录下执行 `bash launch.sh` 可按签名接续。完成后执行 `bash reproduce.sh verify` 校验清单并独立重算，'
        '详见 [独立核验结果](checks/independent.json)。执行 `source env.sh` 后，'
        '`"$EASY" src/report21.py --readonly` 从原始闭环和历史记录重算并对照发布文件。'])
    return ('\n'.join(out).rstrip()+'\n').encode()

def replace_or_check(path,data,readonly):
    if not readonly:
        tmp=path.with_name('.'+path.name+'.'+str(time.time_ns()))
        with tmp.open('xb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    assert path.read_bytes()==data,path

def publish(summary,readonly):
    deployment=read('plans/deployment.json')
    assert summary['deployment_sha256']==digest('plans/deployment.json')
    assert all(digest(k)==v for k,v in deployment['source'].items())
    assert deployment['router_sha256']==digest('weights/router.pt')
    labels=read('checks/labels.json');fit=read('checks/fit.json')
    assert labels['status']==fit['status']=='PASS' and fit['signature']==deployment['fit_signature']
    assert labels['branches']==15360 and read('checks/waves_audit.json')['episodes']==4000
    offline=read('results/offline.json')
    resources=read('results/gpu_hours.json')
    assert math.isclose(sum(resources['by_stage'].values()),resources['total'],abs_tol=1.e-6)
    # A concurrent B1 commit can arrive between the pending publication and its readback.
    pending=readonly and read('checks/report.json')['status']=='B1_PENDING'
    lat=read('results/latency.json') if not pending and (OUT/'latency.json').is_file() else None
    files=['results/summary.json','checks/waves_audit.json','checks/history.json','results/gpu_hours.json',
           'checks/reload.json','plans/deployment.json','src/aggregate21.py','src/report21.py','weights/router.pt','weights/router.json']
    if lat:
        files+=['results/latency.json','results/module_latency.csv']
    doc=render(summary,lat,resources,deployment,labels,fit,offline)
    replace_or_check(D/'RETURN.md',doc,readonly)
    back=(D/'RETURN.md').read_text()
    assert all(f"{summary[k]['success']}/2000" in back for k in CASES)
    assert ('B1_PENDING' in back)==(lat is None) and deployment['signature'] in back
    rec=dict(status='PASS' if lat else 'B1_PENDING',signature=deployment['signature'],
        episodes=4000,branches=15360,pair_gaps=len(summary['pair_gaps']),readback=True,
        files={p:digest(p) for p in files+['RETURN.md']})
    replace_or_check(D/'checks/report.json',(json.dumps(rec,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode(),readonly)
    print(rec['status'],'readonly' if readonly else 'published',rec['files']['RETURN.md'])
    print('\n'.join(back.splitlines()[:12]))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--readonly',action='store_true')
    args=ap.parse_args()
    publish(build(args.readonly),args.readonly)
