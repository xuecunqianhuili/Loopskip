"""Publish R06 from checked evidence. Partial reports show actual completed runs only."""
from common import *
import datetime as dt,statistics,math
from evidence import HIST,CORE,materialize,table,record_json,file_text,collect,PAIRS
from archive06 import archives,cost,timing
from acceptance import acceptance, compare_paths, long_findings, probe_findings

BJ=dt.timezone(dt.timedelta(hours=8))

def china(t):
    d=dt.datetime.fromtimestamp(t,tz=BJ) if isinstance(t,(float,int)) else dt.datetime.fromisoformat(t).astimezone(BJ)
    return d.strftime('%m-%d %H:%M:%S')

def tab(head,body):
    return '\n'.join('|'+'|'.join(str(x) for x in row)+'|' for row in [head,['---']*len(head),*body])

def result_table(scores):
    return tab(['设置','Spatial','Object','Goal','Long','总成功 / 2,000','成功率'],
        [[k,*[r['suites'][s]['successes'] for s in SUITES],f"{r['successes']:,}",f"{r['successes']/20:.2f}%"] for k,r in scores.items()])

def fmt_p(p): return f'{p:.5g}' if p>=.0001 else f'{p:.3e}'

def pair_table(pairs):
    def short(x):return f"{x['W']}/{x['L']}/{fmt_p(x['p'])}"
    return tab(['前者 − 后者','全量 W/L/p','净局','Long W/L/p','Long 净局'],
        [[label,short(d['all']),f"{d['all']['net']:+}",short(d['Long']),f"{d['Long']['net']:+}"] for label,d in pairs.items()])

def realtime(t):
    if not t:return '等待训练'
    e=t['logged_epoch_means'][-1]
    key='loss_fm' if t['stage']=='P1' else 'loss_k2'
    return (f"{t['through_step']:,}/13,020 步，累计 {t['hours']:.3f} 小时，最近记录于北京时间 {china(t['last_record_utc'])}。"
            f"当前轮日志均值 {e[key]:.6f}，稳定段 {t['time_per_step']:.3f} 秒/步。")

def brief_cost(summary):
    timings=summary['latencies']
    result=[]
    for name,q in timings.get('batch1',{}).items():
        r=summary['scores'].get(name,{})
        throughput=r.get('mixed_batch',{})
        result.append([name,f"{q['vis_ms']['mean']:.2f}",f"{q['act_ms']['mean']:.2f}",f"{q['total_ms']['mean']:.2f}",
                       f"{r['wall_s']/60:.2f}" if 'wall_s' in r else '—',f"{throughput['episodes_min']:.2f}" if throughput else '—'])
    if not result:return ''
    return tab(['设置','视觉 ms','动作 ms','单请求 ms','8 卡整轮 min','局/min'],result)

def advice(x):
    scores=x['scores']
    best=max(CORE,key=lambda k:scores[k]['successes'])
    n=scores[best]['successes']
    p=x['pairs']['P2_N5 − P1_N5']['all']
    tie=x['pairs']['P2_N5 − P1_N6']['all']
    if n>=1970:
        text=f'保留 {best} 权重和固定设置，先在独立验证任务上复核。'
        if best.startswith('P2'):
            text+='下一阶段可从第二轮速度变化最小的层开始做跳层消融，并对每个固定策略重新校验成功数和部署延迟。'
        else:text+='优先压缩该路径的规划开销，再评估加入第二轮的价值。'
    elif p['net']>0 and p['p']<=.05 and tie['net']>0:
        text='保留 P2 作为后续候选，先复核 Long 上的净收益和同计算量对照，再决定是否研究动态跳层。'
    else:
        text=('建议保留 P1_N5 作为后续提分对照。先复看多组共同失败的 Long 初态，定位首次操作错误，'
              '再以相同数据和评测预算对照冻结 Wan2.1 主干与 WAM-Adapter 的方案。'
              '固定路径取得可复现的增益后，再评估动态计算。暂缓增加循环轮数。')
    return best,n,text

def intro(x):
    d=x['scores'];final=x['status']=='COMPLETE'
    if final:
        best,n,suggestion=advice(x)
        win='达到' if n>=1970 else '未达到'
        accept=x['acceptance']
        top='、'.join(accept['best_tied'])
        gap=f"距 1,970 还差 {1970-n} 局" if n<1970 else f"比目标多 {n-1970} 局"
        p=x['pairs']['P2_N5 − P1_N5']['all']
        diff=accept['latency_change']['P2_N5 − P1_N5']
        score=d['P2_N5']['successes']
        how='并列最高' if len(accept['best_tied'])>1 else '最高'
        tip=(f"**{win} 98.50% 目标。** 本轮 {top} {how}，{n:,}/2,000（{n/20:.2f}%），{gap}。"
             f"P2_N5 为 {score:,}/2,000（{score/20:.2f}%），与 P1_N5 的成功数之差为 {p['net']:+} 局（p={p['p']:.3f}），"
             f"单请求延迟变化 {diff['relative']:+.2%}。")
        if p['p']>.05 and x['pairs']['P2_N5 − P1_N6']['all']['p']>.05:
            tip+='**固定去噪步数或固定动作块总数时，均未观察到局部循环的显著增益。**'
    elif x['status']=='BLOCKED':tip='**流程已暂停。** 未取得完整矩阵，无法判定 98.50% 目标。'
    else:tip='**实验进行中，尚不能判定是否达到 1,970/2,000（98.50%）。** 下表只含已核验的完整评测。'
    lines=['# LoopSkip R06｜双侧 12→30 层解绑与动作局部循环验收',tip]
    if final:
        lines.append(f"**工程验收通过。** 两阶段各完成 13,020 步。五组正式评测共 {accept['formal_episodes']:,} 局，"
                     f"{accept['formal_db_count']} 份 SQLite 与逐任务 JSON、CSV 一致，基础设施异常 {x['infrastructure_errors']} 局。"
                     "七项主要对照均匹配 2,000 个初态，Long 子集均匹配 500 个。历史三组和 Step 0 的 50 局另计。")
        lines.append("B0 为官方 LoopedWAM-E，P1 为视觉、动作各 30 个独立块的逐层 LoRA 后训练模型。"
                     "P2 冻结 P1，在动作第 16–21 层增加第二轮精修。N 表示每次规划的去噪步数。各套件每组 500 局。")
    lines.append(result_table(d))
    if x.get('base'):
        b=x['base'];ex=f"。ep3 的 N=5 为 {b['ep3_N5']} 局" if b['ep3_N5'] is not None else '，未触发 ep3 全量补测'
        lines.append(f"P1 三档共用 **{b['choice']}** 合并权重。第六轮 N=5 为 {b['ep6_N5']:,} 局{ex}。"
                     "下表 W、L 分别为前者相对后者的挽回数和新败数，p 为双侧精确 McNemar 检验结果。")
    elif 'P1_N5' in d:
        lines.append('P1 名下暂列 ep6 原始结果。依照 1,921 局阈值完成底座选择后更新。')
    if x['pairs']: lines.append(pair_table(x['pairs']))
    if final:
        a=x['training']['P1'];b=x['training']['P2']
        lines.append(f"**训练成本**　P1 {a['hours']:.2f} 小时，P2 {b['hours']:.2f} 小时，合计 {a['gpu_hours']+b['gpu_hours']:.1f} 卡时。以下单请求列使用 GPU 0，墙钟列使用八卡混批。")
        lines.append(brief_cost(x))
        g=x['untying'];lp=x['loop'];long=x['long'];s=lp['steps']
        ranges=[]
        for side in ('video','action'):
            vs=[q['relative_difference'] for r in g[side]['by_offset'] for q in r['pairs'].values()]
            ranges.append(f'{min(vs):.3%}–{max(vs):.3%}')
        orig=long['B0_N5']['first100']['boundary_mse']
        after=long['P2_N5']['first100']['boundary_mse']
        change=statistics.mean(q['velocity_percent']['mean'] for q in s)
        delta=statistics.mean(q['delta2']['mean'] for q in s)
        beta=lp['params']['beta2']
        prefix='各原共享副本已分化' if all(v['difference_fro']>0 for side in ['video','action'] for l in g[side]['by_offset'] for v in l['pairs'].values()) else '存在未分化副本'
        lines.extend([f"**机制**　{prefix}。视觉和动作逐层相对差分别为 {ranges[0]}、{ranges[1]}。Long 前 100 步的重规划边界均方从 B0_N5 的 {orig:.6f} 变为 P1_N5 的 {long['P1_N5']['first100']['boundary_mse']:.6f}、P2_N5 的 {after:.6f}（官方的 {after/orig:.2f} 倍）。"
                      f"P2 五步平均 δ₂ 为 {delta:.4%}，β₂ 均值 {beta['mean']:.5f}，同输入速度修正 {change:.3f}%。",
                      f'**下一步**　{suggestion}'])
        lines.extend(compare_paths(x))
    else:
        state=x['controller']
        lines.extend([f"本次快照采于北京时间 {china(x['updated'])}，控制器阶段为 {state.get('stage','等待')}。实际状态见 `logs/state.json`、`logs/last_health.json` 和训练 CSV。",
                      'P1 '+realtime(x['training']['P1']),'P2 '+realtime(x['training']['P2'])])
        if state['stage']=='WAIT_MEMORY':
            lines.append(f"正等待 {state['target']} 所用 GPU 的可用显存连续两次达到每卡 {state['need_gib']} GiB。测量使用 UUID，无额外 GPU 分配。详见 logs/queue.json。")
        health=x.get('recent_health')
        if health and state['stage']=='TRAIN' and health.get('model')==state.get('model') and health.get('step'):
            low=min(d['available_mib'] for d in health['gpu'] if d.get('available_mib') is not None)
            lines.append(f"上次巡检至第 {health['step']} 步。近期每步 {health['sec_step']:.3f} 秒，预计该阶段在北京时间 {china(health['eta_BJT'])} 完成。8 卡最低空闲 {low:,} MiB。共享负载会改变实际工期。")
        if state.get('trace'):lines.append('控制器异常见 `logs/controller.log`。\n\n```text\n'+state['trace'][-1600:]+'\n```')
        if x['latencies']:lines.append(brief_cost(x))
        lines.append('尚未完成的阶段不填入估计成绩。阶段完成后按同一验收口径更新。')
    if (OUT/'versions/P1_first_attempt').exists():
        lines.append('**训练中断记录**　首轮 P1 在北京时间 12 月 19 日 13:10 第 1,000 步保存时因来源字段重名而失败，没有可恢复权重。首轮用时约 33 分钟，单独归档于 versions/P1_first_attempt。修复后从相同 P0、种子和第 0 步重新开始，原 1,000 步不计入 13,020 步预算。CPU 检查点写入、读取、优化器连续更新与错误散列拦截复核见 checks/checkpoint_regression.json。')
    return lines

def detail_pairs(pairs):
    rows=[]
    for k,p in pairs.items():
        for sub,q in p.items():
            rows.append([k,sub,q['A_matched'],q['B_matched'],q['W'],q['L'],q['both_win'],q['both_fail'],q['unmatched'],fmt_p(q['p'])])
    return tab(['配对','范围','前者胜','后者胜','挽回','新败','共胜','共败','未匹配','双侧 p'],rows)

def common_text(x):
    u=x['parity'];c=u['closed_loop'];h=c['maximum_absolute_error']
    return ['## 1　来源、门禁与实验口径',
      f"初始化仅使用官方 LoopedWAM-E `{OFFICIAL_MODEL}`，SHA256 `{OFFICIAL_SHA}`。统计量固定为 `{STATS}`，SHA256 `{OFFICIAL_STATS_SHA}`。视觉和动作分别按 3+6×4+3 顺序克隆成各 30 个独立块，无轮次参数需要折叠。保留原步长条件，示范 FM 取 d=0，推理取 d=1/N。",
      f"四套件训练集 `{RAW}` 含 40 个任务、1,712 条真实示范、277,713 个窗口。两路输入为主视角和腕部，左右拼为 224×448。本体 8 维、动作 7 维均按官方 Min-Max 处理。夹爪标签 0/1，反归一化后执行 sign(1−2g)。u 均匀采样，输入 (1−u)a+uε，速度目标 ε−a，按原生时间函数加权并排除 padding。不加视频损失或教师蒸馏。",
      f"Step 0 在两条真实双视图观测上，FP32 单步速度与 N=5 完整 ODE 对官方最大误差为 {u['unmerged_vs_official']['velocity']:.3g}、{u['unmerged_vs_official']['ode_n5']:.3g}。LoRA 合并及重载最大误差为 {max(u['merge'].values()):.3g}、{max(u['reload'].values()):.3g}。Long 10×5 门禁成功 {c['wins']}/50，异常 {c['wall']['errors']}，稳定哈希匹配 {c['matched_stabilized']}/50。前 100 步同步输入对照 {c['calls']} 次，BF16 首步与前 10 步动作最大差 {h['first']:.5g}、{h['ten']:.5g}，边界均方 {c['observed']['boundary_mse']:.6f}，同一批历史值 {c['historical_B0_N5_same_50']['boundary_mse']:.6f}。现场两模型同输入一致，和历史记录整局动作 SHA 一致的有 {c['matching_trajectory_hashes']}/50。历史运行的动态批次有差异，跨运行仍有数值变化，详见审计。",
      f"正式闭环使用 `{HARNESS}`，easywam 环境，提交 `{COMMIT}`，每卡一个服务和四个环境，整任务分片，动态批上限 4、等待 15 ms，FP32 权重、BF16 autocast，关闭 CUDA Graph。四套件各 10 个任务，每任务官方初态 0–49，每组 2,000 局。seed 42，稳定 30 步，控制上限 400/400/400/700。H=32、E=10，每次规划 CPU 生成器重置为 42。关闭动作衔接、动态选层、VideoFastGate 和 Joint Router。正常失败全部保留。B0_N2、B0_N5 和 R05 C 复用历史，R05 C 有旧路由及衔接，仅作跨代参考。",
      '配对使用套件、任务、初态、稳定后状态 SHA256。W 为前者新胜，L 为前者新败。仅对匹配局计算双侧精确 McNemar 检验，逐项验证前者成功数等于后者成功数加 W 减 L。p 值未做多重比较校正。若按预设规则用 N=5 分数选了底座，涉及该分数的比较还受选择影响。']


def training_text(x):
    rows=[]
    ans=['## 2　训练与合并']
    for stage,r in x['training'].items():
        if not r:continue
        cfg=r['config'];dry=r['dry']
        rows.append([stage,f"{r['params']['total']:,}",f"{r['params']['trainable']:,}",f"{cfg['micro']}×{cfg['accum']}×8",
            '开' if cfg['recompute'] else '关',f"{dry['sec_step']:.3f}",f"{dry['peak_alloc_gib']:.2f}/{dry['minimum_free_gib']:.2f}",
            f"{dry['max_data_wait']:.3%}",r['through_step'],f"{r['hours']:.3f}"])
    ans.append(tab(['阶段','总参数','可训','微批×累积×卡数','重算','试跑秒/步','试跑峰值/最低空闲 GiB','试跑等待占比','更新','训练小时'],rows))
    finished=[r for r in x['training'].values() if r and r['completed']]
    if finished:
        ans.append('上表试跑各 50 步。下表为正式训练，秒/步按全程总时长计算，数据等待占比取各卡计时段的最大值。时间为北京时间。')
        ans.append(tab(['阶段','开始','结束','秒/步','峰值分配 GiB','最低空闲 GiB','数据等待占比'],
            [[r['stage'],china(r['started_utc']),china(r['ended_utc']),f"{r['avg_sec_step']:.3f}",
              f"{r['runtime']['peak_alloc_gib']:.2f}",f"{r['runtime']['minimum_free_gib']:.2f}",f"{r['runtime']['max_data_wait']:.4%}"] for r in finished]))
    ans.extend([
        '参数数目仅含策略本体和训练旁路，冻结的 VAE 与离线文本编码另计。训练时长从首批准备起计入保存，不含试跑、合并、测速与仿真。每阶段 6 轮、每轮 2,170 步。DDP 全局 batch 128，每轮末批按有效示范数加权。BF16 AMP、SDPA、TF32、融合 AdamW、梯度裁剪 1.0，关闭未用参数扫描，开启梯度桶视图。非末微批不归约。优化器 β=(0.9,0.95)、eps=1e−8、权重衰减 0.01。P1、P2 峰值学习率分别为 1e−4、2e−4，线性预热 651 步，余弦下降至峰值的 1%。EMA 衰减 min(0.999,(step−1)/(step+9))。',
        'P1 每层自注意力、交叉注意力的 Q/K/V/O 和两层 FFN 独立挂 rank=alpha=64、dropout 0.05 的 LoRA，冻结全部其余参数。第 30 个视觉块只向动作提供 K、V，末端另八个旁路在第一步实测梯度为零。微批 16 不重算时触及本进程为共享作业设置的分配上限，改用视觉块重计算。训练图捕获仅用于训练，仿真和延迟基准均关闭。'])
    for stage,r in x['training'].items():
        if not r:continue
        rows=[]
        for g in r['logged_epoch_means']:
            row=[g['epoch'],g['through_step'],g['logged'],f"{g.get('loss_fm',g.get('loss_k2')):.6f}",f"{g['grad_norm']:.5f}"]
            if stage=='P2':row+= [f"{g[k]:.5f}" for k in ['delta2_batch','beta2_mean','norm_B_re','norm_e2','norm_loop_lora']]
            rows.append(row)
        fields=['轮次','至步数','日志条数','FM','梯度范数']+([] if stage=='P1' else ['δ₂','β₂','B_re','e₂','循环 ΔW'])
        ans+= [f"### {stage} 按轮次的日志均值",tab(fields,rows)]
    if x.get('acceptance'):
        p2=x['training']['P2']['logged_epoch_means']
        low=min(p2,key=lambda g:g['loss_k2'])
        ans.append(f"P2 训练日志中第 {low['epoch']} 轮 FM 均值最低（{low['loss_k2']:.6f}），"
                   f"第 6 轮为 {p2[-1]['loss_k2']:.6f}。各轮窗口和噪声不同，训练损失无法确定最佳闭环权重。"
                   "正式评测使用预定的第 6 轮 EMA。")
    if x['gate2'] and x['gate2'].get('status')=='PASS':
        a=x['gate2'];b=a['backward1'];m=x['exports'].get('P2',{})
        ans.append(f"P2 从锁定底座复制动作 16–21 层，第二轮单独挂 60 个 LoRA，另训 RMSNorm、128 维再入投影、e₂ 和 b₂。第一轮 1–21 与视觉不建反传图。第二轮复用相同视觉槽、RoPE、噪声时间，锚定 h₁₅，出口混合初值 0.5，后段恢复原条件，只优化 K=2 示范 FM。Gate 2 中 K=1、K=2 相对底座的最大初始差为 {max(a['k1'].values()):.3g}、{max(a['k2'].values()):.3g}。首步 B_re、e₂、B_lora 梯度范数为 {b['B_re']:.4g}、{b['e2']:.4g}、{b['lora_B_fro']:.4g}，第二步 b₂ 为 {a['backward2']['b2']:.4g}。")
    if x['merges']:
        ans+=['合并前用两个独立低秩矩阵计算，合并后使用写入基础权重的 FP32 矩阵。下表核对同一批真实窗口。',tab(['导出','单步最大差','N=5 最大差','物理最大差','重载最大差'],
         [[k,*[f"{v['factorized_vs_merged'][m]:.4g}" for m in ['velocity','ode_n5','physical']],f"{max(v['serialization'].values()):.4g}"] for k,v in x['merges'].items()])]
        if 'P2' in x['merges']:
            p=x['merges']['P2']
            ans.append(f"第二轮独立六层 FP32 权重实际占 {p['second_copy_bytes']/2**20:.2f} MiB。P2 部署权重不含 LoRA 旁路，重载后 K=1 与锁定底座的最大输出差 {max(p['k1_reloaded'].values()):.3g}。")
    return ans

def timing_text(x):
    t=x['latencies']
    if not t:return []
    rows=[]
    for name,m in t['batch1'].items():
        b=t['batch4'][name]
        rows.append([name,*[f"{m[k]['mean']:.2f}" for k in ['vae_ms','vis_ms','act_ms','act_per_step_ms','total_ms']],
                     *[f"{m['total_ms'][k]:.2f}" for k in ['p50','p95','max']],f"{m['peak_alloc_gib']:.2f}",f"{b['requests_per_s']:.2f}"])
    scores=x['scores']
    elapsed=[]
    for label,r in scores.items():
        if 'wall_s' not in r or label!=r['case'] and not label.startswith('P1_ep6'):continue
        m=r['mixed_batch']
        elapsed.append([label,china(r['started']),china(r['ended']),f"{r['wall_s']/60:.2f}",f"{m['episodes_min']:.2f}",
            m['requests'],f"{m['requests_s']:.2f}",f"{m['mean_batch']:.3f}"])
    note=''
    if x.get('acceptance'):
        a=x['acceptance']
        note=(f"8 档各测两种批量，计时前后的 32 个显卡快照中，{a['shared_gpu_samples']} 个记录到同卡其他进程。"
              "P2_N5 每步 36 层，P1_N6 每步 30 层，两者每次规划均执行 180 个动作块。"
              "单次同机测量的微小差距不足以证明稳定提速。"
              f"五组全量评测累计 {a['seconds_evaluation']/60:.2f} 分钟。")
    return ['## 3　部署延迟与评测墙钟',
       '同机 GPU 0，FP32 权重与 BF16 autocast，预热 25 次，CUDA Event 计时 100 次。输入图像、文本和初噪声已位于设备，终点为物理动作张量。视觉含 VAE 和一次缓存构建，单位 ms。峰值为分配量。最后一列单独测量单卡固定 batch=4 的每秒请求数。共享作业会影响实测时间。P2_N4 仅做测速。',
       tab(['设置','VAE','视觉','动作','动作/步','总均值','P50','P95','最大','峰值 GiB','B4 请求/s'],rows),
       note,
       '八卡闭环的墙钟包含服务启动、环境仿真、排队、动态混批和末尾任务等待。时间为北京时间。以下按原始整轮记录列出，复用的历史评测不计本轮吞吐。',tab(['编号','开始','结束','分钟','局/min','规划次数','规划/s','平均批量'],elapsed)]

def probes_text(x):
    if not x['loop']:return []
    g=x['untying'];p=x['loop'];params=p['params'];q=params['beta2']
    rows=[]
    for side in ['video','action']:
        z=g[side]['aggregate']
        for pair,r in z['pairs'].items():
            rows.append([side,pair,f"{r['difference_fro']:.4f}",f"{r['relative_difference']:.5%}",f"{r['cosine']:.8f}",f"{r['delta_cosine']:.6f}"])
    details=tab(['专家','副本配对','权重差范数','相对差','完整权重余弦','相对 P0 的增量余弦'],rows)
    fm=tab(['步','t','δ₂ 均值','中位','P90','速度修正','K1 FM','K2 FM','K1 加权 FM','K2 加权 FM'],
      [[r['index'],f"{r['time']:.1f}",*[f"{r['delta2'][k]:.4%}" for k in ['mean','p50','p90']],f"{r['velocity_percent']['mean']:.3f}%",
        *[f"{r[k]['mean']:.6g}" for k in ('K1_fm','K2_fm','K1_weighted_fm','K2_weighted_fm')]] for r in p['steps']])
    phys=tab(['分支','部位','L1','MSE'],[[k,name,f"{v[name+'_l1']['mean']:.7g}",f"{v[name+'_mse']['mean']:.7g}"] for k,v in p['physical'].items() for name in ['translation','rotation','gripper','all']])
    skip=tab(['第二轮跳过层','速度相对 L2','FM 增量','加权 FM 增量'],[[k,f"{p['ablation'][k]['velocity_relative_l2']['mean']:.4%}",f"{p['ablation'][k]['delta_fm']['mean']:+.6g}",f"{p['ablation'][k]['delta_weighted_fm']['mean']:+.6g}"] for k in p['sensitivity_order']])
    return ['## 4　权重分化与零训练探针','按相同的层内位置比较 4 组原共享块，分母取配对中前一组的 Frobenius 范数。下表聚合每组六层，逐层结果见 probes_untying_divergence.json。',details,
      f"**IN_DIST_PROBE**　每个任务选两个固定、无 padding 的训练分布窗口，共 80 个，全部保留在训练集。β₂ 均值 {q['mean']:.6f}，标准差 {q['std']:.6f}，范围 [{q['min']:.6f}, {q['max']:.6f}]。B_re、e₂ 和第二轮权重增量范数分别为 {params['B_re']:.6g}、{params['e2']:.6g}、{params['delta_W_loop']:.6g}。",
      'δ₂ 和速度修正以 K=2 实际积分轨迹为准，两个速度使用同一输入。离线 FM 使用相同标准噪声和真实示范插值，表中 d=1/5，JSON 同时保留训练条件 d=0 的结果。t=1000 时原生时间权重为零。',fm,
      '完整 N=5 ODE 从相同的 seed 42 初噪声分别积分，反归一化后按 32 步连续值计算误差。夹爪在二值化前计误差，另存环境命令不一致率。',phys,probe_findings(x),
      '每次仅在第二轮省略一层，按五步平均速度变化降序排列。离线损失变化按省略减完整计算。这些读数不能代替闭环评测。',skip]


def long_text(x,tasks):
    group=['B0_N5','R05 C']+CORE
    report=['## 5　LIBERO-Long 的 500 个初态',
      '各列为每任务 50 个初态的成功局数。任务编号从 0 开始。',
      tab(['编号','指令',*group],[[r['task_id'],r['instruction'],*[r[name] for name in group]] for r in tasks if r['suite']==SUITES[-1]])]
    columns=['boundary_mse','inside_mse','second_diff_mse','translation_l2','rotation_l2','switches']
    title=['配置','重规划边界均方','块内均方','二阶差分均方','平移幅值','旋转幅值','夹爪切换']
    report.extend(['对所有 500 局各取前 100 个已执行控制步，先对前六维的一阶差分取平方均值。每局第 11、21 至 91 步与前一步的九个变化计入边界，其余 90 个变化计入块内。抖动为二阶差分均方。两种幅值为三维指令的逐步 L2 均值。夹爪为符号切换数，最后逐局等权平均。只读取发给环境的动作、公开终止信号及步数。',
      tab(title,[[k,*[f"{v['first100'][col]:.6f}" for col in columns]] for k,v in x['long'].items()]),
      '失败局另行统计完整轨迹。各组失败初态不同，不能把下表差异直接归为模型效应。',
      tab(['配置','失败步数 × 局数',*title[1:]],[[k,', '.join(f'{n} × {cnt}' for n,cnt in v['fail_steps'].items()) or '无失败',*[f"{v['failed_full'][col]:.6f}" if v['failed_full'] else '—' for col in columns]] for k,v in x['long'].items()])])
    details=[]
    for i in range(10):
        for label,d in x['long'].items():
            q=d['per_task'][i];a=q['first100']
            details.append([i,label,q['fail'],*[f'{a[k]:.6f}' for k in columns]])
    report.extend(['逐任务的前 100 步行为统计见下表。逐局明细见 `review/long_first100.csv`。',
                   tab(['任务','设置','失败数',*title[1:]],details)])
    return report

def publish(mode):
    assert mode in ('partial','final','verify')
    verify=mode=='verify'
    final=mode!='partial'
    state=read(LOG/'state.json') if (LOG/'state.json').exists() else {}
    if verify:
        prior=read(OUT/'summary_metrics.json')
        final=prior['status']=='COMPLETE'
        if not final: raise RuntimeError('归档尚未完成。请使用 inspect 查看当前进度。')
    numeric=read(C/'step0_parity.json')
    assert read(C/'gate0.json')['status']==numeric['status']=='PASS'
    step0=collect('Step0',verify)[0]
    assert step0['successes']==numeric['closed_loop']['wins']
    results,tasks=materialize(final,verify)
    training={k:cost(k,final) for k in ['P1','P2']}
    assets=archives(final,verify)
    if final:
        for p in ('p2_gate','base','merge_ep3','merge_ep6','merge_P2'):
            assert (C/f'{p}.json').exists() and (p=='base' or read(C/f'{p}.json')['status']=='PASS')
        assert all((OUT/f).is_file() for f in ['train_metrics_p1.csv','train_metrics_p2.csv','probes_loop_diagnostics.json','probes_untying_divergence.json','audit_architecture.md','latency_benchmark.json','code_diff.patch'])
    exports={k:read(C/f'{k}_export.json') for k in ('P0','ep3','ep6','P2') if (C/f'{k}_export.json').exists()}
    merges={k:read(C/f'merge_{k}.json') for k in ('ep3','ep6','P2') if (C/f'merge_{k}.json').exists() and read(C/f'merge_{k}.json').get('status')=='PASS'}
    x=dict(status='COMPLETE' if final else ('BLOCKED' if state.get('stage')=='BLOCKED' else 'IN_PROGRESS'),
        controller={} if final else state,updated=prior['updated'] if verify else dt.datetime.now(dt.timezone.utc).isoformat(),
        goal=1970,target_rate=.985,training=training,parity=numeric,gate2=read(C/'p2_gate.json') if (C/'p2_gate.json').exists() else None,
        base=read(C/'base.json') if (C/'base.json').exists() else None,exports=exports,merges=merges,manifest=assets,
        latencies=timing(final),loop=read(OUT/'probes_loop_diagnostics.json') if final else None,
        untying=read(OUT/'probes_untying_divergence.json') if final else None,**results)
    if not final and (LOG/'last_health.json').exists(): x['recent_health']=read(LOG/'last_health.json')
    if final:
        best,n,_=advice(x)
        x.update(best=best,achieved=n>=1970,remaining=max(0,1970-n),infrastructure_errors=sum(x['scores'][k]['errors'] for k in CORE))
        assert x['infrastructure_errors']==0 and x['untying']['p2_locked_base_tensor_equal']
        assert x['loop']['weights']==exports['P2']['sha256'] and x['loop']['n']==80 and x['loop']['label']=='IN_DIST_PROBE'
        assert [s['index'] for s in x['loop']['steps']]==[1,2,3,4,5]
        assert set(map(int,x['loop']['sensitivity_order']))==set(range(16,22))
        x['acceptance']=acceptance(x,verify)
    lines=intro(x)+common_text(x)+training_text(x)
    if x['pairs']:lines.extend(['### 逐局精确配对',detail_pairs(x['pairs'])])
    lines+=timing_text(x)+probes_text(x)
    if final:
        long=long_text(x,tasks)
        long.insert(3,long_findings(x))
        file_text(OUT/'failure_analysis_long.md','# R06 Long 逐任务结果与动作诊断\n\n'+'\n\n'.join(long)+'\n',verify)
        lines+=long[:8]+['逐任务行为表与失败轨迹统计见 `failure_analysis_long.md`。']
    lines.extend(['## 6　权重与复核',tab(['权重','路径','SHA256'],[[k,r['path'],r['sha256']] for k,r in exports.items()]),
        '全部权重与统计量散列见 `weights.sha256`、`manifest.json`。逐局记录与汇总位于 recordings、results、per_episode_pairing.csv 和 per_task_results.csv。原始指令只用于离线行为统计。R05 C 与 B0_N5 各有 40 个历史 SQLite，B0_N2 复用含稳定初态哈希的逐局 JSON。评测计划、训练配置、控制器记录和巡检见 plans、training、logs/controller.log 与 logs/health.jsonl。',
        '归档完成后在本目录运行 `bash reproduce_commands.sh verify`。复核会从原始逐局记录重新计算各表、配对、Long 行为，逐项检查计时样本、CSV、报告正文及文件 SHA256，不分配 GPU。'])
    body='\n\n'.join(lines)+'\n'
    record_json(OUT/'summary_metrics.json',x,verify)
    file_text(OUT/'RETURN.md',body,verify)
    if final: file_text(OUT/'RETUAN.md',body,verify)
    print('verification' if verify else 'published',x['status'],{k:v['successes'] for k,v in x['scores'].items()})
    if verify:
        print('PASS',digest(OUT/'RETURN.md'),digest(OUT/'summary_metrics.json'))
if __name__=='__main__':
    import fcntl
    with (LOG/'publish.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        publish(sys.argv[1])
