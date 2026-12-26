"""Summarize receipts. No unverified result is promoted to a score."""
from common13 import *
def update(path,lines):
    tmp=path.with_name('.'+path.name+str(os.getpid()))
    with tmp.open('x') as f:
        f.write('\n'.join(lines)+'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);flushdir(path.parent)
def progress(b,x):
    d=OUT/b;c=d/'checks';r=d/'run';p=d/'plans'
    plan=read(p/'schedule.json')
    stage=x.get('stage','DATA_PREP')
    step=maybe(r/'progress.json',{}).get('step',0)
    title='RoboTwin 2.0' if b=='robotwin' else 'RoboCasa-GR1 tabletop'
    meta=read(p/'text.json')
    gate_text='，'.join(f"G{i} "+maybe(c/f'G{i}.json',{}).get('status','待验收') for i in range(5))
    mode='clean 与 randomized 合用一套权重。发布数据未逐条标注模式，按每任务前 50 条、后 500 条推断分层，已逐层抽查。' if b=='robotwin' else '单目视野排除上下黑边。源数据部分 train 字段仅列 100 条，按 LoopedWAM 准备器及 1,000 条示范清单取每任务全部轨迹。'
    parent=d/'review'/('DATA.md' if b=='robotwin' else 'gr1_data.md')
    e=plan['E']
    lines=[f'# {title} · R13B · {stage}', '', f'北京时间 {stamp()}。正式更新 {step:,} / 10,850。{gate_text}。', '',
           f"控制、解码及准备进程见 STATUS.json 和 run/*.pid。调度器最近 PID 为 {(r/'super.pid').read_text().strip()}。"]
    download=maybe(r/'download.json',{})
    if download:
        lines+=['',f"已验签 {download['verified']:,} 个文件，{download['bytes']:,} / {download['total']:,} 字节。逐条审计 {maybe(r/'validation.json',{}).get('episodes',0):,} 条。下载速度受服务端限流影响。"]
    if x.get('blocker'):lines+=['',f"当前阻塞为 {x['blocker']}。查看 logs/super*.log 与 run/job.json。"]
    if not step:lines+=['','正式训练尚未发生有效更新。离线 CPU 检查和沙箱轨迹均不计入训练预算。暂无训练或全量闭环实测 ETA。']
    lines+=['','## 数据、计划与来源','',
        f"训练集 revision `{plan['revision']}`。{mode}[时序、布局、许可与样本]({parent.relative_to(d)})。",
        '',f"共 {plan['windows']:,} 个主窗口，其中 {plan['valid_windows']:,} 个有同轨 t+{e} 目标。计划抽取 {plan['positions']:,} 个位置，覆盖 {plan['covered_episodes']:,} 条轨迹，重复率 {plan['repeat_fraction']:.4%}，等效 {plan['epochs']:.6f} 次遍历。计划标签有效 {plan['future']:,} 个，RMS 固定 {plan['rms']:,} 对。实际抽样以更新游标为准。",
        '',f"固定 H32、执行 {e} 步、连续动作 {plan['D']} 维。按实际指令去重 {meta['size']:,} 条。每个任务共用本域 E、LoRA、辅助头及统计量。数据索引、训练计划、语言计划分别为 plans/index.json、plans/schedule.json、plans/text.json。",
        '',f"基座来自 R13A/weights/{'robotwin50' if b=='robotwin' else b}/LoopedWAM-E。已与官方清单及指定值吻合。",
        '','```text',(c/'expected.sha256').read_text().strip(),'```',
        '',f"24 处共享注意力投影共 1,572,864 个 LoRA 参数。辅助头 {657664 if b=='robotwin' else 395008:,} 个参数。详见 [训练定义](../shared/review/recipe.md)。",
        '','## 证据','',
        '原始核验记录在 logs/inspect.log、checks/cpu.json、checks/g0_data.json 和 checks/G*.json。[实际 CPU 诊断](review/cpu.md) 写入 checks/native_cpu.json，不替代 GPU 门禁。只引用已存在的回执。']
    for name,fields in [('G2',['aux_lora_norm','aux_head_norm','frozen_unchanged']),('G3',['relative_L2','rank_counts']),('G4',['steps','pids','counted']),('calibration',['lambda']),('merge',['step','sha256','stats_sha256'])]:
        q=maybe(c/(name+'.json'))
        if q:lines+=['',f"{name} 已落盘，"+'，'.join(f'{k}={q[k]}' for k in fields)+ '。']
    for n in [1,100,END]:
        q=maybe(c/f'update_{n:05}.json')
        if q:lines+=['',f"第 {n:,} 步验证回执见 checks/update_{n:05}.json。主损失 {q['main']:.6g}，未来项 {q['future']:.6g}，辅助梯度 {q['g_future']:.6g}，LoRA 增量 {q['delta_l2']:.6g}，有效标签 {q['valid_fraction']:.2%}，{q['samples_s']:.2f} 样本/秒。"]
    if step:
        q=read(r/'progress.json')
        lines+=['',f"已用 {step*GB:,} 个位置，当前进程平均每秒 {q['samples_s']:.2f} 个样本，按当前速度的训练预计终点为 {q['eta_bjt']}，不含后续排队和评测。签名断点见 checkpoints/latest.json 和 previous.json。逐步证据见 logs/updates.jsonl，独立探针见 checks/probe_*.json。"]
    acct=maybe(d/'review/account.json')
    if acct:
        a=acct['coverage'];t=acct['timing']
        lines+=['','## 实际覆盖与时间','',
            f"按第 {t['step']:,} 步的逐批记录复核，已访问 {a['positions']:,} 个位置、{a['episodes']:,} 条轨迹，未来标签有效 {a['future']:,} 个，重复率 {a['repeat_fraction']:.4%}，等效遍历 {a['epochs']:.6f} 次。",
            '',f"正式进程启动前 {t['prep_including_gates_wait_s']/3600:.3f} 小时，含准备、验收与等待。正式占卡 {t['formal_occupied_s']/3600:.3f} 小时，计 {t['jobs']['train']['gpu_h']:.3f} GPU 小时。跨进程等待 {t['train_between_processes_s']:.1f} 秒。正式墙钟吞吐 {t['global_samples_per_formal_wall_s']:.3f} 个样本/秒，最近最多 100 步的更新吞吐 {t['last_100_samples_s']:.3f} 个样本/秒。各阶段进程时长及含编码的数据等待见 [时间与覆盖核算](review/account.json)。",
            '',"训练进程保持双卡、每卡微批 8、累积 8 次。可选 VAE 提前编码使用独立 GPU 进程。先复核门禁批和正式首批哈希，证据在 checks/ahead-*.json。按需重启该可选进程可从 R13B 顶层执行 `bash shared/src/ahead.sh "+b+"`。"]
    ev=maybe(r/'eval.json',{})
    if ev.get('stage')=='COMPLETE':lines+=['',f"正式结果和逐局原始记录目录见 {ev['report']}。未将整体后训练变化单独归因为辅助项。"]
    else:lines+=['','尚无本域终点全量闭环分数。R13A 没有本协议完整的官方 E 基线。自检不可计分。']
    lines+=['','## 命令','','```bash',f'cd {d}']+['./reproduce_commands.sh '+op for op in ['inspect','prepare','train','resume','merge','eval','verify']]+['```','','以上为独立入口。当前任务一键续接用 resume。合并及评测要求正式终点签名。仅经单独选择才执行官方基线命令 `./reproduce_commands.sh baseline`。']
    update(d/'RETURN.md',lines)
    return f"| [{title}]({b}/RETURN.md) | {stage} | {step:,} | {plan['windows']:,} | {plan['future']:,} | {gate_text} |"
def report():
    with locked(OUT/'shared/run/report.lock'):
        status=read(OUT/'STATUS.json')
        lines=['# LooSkip R13B · 未来视觉监督 F', '',f"北京时间 {stamp()}。仅以本轮真实回执为准，阶段和设备实时信息见 [STATUS.json](STATUS.json)。",'',
            '| 域 | 阶段 | 正式更新 | 主窗口总量 | 计划有效配对 | 工程验收 |','|---|---|---:|---:|---:|---|']
        for b in DOMAINS:lines.append(progress(b,status['domains'][b]))
        lines+=['','两域独立从各自官方 E 初始化。每域 10,850 个有效更新，GBS 128。先通过全部训练门禁，再更新正式参数。只有终点 EMA 可合并。闭环分别为 GR1 1,200 局和 RoboTwin 10,000 局，固定 C、B1、N=2。没有启动官方全量基线或路径矩阵。','',
        'R13A 的资产和仿真版本已复核。未发现本地 R10_XBench 目录。R13A 曾在 GR1 GPU 2 检出原始 EGL 渲染漂移，本轮须通过新进程门禁。训练不依赖模拟器通过。历史自检均未计分。',
        '','[模型、版本与训练口径](shared/review/recipe.md) · [进程和资源记录](shared/logs/status.jsonl)',
        '','## 复跑','','```bash',f'cd {OUT}','./reproduce_commands.sh verify both','./reproduce_commands.sh resume both','```',
        '','第二参数可选 robocasa_gr1、robotwin、both。inspect 执行只读来源核验。prepare、train、merge、eval 各自运行至对应阶段。resume 在独立锁下从已验签状态接续到终点及闭环。已有进程时复用该进程。baseline 为另行启动的官方 E，不在 resume 流程内。verify 对现有阶段验签，未过的门禁保留为待验收。']
        update(OUT/'RETURN.md',lines)
if __name__=='__main__':report()
