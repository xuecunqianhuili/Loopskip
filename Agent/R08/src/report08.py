"""Build or verify the Chinese R08 report exclusively from archived evidence."""
import argparse
from datetime import datetime
import json
import os

from early_ruler import initial_check
from archive08 import PARTS, PROBE_EPOCHS, TIMINGS, fingerprints, probe_results, timing, training, verify_weights
from common import OUT, C, STATS, OFFICIAL_MODEL, OFFICIAL_SHA, OFFICIAL_STATS_SHA, COMMIT, SUITES, digest
from records08 import B10, B8, E10, E15, E20, E30, EPOCHS, N2, CASES, LONG, emit, evaluate_archive


def md(headers, rows):
    return "\n".join("|" + "|".join(str(v) for v in row) + "|" for row in [headers, ["---"] * len(headers), *rows])


def pvalue(p):
    return f"{p:.5g}"


def totals(d):
    return md(
        ["配置", "Spatial", "Object", "Goal", "Long", "总成功 / 2,000", "成功率"],
        [[case, *[row["suites"][s]["successes"] for s in SUITES],
          f"{row['successes']:,}", f"{row['successes']/20:.2f}%"] for case, row in d["scores"].items()],
    )


def paired_table(d, limit=None):
    def cell(v):
        return f"{v['W']} / {v['L']} / {pvalue(v['p'])}"

    return md(
        ["前者 − 后者", "全量 W / L / p", "全量配对数", "Long W / L / p", "Long 配对数"],
        [[name, cell(p["all"]), p["all"]["paired"], cell(p["Long"]), p["Long"]["paired"]]
         for name, p in list(d["pairs"].items())[:limit]],
    )


def convergence(d):
    scores, pairs, probes = d["scores"], d["pairs"], d["probes"]["epochs"]
    path = " → ".join(f"{scores[k]['successes']/20:.2f}%" for k in EPOCHS)
    long = " → ".join(str(scores[k]["suites"][LONG]["successes"]) for k in EPOCHS)
    full, middle, late = [pairs[f"{a} − {b}"]["all"] for a, b in ((E30, E10), (E20, E10), (E30, E20))]
    if full["net"] > 0 and full["p"] < 0.05:
        early = "第 30 轮显著优于第 10 轮，支持本配方在第 10 轮时训练不足。"
    elif middle["net"] > 0 and middle["p"] < 0.05:
        early = "第 20 轮显著优于第 10 轮，支持继续训练，但第 30 轮未呈现相对第 10 轮的显著正收益。"
    else:
        early = "第 20 和第 30 轮均未显示相对第 10 轮的显著正收益，现有闭环证据不足以判定第 10 轮欠训练。"
    if late["p"] < 0.05:
        end = ("20 到 30 轮仍有显著收益，尚无法确认第 30 轮已达平台。" if late["net"] > 0
               else "20 到 30 轮显著回落，继续训练损害了这套初态上的成功率，未见稳定收敛。")
    else:
        end = "20 到 30 轮未观察到显著差异，结果与平台期相容。单次训练的差异检验无法证明两者等效或 30 轮已充分收敛。"
    earlier = pairs[f"{E15} − {E10}"]["all"]
    later = pairs[f"{E20} − {E15}"]["all"]
    def changes(a, b):
        return "、".join(f"{probes[str(b)]['N5'][k]['mse'] - probes[str(a)]['N5'][k]['mse']:+.4g}" for k in PARTS)

    return [
        f"**10 → 20 → 30 轮**　N=5 总成功率为 {path}，Long 成功数为 {long}。{early}{end}",
        f"**第 15 轮补测**　{E15} 成功 {scores[E15]['successes']:,}/2,000 局。"
        f"在精确配对中，从第 10 到第 15 轮净变化 {earlier['net']:+d} 局（p={pvalue(earlier['p'])}），"
        f"从第 15 到第 20 轮净变化 {later['net']:+d} 局（p={pvalue(later['p'])}）。"
        "补测用于观察两次主评测之间的走势，不参与 N=2 权重选择。",
        f"固定 80 窗口 N=5 的平移、旋转和夹爪 MSE 从第 10 到第 30 轮分别变化 {changes(10, 30)}，"
        f"从第 25 到 30 轮变化 {changes(25, 30)}。这是训练集内的拟合指标，闭环判断使用相同初态的实际成功结果。",
        "早期 j8 的 89.20% 来自带教师蒸馏的多深度学生和 N=2 动态路由评测。"
        "本轮调整了监督来源、可训参数、学习率、步长条件和部署路径，无法把两轮实验的差额单独归因于训练轮数。"
        "本轮也没有对 d=0 进行独立消融，因此不能单独估计步长修复的贡献。",
    ]


def recommendation(d):
    winner = d["winner"]
    p = d["pairs"][f"{winner} − {B10}"]["all"]
    e = d["latency"]["episode_estimates"]
    cost = e[winner]["mean_ms"] / e[B10]["mean_ms"] - 1
    change = d["scores"][winner]["successes"] - d["scores"][B10]["successes"]
    n2 = d["pairs"][f"{N2} − {winner}"]["all"]
    if (p["net"] > 0 and p["p"] < 0.05) or (change >= 0 and cost < 0):
        decision = "下一轮 Loop/Skip 优先锁定 8/8，并保留 32/10 对照。"
    else:
        decision = "下一轮 Loop/Skip 以 32/10 为主线，8/8 保留为短程对照。"
    return (
        f"**建议**　{decision}以 N=5 的闭环成功数为主，兼顾整局规划耗时。"
        f"第 10、20、30 轮中总分最高的 {winner} 相对官方 32/10 在 2,000 局中成功数变化 {change:+d} 局，"
        f"估算整局计算耗时变化 {cost:+.2%}。同一权重改用 N=2，在匹配局中成功数变化 {n2['net']:+d} 局"
        f"（双侧 p={pvalue(n2['p'])}）。所选权重还需用独立初态复核。"
    )


def checkpoints(d):
    return md(["完整路径", "步数", "字节数", "SHA256"], [
        [f"`{OUT / key}`", f"{v['step']:,}", f"{v['size_bytes']:,}", f"`{v['sha256']}`"]
        for key, v in sorted(d["manifest"]["files"].items())
    ])


def overview(d):
    t, timer, winner = d["training"], d["latency"], d["winner"]
    a, b = (timer["batch1"][k]["total_ms"]["mean"] for k in (B10, "H8_best_N5"))
    e = timer["episode_estimates"]
    from_a, to_b = e[B10], e[winner]
    scores = d["scores"]
    n2_ms = timer["batch1"][N2]["total_ms"]["mean"]
    order = (E10, E15, E20, E30, N2, B10, B8)
    headline = ((E30, E10), (E30, E20), (N2, winner), (winner, B10), (winner, B8), (B8, B10))
    keys = [f"{left} − {right}" for left, right in headline]
    return [
        "# R08　LoopedWAM-E 单权重 8/8 训练与闭环验收",
        f"**8/8 最佳权重**　`{scores[winner]['weight']}`。同一权重在 N=5 下成功 "
        f"{scores[winner]['successes']:,}/2,000 局（{scores[winner]['successes']/20:.2f}%），"
        f"在 N=2 下成功 {scores[N2]['successes']:,}/2,000 局（{scores[N2]['successes']/20:.2f}%）。"
        f"单请求平均规划延迟分别为 {b:.2f} 和 {n2_ms:.2f} ms，"
        f"按实际规划次数折算每局约 {to_b['mean_ms']/1000:.3f} 和 {e[N2]['mean_ms']/1000:.3f} 秒，"
        f"N=2 相对 N=5 的每局规划时间变化为 {e[N2]['mean_ms']/to_b['mean_ms']-1:+.2%}。",
        "**原生 Loop 已启用。** 视觉和动作专家各有 12 个物理块，中间 6 块共享权重、循环 4 次。"
        "每次规划视觉只执行 30 层并缓存结果。动作每步去噪执行 30 层，N=5 和 N=2 分别合计 150 和 60 层。"
        "两组均固定 Kₐ=4，未做动态跳层或路由。",
        *convergence(d)[:1],
        totals({"scores": {case: scores[case] for case in order}}),
        "前五行为 8/8，末两行为官方对照。每行覆盖四套件全部 2,000 个初态。第 15 轮为补测，选权只比较第 10、20、30 轮的 N=5 总成功数。",
        paired_table({"pairs": {key: d["pairs"][key] for key in keys}}),
        recommendation(d),
        f"**资源**　正式训练 {t['hours']:.3f} 小时，共 {t['gpu_hours']:.2f} 卡时。"
        f"官方 32/10 与所选 8/8 在 N=5 下单次规划均值 {a:.2f} 和 {b:.2f} ms，"
        f"平均每局规划 {from_a['mean_plans']:.2f} 和 {to_b['mean_plans']:.2f} 次，"
        f"估算每局纯规划 {from_a['mean_ms'] / 1000:.3f} 和 {to_b['mean_ms'] / 1000:.3f} 秒。"
        f"八卡评测实测 {d['scores'][B10]['episodes_per_min']:.2f} 和 {d['scores'][winner]['episodes_per_min']:.2f} 局/分。",
        "W 为前者独胜，L 为后者独胜。仅稳定后状态哈希相同的初态进入双侧精确 McNemar 检验。"
        "上表每套件各 500 局，所有正常失败均计入总分。全部配对与未匹配数见下文和 `review/pair_summary.csv`。",
        "## 保存的权重与断点",
        checkpoints(d),
        "同名 EMA 在 `checkpoints/` 中为索引，字节数按目标文件列出。"
        "`latest.pt` 为最后一次滚动断点，15 和 30 轮的永久断点均含优化器、调度器及八卡随机状态。",
    ]


def optimization(d):
    t = d["training"]
    gate, gate0, r = t["checkpoint_gate"], t["gate0"], d["ruler"]
    dry = gate["dry"]
    cfg = dry["config"]
    details = [
        "## 训练与门禁",
        f"官方初始化为 `{OFFICIAL_MODEL}`，SHA256 `{OFFICIAL_SHA}`。"
        f"Min-Max 统计量位于 `{STATS}`，SHA256 `{OFFICIAL_STATS_SHA}`。",
        f"视觉和动作专家各 12 个物理块，按 3+6×4+3 运行，Kₐ=4。"
        f"策略可训参数共 {gate0['trainable']:,} 个，含 {gate0['video']:,} 个视觉参数。"
        "动作损失不直接监督视觉最后一次 K/V 输出后的计算和视频头。VAE 与 UMT5 冻结。"
        "四套件联合训练，40 任务共 1,712 条示范，每轮 277,713 个有效锚点。"
        "双视角左右拼为 224×448，末尾不足 8 步处保留掩码。全流程单权重。",
        "八卡 DDP 全局批量 128，每轮 2,170 次更新，末批 81 个有效样本。"
        "BF16 AMP、TF32、SDPA、fused AdamW，β=(0.9,0.95)，eps=1e−8，权重衰减 0.01，梯度裁剪 1.0。"
        "动作与本体、时间、步长条件的峰值学习率为 1e−4，视觉为 2e−5。"
        "3,255 步线性预热后余弦衰减至峰值 1%，EMA 衰减 min(0.999,(step−1)/(step+9))。",
        "上游 d>0 的监督依赖教师。按本轮禁用教师的约束，每个完整微批 75% 的样本在 d=0 做示范 FM，"
        "25% 在 d∈{1/8,1/5,1/4,1/2} 做自洽训练。用同模型两个 d/2 步的平均速度作停止梯度目标。"
        "仅在到达零时刻的宏步上，用真实示范监督端点和夹爪。FM、局部自洽、端点和夹爪系数依次为 0.5、1、0.5、0.1。"
        "各行分项分别按对应样本组统计，合计损失按整批有效样本统计。具体公式与早期 j8 证据见 [架构审计](audit_architecture.md)。",
        f"本轮启用 `use_gradient_checkpointing=true`，每 {gate['dry']['config']['checkpoint_stride']} 个视觉层重算一层，动作层不重算。"
        f"训练门禁状态为 `{gate['status']}`，包括 50 步八卡测速、10 步写盘后跨进程重载再更新 5 步、"
        "错误统计量拒绝和独立 EMA 的推理前向。详见 [保存与续训回归](checks/checkpoint_gate.json)。",
        f"选定单卡微批 {cfg['micro']}，累积 {cfg['accum']} 次，视觉重计算{'开启' if cfg['recompute'] else '关闭'}。"
        f"试跑后 45 步最慢卡平均 {dry['sec_step']:.3f} 秒/步，最大数据等待占比 {dry['max_data_wait']:.3%}。"
        f"峰值分配 {dry['peak_alloc_gib']:.2f} GiB，观测最低空闲 {dry['minimum_free_gib']:.2f} GiB。"
        "重载后步数、学习率及 EMA 参数误差均为 0。",
        "正式训练时长按训练进程累计，计入保存与探针，排除试跑与重启停机。并发仿真占用的重叠时段只计一次。"
        f"共记录 {len(t['restarts'])} 次重启事件，卡时按 8 张卡乘以训练时长计算。"
        "卡时按有效训练进度计，不含从断点重做的丢失进度。共用设备的任务会影响耗时，卡时不代表独占设备用量。",
        f"巡检日志共 {t['watch']['samples']} 条，其中 {t['watch']['sha256_checked']} 次核验最近断点的完整 SHA256。"
        f"显存余量告警 {t['watch']['memory_warnings']} 次，更新延迟告警 {t['watch']['stale_warnings']} 次。"
        "原始记录见 `logs/health.jsonl`，断点发布记录见 `logs/saves.jsonl`。",
    ]
    if d["initial_ruler"]:
        v=d["initial_ruler"]
        details.append(
            f"首次固定槽位自检仍使用原生 4 倍多重采样。两遍成功数为 {v['successes']}，"
            f"有 {v['success_discordant']} 局互换成败，首动作一致 {v['first_identical']}/20，完整轨迹一致 {v['trajectory_identical']}/20。"
            "复绘不变的炉灶场景时，腕部图像少量像素发生变化。锁定单采样后重跑两遍。"
            "原始试验另存 [首轮自检](review/ruler_v1/checks/deterministic_ruler.json)，未混入正式评测。")
    if t.get("no_recompute"):
        ref = t["no_recompute"]
        details.append(
            f"同一主机关闭重计算时，50 步试跑峰值 {ref['peak_alloc_gib']:.2f} GiB，稳定段 {ref['sec_step']:.3f} 秒/步。"
            f"启用后峰值变化 {dry['peak_alloc_gib']-ref['peak_alloc_gib']:+.2f} GiB，"
            f"单步时间变化 {dry['sec_step']/ref['sec_step']-1:+.1%}。两次试跑均共享 GPU，速度差也可能包含外部负载变化。"
            "原始对照见 [未启用重计算的门禁](checks/no_recompute/checkpoint_gate.json)。")
    if t["restarts"]:
        details.extend(["重启记录见 `logs/restarts.jsonl`。以下逐条保留原始原因与恢复位置。",
                        "```json\n" + "\n".join(json.dumps(event, ensure_ascii=False) for event in t["restarts"]) + "\n```"])
    details.extend([
        "### 每轮 2,170 条训练记录的算术均值",
        md(["轮次", "动作 LR", "视觉 LR", "总损失", "FM", "SC", "梯度范数", "秒/步"],
           [[row["epoch"], *[f"{row[k]:.6g}" for k in ("lr_action", "lr_video", "loss_total", "loss_fm", "loss_sc", "grad_norm", "step_sec")]]
            for row in t["epoch_means"]]),
        "### 训练分布探针与收敛",
        "每任务选两条不同示范的无填充窗口，共 80 个固定样本。EMA 采用完整 ODE，初噪声种子为 42。"
        "各格为反归一化后的 L1 / MSE，夹爪按二值化前的连续值统计。",
        md(["轮次", "步数 N", "平移", "旋转", "夹爪"], [
            [ep, mode[-1], *[f"{r[part]['l1']:.6g} / {r[part]['mse']:.6g}" for part in PARTS]]
            for ep in PROBE_EPOCHS for mode in ("N5", "N2") for r in [d["probes"]["epochs"][str(ep)][mode]]
        ]),
        *convergence(d)[1:],
        "## 闭环与配对",
        f"评测使用 easywam 和 vla-evaluation-harness 提交 `{COMMIT}`。"
        "每套件 10 个任务，每任务官方初态 0–49。seed 42，先执行 30 步空动作，四套件控制步上限依次为 400/400/400/700。"
        "每次重规划重置 CPU 生成器为 42，d=1/N，夹爪执行 sign(1−2g)。"
        "物理 GPU 和槽位按任务预分配，推理 batch 固定为 4，空槽用独立静态输入补齐。"
        "FP32 权重，BF16 autocast，关闭 CUDA Graph、动作融合、路由、跳层和启发式干预。",
        "正式评测和两次锁定自检均将 MuJoCo 离屏多重采样关闭（offsamples=0）。相机尺寸、双视角拼接和抗锯齿缩放保持一致。"
        "边缘像素与默认 4 倍多重采样有差别，本次官方对照与 H8 共享同一渲染设置。"
        "历史分数无法直接作为本次对照。",
        f"用官方 32/8、N=5 在 Long 每任务前两个初态重复两次。重规划图像序列一致 {r['rgb_identical']}/20。"
        f"初态一致 {r['init_identical']}/20，首动作逐位一致率 {r['first_bitwise_rate']:.2%}，"
        f"全轨迹动作逐位一致率 {r['trajectory_bitwise_rate']:.2%}。"
        f"两次分别成功 {r['successes'][0]} 和 {r['successes'][1]} 局，成功状态不同 {r['success_discordant']} 局。"
        "该自检覆盖这 20 个初态，并未复跑全部矩阵。",
        f"N=5 在第 10、20、30 轮中按总成功数选单一权重，同分取较晚轮次。"
        f"N=2 使用所选的 {d['winner']}。配对键为套件、任务编号、初态编号与稳定后状态 SHA256。"
        "双侧检验对 W+L 个不一致配对采用精确二项分布，零不一致时 p=1。"
        "显著性按 0.05 描述，未做多重比较校正。胜者在同一批初态上选出，涉及胜者的 p 值只作探索性参考。",
        f"评测中断备份共 {len(d['interruptions'])} 份，详见汇总 JSON 的 `interruptions`。"
        "已完成的正常失败与成功均保留。中断记录不计入正式局数。",
        paired_table(d),
    ])
    return details


def timing_occupancy(t):
    samples = [(r.get(when, {}), r.get("resident_pid"))
               for batch in ("batch1", "batch4") for r in t[batch].values()
               for when in ("before", "after")]
    counts = [len(set(r["pids"]) - {pid}) for r, pid in samples
              if "pids" in r and pid in r["pids"]]
    if not counts:
        return "计时前后的进程快照不足以判断 GPU 0 的共享状态。"
    present = sum(n > 0 for n in counts)
    return (f"GPU 0 计时前后共采集 {len(samples)} 次进程快照，{len(counts)} 次识别到计时进程。"
            f"其中 {present} 次还存在其他计算进程，最多同时有 {max(counts)} 个其他进程。"
            "快照只能说明进程驻留情况，无法量化算力争用。延迟和吞吐均按本次运行条件报告。")


def latency(d):
    t, scores = d["latency"], d["scores"]
    train_end = datetime.fromisoformat(d["training"]["done"]["ended"]).timestamp()
    early = [k for k in (E10, E15, E20) if scores[k]["started"] < train_end]
    sharing = ("训练结束前已启动 " + "、".join(early) + "，共用设备会影响墙钟吞吐。" if early else "")
    perf = []
    for case in TIMINGS:
        x = t["batch1"][case]
        perf.append([case, *[f"{x[k + '_ms']['mean']:.2f}" for k in ("vae", "prefill", "vis", "act", "act_per_step", "total")],
                     f"{x['total_ms']['p50']:.2f}", f"{x['total_ms']['p95']:.2f}", f"{x['peak_alloc_gib']:.3f}",
                     f"{t['batch4'][case]['requests_per_s']:.2f}"])
    e = t["episode_estimates"]
    change = e[B8]["mean_plans"] / e[B10]["mean_plans"] - 1
    extra = e[B8]["mean_ms"] - e[B10]["mean_ms"]
    return [
        "## 部署延迟与整局成本",
        "同机物理 GPU 0，FP32 权重、BF16 autocast，关闭 CUDA Graph。预热 25 次后用 CUDA Event 计时 100 次。"
        "输入图像、文本和噪声已在设备上，终点为反归一化后的动作张量。视觉合计含 VAE 和预填充。"
        "延迟单位为 ms，显存为单请求峰值分配量，末列为单卡固定批量 4 的规划吞吐。",
        md(["配置", "VAE", "预填充", "视觉合计", "动作", "动作/步", "总均值", "P50", "P95", "显存 GiB", "B4 请求/秒"], perf),
        timing_occupancy(t),
        "按每局实际规划次数乘单次规划均值折算纯规划耗时。官方两组共用 32/10 的单次耗时，"
        "H8 的各轮 N=5 共用所选 H8 权重的同结构耗时。实测墙钟含服务启动、环境仿真和等待，吞吐排除占位请求。"
        f"{sharing}各轮的部署延迟比较统一采用单卡基准。",
        md(["配置", "规划/局", "估算秒/局", "8 卡总分钟", "有效规划/秒", "局/分", "平均活跃槽位"],
           [[k, f"{r['mean_plans']:.3f}", f"{e[k]['mean_ms']/1000:.3f}", f"{r['wall_s']/60:.2f}",
             f"{r['plans_per_s']:.2f}", f"{r['episodes_per_min']:.2f}", f"{r['mean_active_slots']:.2f}"]
            for k, r in scores.items()]),
        f"保持官方权重和 N=5，E 从 10 降至 8，实测每局规划次数变化 {change:+.2%}，"
        f"估算每局规划耗时变化 {extra:+.2f} ms。实际局长受成功时刻及失败数影响，规划次数比可以偏离按执行长度推算的 1.25 倍。",
        "官方 32/10 的 N=2 仅做计时，未纳入本次全量闭环。两种动作窗口的成功率比较以 N=5 为准。",
    ]


def long_analysis(d):
    tasks = [row for row in d["tasks"] if row["suite"] == LONG]
    summary, winner = d["long"], d["winner"]
    cols = ("boundary_mse", "inside_mse", "jerk_2nd_mse", "jerk_3rd_mse", "switches")
    head = ["边界均方", "块内均方", "二阶差分均方", "三阶差分均方", "夹爪切换数"]
    def values(row):
        return ["—"] * len(cols) if row is None else [f"{row[k]:.7g}" for k in cols]

    differences = [row[winner] - row[B10] for row in tasks]
    worst = min(differences)
    hardest = max(50 - row[winner] for row in tasks)
    def ids(items):
        return "、".join(map(str, items))
    focus = f"{winner} 失败最多的是任务 {ids(row['task_id'] for row in tasks if 50-row[winner] == hardest)}，每项失败 {hardest}/50。"
    if worst < 0:
        focus += f"相对官方 32/10，任务 {ids(i for i, v in enumerate(differences) if v == worst)} 的降幅最大，每项少成功 {-worst} 局。"
    else:
        focus += "相对官方 32/10，所选权重在这 10 项任务上的成功数均未下降。"
    x = summary[winner]["first100"]
    y = summary[B8]["first100"]
    return [
        "## Long 的 500 个初态",
        "每格为 50 个初态中的成功数。任务编号从 0 起。",
        md(["任务", "指令", *CASES], [[r["task_id"], r["instruction"], *[r[k] for k in CASES]] for r in tasks]),
        focus,
        "从 SQLite 读取每局实际执行的前 100 步，提前结束则只取已有动作。"
        "在平移和旋转六维上计算相邻动作之差的均方。E=8 取第 9、17、25 至 97 步与前一步的变化作为边界，"
        "E=10 则取第 11、21 至 91 步。其余变化归为块内。抖动以二阶和三阶差分均方描述，夹爪单列命令切换次数。"
        "先按局计算再等权平均，每组均纳入 500 局。",
        md(["配置", "不足百步局数", *head],
           [[k, row["short"], *values(row["first100"])] for k, row in summary.items()]),
        f"同为 E=8、N=5，{winner} 相对官方 32/8 的边界均方变化 {x['boundary_mse']-y['boundary_mse']:+.5g}，"
        f"块内变化 {x['inside_mse']-y['inside_mse']:+.5g}，二阶差分均方变化 {x['jerk_2nd_mse']-y['jerk_2nd_mse']:+.5g}。"
        "运动强度、操作阶段和路径均可能影响这些量，单看边界或抖动无法确定失败原因。",
        "### 仅失败局的前 100 步",
        "各配置失败集合不同，空格用横线表示无失败样本。",
        md(["配置", "失败数", *head], [[k, 500-d["scores"][k]["suites"][LONG]["successes"], *values(row["failures"])]
                                      for k, row in summary.items()]),
        "### 逐任务动作统计",
        "以下各行包含该任务全部 50 个初态。平移、旋转分项及每局贡献的边界数见 `review/long_first100.csv`。",
        md(["编号", "配置", "失败数", *head],
           [[i, k, 50-tasks[i][k], *values(summary[k]["per_task"][i])] for i in range(10) for k in CASES]),
    ]


def publish(verify):
    if not (C / "train_done.json").exists():
        raise SystemExit("尚无完整训练归档，无法复核最终结果。")
    manifest = verify_weights()
    train = training()
    probes = probe_results()
    evidence = evaluate_archive(manifest, verify)
    d = dict(status="COMPLETE", initial_ruler=initial_check(), **evidence, manifest=manifest, training=train, probes=probes,
             latency=timing(evidence), inputs_sha256=fingerprints())
    diagnostics = long_analysis(d)
    lines = overview(d) + optimization(d) + latency(d) + diagnostics[:7] + [
        "详见 [Long 全部逐任务行为与失败统计](failure_analysis_long.md)。",
        "## 复核",
        f"在 `{OUT}` 执行 `bash reproduce_commands.sh verify`。CPU 只读复核共 {d['sqlite_checked']} 个评测 SQLite，"
        "涵盖两次锁定自检、六组主评测与一组全量补测。逐步重算动作散列、总分、配对、Long 行为统计、训练曲线与延迟样本。"
        "复核同时校验权重与断点 SHA256、CSV、汇总 JSON 和两份中文报告。"
        "复核不重新训练模型，也不执行仿真或 GPU 探针。",
    ]
    emit("summary_metrics.json", json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", verify)
    emit("failure_analysis_long.md", "# R08　Long 失败与动作统计\n\n" + "\n\n".join(diagnostics) + "\n", verify)
    emit("RETURN.md", "\n\n".join(lines) + "\n", verify)
    print("Verified" if verify else "Published", {k: v["successes"] for k, v in d["scores"].items()})
    print("PASS", digest(OUT / "RETURN.md"), digest(OUT / "summary_metrics.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("final", "verify"))
    options = parser.parse_args()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Use env.sh to hide GPUs"
    publish(options.mode == "verify")
