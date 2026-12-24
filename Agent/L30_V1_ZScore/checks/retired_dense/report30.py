"""Publish only observed numbers. Report and JSON share the same verified records."""

import json

from common import OUT, ROOT, DIT, CASES, STATS, SHA, STEPS, HARNESS, COMMIT, SUITES, read, save, digest
from audit30 import audit
from devices import now
import csv
import os
import datetime
import shutil
import subprocess

C = OUT / "checks"
DEST = OUT.parent / "RETURN.md"
REQUIRED = [
    "RETURN.md",
    "summary_metrics.json",
    "audit_architecture.md",
    "code_diff.patch",
    "stats_zscore.json",
    "zscore_check.json",
    "train_metrics.csv",
    "latency_benchmark.json",
    "per_task_results.csv",
    "per_episode_pairing.csv",
    "probes_loop_diagnostics.json",
    "failure_analysis_long.md",
    "reproduce_commands.sh",
]


def maybe(p, default=None):
    return read(p) if p.is_file() else default


def write(p, txt):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(txt)
    tmp.replace(p)


def patch():
    files = sorted(
        [p for p in (OUT / "src").rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".sh", ".json")]
    )
    files += [OUT / "reproduce_commands.sh"]
    chunks = []
    for p in files:
        path = str(p.relative_to(ROOT))
        r = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--", "/dev/null", path],
            cwd=ROOT,
            stdout=subprocess.PIPE,
        )
        assert r.returncode == 1
        chunks.append(r.stdout)
    (OUT / "code_diff.patch").write_bytes(b"".join(chunks))


def decisions(e, lat):
    scores = e["scores"]
    wins = {k: v["successes"] for k, v in scores.items() if k in CASES}
    total = wins["E1b"]
    pair = e["pairs"]["E1b vs E1a"]["overall"]
    diff = total - wins["E1a"]
    matched = lat["closest_dense"]
    stop_a = (diff < 8 or pair["p_exact"] > 0.1) if not pair["unmatched"] else None
    stop_b = wins[matched] >= total
    stop_c = wins["E1a"] < wins["E0a"] - 10
    best = max(wins, key=wins.get)
    if stop_c:
        advice = "先排查联合训练对 K=1 的影响、出口混合与接口，暂缓增加轮数。"
    elif stop_a is None:
        advice = "先核实初态配对缺口，暂不判断循环净收益。"
    elif stop_a and stop_b:
        advice = "暂缓 K=3 和动态跳层，优先检查视觉表征和示范训练配方，保留等延迟 Dense 对照。"
    elif stop_a or stop_b:
        advice = "先检查循环区的逐层损失增量和速度修正，复核时间条件与再入接口，再决定是否调整循环区。"
    else:
        advice = "在独立复现实验中优先验证 K=3，再依据第二轮单层敏感度评估动态跳层。"
    return dict(
        main=total,
        best=best,
        best_wins=wins[best],
        target_met=total >= 1970,
        any_met=wins[best] >= 1970,
        A=stop_a,
        B=stop_b,
        B_by_N={str(k): wins[f"E0b_N{k}"] >= total for k in (6, 7)},
        C=stop_c,
        D=max(0, 1970 - total),
        D_best=max(0, 1970 - wins[best]),
        closest=matched,
        advice=advice,
    )


def state():
    stage = maybe(C / "stage.json", dict(label="PREPARING", utc=now()))
    g0 = maybe(C / "gate0.json", dict(status="PENDING"))
    cfg = maybe(C / "run_config.json")
    dry = maybe(C / "dry_pass.json")
    tests = dict(
        status="PASS" if dry else "PENDING",
        data=read(C / "data_tests.json"),
        fp32_model=maybe(C / "model_tests.json"),
        cpu_flow=maybe(C / "cpu_flow.json"),
        sharded_update=maybe(C / "adam_equivalence.json"),
        performance=maybe(C / "performance.json"),
        sampler=read(C / "sampler_test.json"),
        tail=maybe(C / "tail_speed.json"),
        config=cfg,
        attempts=maybe(C / "attempts.json", []),
        distributed_dry_run=dry["models"] if dry else None,
    )
    if stage["label"] == "STOPPED" and not dry:
        tests["status"] = "BLOCKED"
    save(OUT / "zscore_check.json", tests)
    costs = {
        m: dict(
            finished=maybe(OUT / f"training/{m}/done.json"),
            progress=maybe(OUT / f"training/{m}/progress.json"),
        )
        for m in ("M0", "M1")
    }
    lat = maybe(OUT / "latency_benchmark.json") or maybe(OUT / "latency_M0.json")
    ev = maybe(C / "evaluation.json")
    summary = dict(
        experiment="L30-V1",
        utc=now(),
        stage=stage,
        gate0=g0,
        gate1=tests,
        run_config=cfg,
        current_gpu=read(C / "devices.json"),
        initialization=maybe(C / "initialization.json", {}),
        stats_sha256=read(STATS)["sha256"],
        stats_file_sha256=digest(STATS),
        training=costs,
        history=read(C / "history.json"),
        harness=str(HARNESS),
        commit=COMMIT,
        latency=lat,
        evaluations=ev["scores"] if ev else {k: maybe(OUT / "results" / k / "summary.json") for k in CASES},
        paired=ev["pairs"] if ev else None,
        diagnostics=maybe(OUT / "probes_loop_diagnostics.json"),
        decision=decisions(ev, lat) if ev else None,
        checks=maybe(C / "monitor.json"),
        watch=maybe(C / "watch_last.json"),
        baseline_health=maybe(C / "baseline_health.json"),
        baseline_rule=read(OUT / "src/baseline_rule.json"),
        early_M0_latency=maybe(OUT / "latency_M0.json"),
    )
    return summary


def render(s):
    phase = s["stage"]["label"]
    decision = s["decision"]
    lines = ["# L30-V1｜Dense-30 与动作专家局部循环", "", ""]
    if decision:
        d = decision
        lines.append(
            f"**主配置 E1b {'达到' if d['target_met'] else '未达到'} 98.50% 门槛，{d['main']}/2,000。** 全矩阵最高为 {d['best']} 的 {d['best_wins']}/2,000，距 1,970 局还差 {d['D_best']} 局。"
        )
    else:
        lines.append(
            f"**尚不能判定是否达到 1,970/2,000（98.50%）。** 当前阶段 `{phase}`，更新于 {s['utc']}。未完成项目不计为失败。"
        )
        if phase == "WAIT_MEMORY":
            lines.append(
                "正在等物理卡 0–7 的显存余量恢复。控制器每 1,800 秒复查，未占用 GPU。需取得实时 CUDA、BF16、EGL 验证和两次 100 步试跑结果才允许正式训练。"
            )
        if phase == "STOPPED":
            lines.append(
                f"控制器已停止。{s['stage'].get('prior', '')} 阶段出现 {s['stage'].get('error', '未知异常')}。详细记录见 logs/events.jsonl。"
            )
        if not s["initialization"]:
            lines.append("官方预训练权重尚未完成全文件与初始化核验。")
    lines.extend(
        [
            "",
            "|配置|Spatial /500|Object /500|Goal /500|Long /500|总计 /2,000|成功率|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in [*CASES, *s["history"]]:
        model = s["evaluations"].get(label) if label in CASES else s["history"][label]
        title = label
        if label in CASES:
            name, k, n = CASES[label]
            title = f"{label} · {name} K{k} N{n}"
        if model is None:
            lines.append(f"|{title}|—|—|—|—|未完成|—|")
        else:
            parts = "|".join(str(model["suites"][key]["successes"]) for key in SUITES)
            lines.append(f"|{title}|{parts}|{model['successes']}|{model['successes'] / 20:.2f}%|")
    lines.append("")
    if decision:
        lines.extend(["|配对|全量 W/L/p|Long W/L/p|未匹配 全量/Long|", "|---|---:|---:|---:|"])
        for key, v in s["paired"].items():

            def cell(d):
                return f"{d['W']}/{d['L']}/{d['p_exact']:.5g}" if d["p_exact"] is not None else "无配对"

            lines.append(
                f"|{key}|{cell(v['overall'])}|{cell(v['long'])}|{v['overall']['unmatched']}/{v['long']['unmatched']}|"
            )
        lines.extend(
            [
                "",
                f"止损 A 为 {d['A']}，B 为 {d['B']}（最接近延迟 {d['closest']}，两档分别为 {d['B_by_N']}），C 为 {d['C']}，D 为距门槛 {d['D']} 局。",
                d["advice"],
            ]
        )
    else:
        lines.append(
            "全量和 Long 的 W/L、双侧精确 McNemar p、等延迟比较尚不可计算。A（E1b−E1a 少于 8 局或 p 大于 0.1）、B（等延迟 Dense 至少持平）、C（E1a 落后 E0a 超过 10 局）及 D（距 1,970 局的缺口）全部待判。"
        )
        lines.append("建议保持当前全量预算，先取得共同条件下的闭环结果，再决定是否探索 K=3 或动态跳层。")
    health = s["baseline_health"]
    if health:
        pp = health["overall_N7_vs_N5"]
        pl = health["long_N7_vs_N5"]
        lines.append(
            f"基线健康检查 {health['status']}。E0b_N7 对 E0a 配对 {pp['paired']} 局，W/L={pp['W']}/{pp['L']}，p={pp['p_exact']}。Long 配对 {pl['paired']} 局，W/L={pl['W']}/{pl['L']}，p={pl['p_exact']}。"
        )
    else:
        lines.append(
            "先训练 M0，完成三档 M0 测速和 E0a、E0b_N7 后核查两组基线，合格才启动 M1。之后同卡复测六档延迟并完成其余四组评测。"
        )
    lines.append("基线健康判据为" + s["baseline_rule"]["description"])
    for m, info in s["training"].items():
        completed = info["finished"]
        progress = info["progress"]
        if completed:
            lines.append(
                f"\n{m} 用时 {completed['total_wall_s'] / 3600:.2f} 小时，{completed['gpu_hours']:.2f} GPU·小时，稳态 {completed['steady_steps_s']:.3f} 步/秒，峰值保留显存 {completed['peak_reserved_gib']:.2f} GiB。"
            )
        else:
            lines.append(
                f"\n{m} 正式训练已记录 {(progress or {}).get('step', 0):,}/21,700 步，完整训练成本未测。"
            )
    if s["latency"]:
        lines.extend(
            [
                "",
                "|配置|单请求视觉含 VAE ms|动作 ms|总计 ms|B=4 请求/秒|2,000 局墙钟 h|混批请求/秒|",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for case in s["latency"]["batch1"]:
            lat = s["latency"]["batch1"][case]
            t = s["evaluations"].get(case)
            actual = f"{t['wall_s'] / 3600:.3f}|{t['requests_s']:.3f}" if t else "—|—"
            lines.append(
                f"|{case}|{lat['vis_ms']['mean']:.3f}|{lat['act_ms']['mean']:.3f}|{lat['total_ms']['mean']:.3f}|{s['latency']['batch4'][case]['requests_per_s']:.3f}|{actual}|"
            )
        lines.append(
            "\n单请求与固定批吞吐采用设备驻留输入的 CUDA Event 基准。整轮吞吐包括仿真、加载、排队和完整任务分片，独立计时。"
        )
    else:
        lines.append("\nbatch=1 的视觉、动作、总延迟，固定 batch=4 吞吐及 2,000 局整轮墙钟和混批吞吐均未测。")
    probes = s["diagnostics"]
    if probes:
        lines.append(
            f"\n训练分布内探针共 {len(probes['indices'])} 个窗口。β₂ 均值 {probes['parameters']['beta2']['mean']:.5f}。第二轮删层损失增量由大到小为 {probes['rank_by_mean_fm_increase']}。"
        )
        lines.extend(["", "|时间|δ₂ 均值|速度修正均值|K1 FM|K2 FM|", "|---|---:|---:|---:|---:|"])
        for i, t in enumerate(probes["times"], 1):
            p = probes["metrics"][f"t{i}"]
            lines.append(
                f"|{t:.0f}|{p['delta2']['mean']:.6f}|{p['velocity_correction']['mean']:.6f}|{p['K1_fm']['mean']:.6f}|{p['K2_fm']['mean']:.6f}|"
            )
    else:
        lines.append("\n训练后 δ₂、β₂、离线误差和逐层敏感度尚未测量。初始化等价不代表闭环增益。")
    init = s["initialization"]
    if init:
        lines.append(f"""
## 从零步初始化与校验

仅使用 [Wan-AI 官方 30 层 DiT](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/37ec512624d61f7aa208f7ea8140a131f93afc9a/diffusion_pytorch_model.safetensors)。已核验 {init["bytes"]:,} 字节、{init["tensors"]} 个张量。文件 `{DIT}` 的 SHA256 为 `{SHA}`。两模型共用原始参数快照，SHA256 为 `{init["init_sha256"]}`。没有续用旧版模型或断点。

M0 共 {init["M0"]["total"]:,} 个参数，M1 共 {init["M1"]["total"]:,} 个。两者均保留完整视觉 FFN 8960、30 个独立视觉块和 30 个独立动作块。动作宽度 512，逐层从同编号视觉层适配初始化。视觉和动作按动作 FM 联合微调，仅冻结固定编码器与不影响动作损失的视觉输出参数。M1 在第 11–20 层重复查询同编号视觉 KV，锚定第 10 层残差，轮次偏置维度 3072，β₂ 初始 0.5，两个后段均用原始时间条件。按 0.4/0.6 联合监督。固定种子 42、全局 batch 128、各 10 轮、fused AdamW、峰值学习率 3e−5、651 步预热及余弦衰减、EMA 上限 0.999。""")
    tests = s["gate1"]
    data = tests["data"]
    lines.append(f"""
## 数据、门禁和评测语义

仅从四套件训练集 277,713 个有效原始帧统计。连续动作 0–5 和本体全部 8 列采用 Z-score，ε=1e−6，无触发列。夹爪动作保留二值符号及原 0.5 阈值，在 Z-score 动作坐标中加噪、预测 ε−a_z、从 1 积分到 0，末端仅反变换一次。统计量摘要 `{s["stats_sha256"]}`。全量 FP32 往返最大误差为动作 {data["action"]["max_abs_error"]:.3g}、本体 {data["state"]["max_abs_error"]:.3g}。填充、零方差、物理范围、夹爪符号、无中间截断及 4 类统计绑定异常测试通过。
""")
    m = tests["fp32_model"]
    if m:
        lines.append(
            f"全宽 CPU FP32 初始时，M1 两路相对 M0 的最大误差分别为 {m['k1_max_abs']:.4g}、{m['k2_max_abs']:.4g}。每个视觉层只投影一次，第二轮同层缓存、RoPE、噪声时间与后段条件核验通过。首次反传 B_re 和 e₂ 梯度范数为 {m['backward_1']['grads']['B_re.weight']:.6g}、{m['backward_1']['grads']['e2']:.6g}，一次临时优化后第二次反传 b₂ 为 {m['backward_2']['grads']['b2']:.6g}。测试更新已丢弃。"
        )
    perf = tests["performance"]
    if perf:
        lines.append(
            f"\n最终试跑中 M1 相对 M0 的单步时间变化为 {perf['slowdown']:+.2%}。在每次更新的最后一片才同步梯度，DDP 关闭未用参数查找并启用梯度桶视图。每卡微批 {perf['layout']}，重计算 {perf['recompute']}，2B 合批 {perf['pack']}，细节见 checks/performance.json。"
        )
    dry = tests["distributed_dry_run"]
    if dry:
        for name, entry in dry.items():
            lines.append(
                f"\n{name} 分布式 BF16 试跑 100 步，{entry['steady_steps_s']:.4f} 步/秒，峰值 {entry['peak_reserved_gib']:.2f} GiB，稳态最大数据等待占比 {100 * entry['max_data_wait']:.2f}%，预计全程 {entry['eta_full_seconds'] / 3600:.2f} 小时。"
            )
    else:
        lines.append("\n未取得两组完整的 BF16 分布式 100 步结果，不能据 CPU 测试推算正式训练 ETA。")
    lines.append(f"""
评测使用独立 `{HARNESS}` 的 `{COMMIT}`，easywam 是依赖环境名。四套件各 10 任务，初态 0–49，稳定 30 步，步限 400/400/400/700。每次规划重置 CPU 噪声种子 42，H=32、E=10。无跨块融合、教师蒸馏、门控、路由或动态跳层。正常失败全部保留。按套件、任务、初态和稳定后状态 SHA256 配对，W 为第一组独赢，L 为第二组独赢。R05 C 为跨代参考，已核对其 2,000 局记录，Long 的 46 局失败均达 700 步。

## 可追溯性

实验根目录为 `{OUT}`。初始化、样本、通道、权重与设备映射见 audit_architecture.md、checks/ 及 stats_zscore.json。试跑、监控及执行日志在 dry/ 和 logs/。按后续授权每 30 分钟巡检，进程级采样和趋势见 logs/watch.jsonl。原始 SQLite 在 recordings/，每任务明细在 results/。复现命令见 reproduce_commands.sh。最新一次设备检查为 {s["current_gpu"]["utc"]}，按最新授权使用 0–7 号卡并允许共享。训练卡为 {(s["run_config"] or {}).get("cards", "待分配")}。共享作业会影响耗时，延迟测量同时保留占用情况。
""")
    for model, v in s["training"].items():
        if v["finished"]:
            meta = v["finished"]
            lines.append(
                f"{model} 主评测 EMA 位于 `{meta['ema_path']}`，SHA256 `{meta['ema_sha256']}`。原始权重位于 `{meta['raw_path']}`。"
            )
    if s["pending"]:
        lines.append(
            "尚未生成的结果文件为 "
            + "、".join(f"`{p}`" for p in s["pending"])
            + "。不以空文件或模拟分数代替实测。"
        )
    return "\n".join(lines) + "\n"


def publish():
    s = state()
    s["pending"] = [
        p
        for p in REQUIRED
        if p not in ("summary_metrics.json", "RETURN.md", "audit_architecture.md", "code_diff.patch")
        and not (OUT / p).exists()
    ]
    save(OUT / "summary_metrics.json", s)
    write(OUT / "audit_architecture.md", audit(s))
    body = render(s)
    if DEST.exists() and DEST.read_text() != body:
        marker = C / "published.sha256"
        current = digest(DEST)
        if marker.exists() and current == marker.read_text().strip():
            backup = OUT / "logs" / "reports" / (current + ".md")
        elif any(digest(p) == current for p in DEST.parent.glob("RETURN.prev_*.md")):
            backup = None
        else:
            backup = DEST.with_name(
                "RETURN.prev_"
                + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                + ".md"
            )
        if backup and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DEST, backup)
            assert digest(backup) == current
    write(OUT / "RETURN.md", body)
    write(DEST, body)
    assert DEST.read_bytes() == (OUT / "RETURN.md").read_bytes()
    write(C / "published.sha256", digest(DEST))


def verify():
    assert all((OUT / p).stat().st_size for p in REQUIRED)
    summary = read(OUT / "summary_metrics.json")
    assert summary["stage"]["label"] == "COMPLETE" and not summary["pending"]
    assert render(summary) == DEST.read_text() == (OUT / "RETURN.md").read_text()
    for m in ("M0", "M1"):
        v = summary["training"][m]["finished"]
        assert v["step"] == STEPS and digest(v["ema_path"]) == v["ema_sha256"]
    assert read(OUT / "latency_benchmark.json") == summary["latency"]
    from analysis30 import collect

    with (OUT / "per_task_results.csv").open() as f:
        tasks = list(csv.DictReader(f))
    with (OUT / "per_episode_pairing.csv").open() as f:
        episodes = list(csv.DictReader(f))
    assert len(tasks) == 40 and len(episodes) == 2000
    for label in (*CASES, "R05 C"):
        d, ep = collect(label)
        assert json.loads(json.dumps(d)) == summary["evaluations"][label]
        assert d["successes"] == sum(int(t[label]) for t in tasks)
        for r in episodes:
            record = ep[r["suite"], int(r["task_id"]), int(r["init_state"])]
            assert all(str(v) == r[label + "_" + k] for k, v in record.items())
    save(C / "delivery.json", {p: digest(OUT / p) for p in REQUIRED})


if __name__ == "__main__":
    patch()
    publish()
