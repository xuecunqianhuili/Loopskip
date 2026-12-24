"""Publish and replay complete H8 N5 cohorts before the official controls finish."""
import argparse
import csv
import itertools
import json
import os
from datetime import datetime, timedelta, timezone

from archive08 import PARTS, gates, probe_results
from common import OUT, C, LOG, PER_EPOCH, STEPS, OFFICIAL_SHA, OFFICIAL_STATS_SHA, SUITES, read, save, digest
from records08 import (E10, E15, E20, E30, EPOCHS, RULERS, LONG, collect, emit, matches,
                       pair, ruler_check, table, task_tables)
from report08 import md, paired_table, totals, checkpoints, pvalue, convergence

def snapshot(folder, stage, verify):
    # Capture live progress only once. Verify the same cutoff even after training finishes.
    path = folder / "cutoff.json"
    if not path.exists():
        assert not verify
        progress = read(LOG / "train_live.json")
        if stage == 30:
            progress = read(C / "train_done.json")
            assert progress["step"] == STEPS
        manifest = read(OUT / "manifest.json")
        matches(manifest, source_sha256=OFFICIAL_SHA, stats_sha256=OFFICIAL_STATS_SHA, horizon=8)
        assert not (LOG / "publishing.json").exists()
        save(path, dict(training=progress, manifest=manifest))
    snap = read(path)
    progress = snap["training"]
    count = progress["step"]
    assert stage * PER_EPOCH <= count <= STEPS
    if stage == 30:
        assert progress == read(C / "train_done.json")
    else:
        with (OUT / "train_metrics.csv").open() as f:
            row = next(itertools.islice(csv.DictReader(f),count-1,count))
        assert all(float(v)==progress[k] for k,v in row.items())
    files = snap["manifest"]["files"]
    current = read(OUT / "manifest.json")["files"]
    entries = {name:h for h,name in (line.split() for line in (OUT / "weights.sha256").read_text().splitlines())}
    journal = [json.loads(line) for line in (LOG / "saves.jsonl").read_text().splitlines()]
    seen = {}
    for name,r in files.items():
        p = OUT / name
        assert r["path"]==str(p) and p.resolve().is_relative_to(OUT)
        if name=="checkpoints/latest.pt":
            assert any(all(entry[k]==v for k,v in r.items()) for entry in journal)
            if r != current[name]:
                assert current[name]["step"] > r["step"]
                continue
        assert r == current[name] and entries[name]==r["sha256"]
        assert p.stat().st_size == r["size_bytes"]
        if p.resolve() not in seen:
            print("SHA256",name,flush=True)
            seen[p.resolve()] = digest(p)
        assert seen[p.resolve()] == r["sha256"]
    return snap

def compute(stage, folder, verify):
    snap = snapshot(folder,stage,verify)
    manifest = snap["manifest"]
    gate = gates()
    matches(read(C/"gate0.json"), status="PASS", report=digest(OUT/"audit_architecture.md"))
    cases = (E10,E15,E20) + ((E30,) if stage==30 else ())
    scores, episodes, dbs = {},{},set()
    assignment = {}
    for case in RULERS + cases:
        score,eps,slots,paths = collect(case,manifest,None)
        assert all(assignment.setdefault(k,v)==v for k,v in slots.items())
        assert not paths.intersection(dbs)
        dbs.update(paths)
        episodes[case]=eps
        if case not in RULERS:
            assert score["trials"]==2000 and score["sqlite_checked"]==40
            scores[case] = score
    ruler = ruler_check(*(episodes.pop(k) for k in RULERS))
    pairs = {}
    for b,a in itertools.combinations(cases,2):
        pairs[f"{a} − {b}"] = {k:pair(episodes[a],episodes[b],k=="Long") for k in ("all","Long")}
    prefix = str(folder.relative_to(OUT)) + "/"
    table(prefix+"review/pair_summary.csv",[
        dict(comparison=k,subset=scope,**v) for k,p in pairs.items() for scope,v in p.items()
    ],verify)
    tasks,behavior = task_tables(episodes,scores,verify,prefix)
    if stage==30:
        winner = max(reversed(EPOCHS),key=lambda k:scores[k]["successes"])
        matches(read(C/"winner.json"),case=winner,sha256=scores[winner]["sha256"],
                totals={k:scores[k]["successes"] for k in EPOCHS})
    else:
        winner = None
    last_probe = max(int(p.split("ep")[-1][:2]) for p in manifest["files"] if p.startswith("weights/H8_ep"))
    return dict(status="INTERIM",milestone=stage,**snap,gate=gate["status"],ruler=ruler,
                scores=scores,pairs=pairs,sqlite_checked=len(dbs),tasks=tasks,long=behavior,
                probes=probe_results(last_probe),winner=winner,winner_candidates=list(EPOCHS))

def long_sections(d):
    scores = d["scores"]
    tasks = [r for r in d["tasks"] if r["suite"]==LONG]
    cols = ("boundary_mse","inside_mse","jerk_2nd_mse","jerk_3rd_mse","switches")
    change = [r[E20]-r[E10] for r in tasks]
    top = sorted(range(10), key=lambda t:change[t], reverse=True)[:3]
    main = "、".join(f"任务 {t}（{change[t]:+d} 局）" for t in top)
    return [
        "## Long 逐任务结果与运动统计",
        f"每项 50 局，任务编号从 0 起。第 10 至 20 轮改善最多的三项为{main}，合计净增 {sum(change[t] for t in top)} 局。",
        md(["任务","指令",*scores],[[r["task_id"],r["instruction"],*[r[k] for k in scores]] for r in tasks]),
        "从每组 500 局实际执行的前 100 步提取平移和旋转六维动作。将第 9、17、25 至 97 步与上一步的变化计入边界，其余计入块内。先逐局计算均方，再对整组等权平均。二阶和三阶差分描述抖动，夹爪切换数单列。短于 100 步时只取实际动作。",
        md(["配置","不足百步","边界均方","块内均方","二阶差分均方","三阶差分均方","平均夹爪切换数"],
           [[k,r["short"],*[f"{r['first100'][c]:.6g}" for c in cols]] for k,r in d["long"].items()]),
        "这些统计包含成功和失败局。动作幅度和路径长度都会影响均方值，无法据此确定失败原因。"
    ]

def overview(d):
    stage = d["milestone"]
    results = d["scores"]
    t = d["training"]
    early = d["pairs"][f"{E20} − {E10}"]["all"]
    late = d["pairs"][f"{E20} − {E15}"]["all"]
    long_gain = results[E20]["suites"][LONG]["successes"]-results[E10]["suites"][LONG]["successes"]
    stamp = datetime.fromisoformat(t.get("ended") or t["utc"]).astimezone(timezone(timedelta(hours=8)))
    prefix = f"第 {stage} 轮及之前的 N=5 闭环结果"
    if stage==20:
        title = f"**第 20 轮成功率 {results[E20]['successes']/20:.2f}%**，较第 10 轮提高 {early['net']/20:.2f} 个百分点。"
        status = ("第 30 轮仍在训练，完整 EMA 归档后优先评测 H8_ep30_N5。随后测官方 32/10、32/8 和选定权重的 N=2。"
                  "第 25 轮只完成离线探针。待官方对照、单请求计时和第 30 轮结果齐备，再决定 Loop/Skip 的执行周期。")
    else:
        title = f"**第 30 轮成功率 {results[E30]['successes']/20:.2f}%**。N=2 将使用 {d['winner']} 的单一权重。"
        status = "30 轮训练与 H=8 的四轮 N=5 闭环已完成。官方 32/10、32/8、选定权重 N=2 和单请求延迟将在终版中汇总。"
    rows = [
        "# R08　LoopedWAM-E 8/8 阶段报告",
        f"{title} 此版收录{prefix}，共 {len(results)*2000:,} 局。每个套件 500 局，每个权重联合覆盖全部 40 个任务。",
        totals(d),
        paired_table(d),
        "W 为前者独胜，L 为后者独胜。按套件、任务编号、初态编号和稳定后的完整状态哈希配对。"
        "p 值来自双侧精确 McNemar 检验，未做多重比较校正。所有正常失败都计入总分。",
        f"**第 10 轮仍有明显提升空间。** 第 20 轮比第 10 轮净多成功 {early['net']} 局（p={pvalue(early['p'])}），"
        f"其中 Long 贡献 {long_gain} 局。第 15 到 20 轮净增 {late['net']} 局（p={pvalue(late['p'])}），"
        "增益缩小，尚无充分证据认定这两轮表现有差异。"
        "早期 j8 的监督方式、路由和去噪步数不同，不能把与其 89.20% 的差距单独归因于训练轮数。",
        *(convergence(d)[:1] if stage==30 else []),
        f"**训练快照**　北京时间 {stamp:%Y-%m-%d %H:%M:%S}，{t['step']:,} / 65,100 步，"
        f"累计 {t['elapsed']/3600:.2f} 小时、{8*t['elapsed']/3600:.2f} 卡时。{status}",
        "## 评测速度与协议",
        md(["配置","总分钟","八卡局/分钟","平均规划次数/局","有效规划/秒","执行错误"],
           [[k,f"{r['wall_s']/60:.2f}",f"{r['episodes_per_min']:.2f}",f"{r['mean_plans']:.2f}",
             f"{r['plans_per_s']:.2f}",0] for k,r in results.items()]),
        "八卡用时覆盖实际评测进程与仿真。三组提前评测和训练共享设备。各组墙钟时间受负载与局长影响，不能直接当作单请求推理延迟。",
        "采用 vla-evaluation-harness 的 easywam 环境，提交 `a7d3f9d7f`，"
        "H=8、E=8、N=5。每任务 50 个官方初态，统一种子 42，空动作稳定 30 步，控制上限依次为 400、400、400、700。"
        "CPU 噪声生成器每次重置为 42。权重 FP32，BF16 自动混合精度，关闭 CUDA Graph。固定每张卡任务和四个槽位，空槽独立补齐。"
        "保留原生循环深度，关闭跨块融合、动态路由、跳层和启发式重试。",
        "最初开启多重采样时，Long 两次自检的轨迹存在差异。锁定 MuJoCo 的 offsamples=0 后，"
        f"两次 20 局自检的画面、首动作与整条动作轨迹逐位一致，均成功 {d['ruler']['successes'][0]}/20 局。"
        "初次自检另行保留，不计入此表。",
        "## 训练与固定探针",
        "从官方 LoopedWAM-E 初始化，沿用 Min-Max、双视角 224×448 和原生 3+6×4+3 结构，Kₐ=4。"
        "四套件共 1,712 条示范，每轮 277,713 个有效窗口，全局批量 128。八卡训练启用梯度检查点，每三个视觉虚拟层重算一层。"
        "峰值学习率为动作 1e−4、视觉 2e−5。75% 样本采用 d=0 示范 FM，25% 做两半步自洽监督，覆盖推理 d=0.2 和 0.5。"
        "未启用教师或视频损失。详见 `audit_architecture.md`。",
        "固定 80 个无填充窗口，每任务 2 个。下表为完整 ODE 后的物理动作误差，每格依次列出 L1 和 MSE。训练集内探针衡量拟合程度，闭环成功率另行计算。",
        md(["轮次","步数 N","平移 L1 / MSE","旋转 L1 / MSE","夹爪 L1 / MSE"],
           [[ep,mode[1:],*[f"{v[mode][key]['l1']:.6g} / {v[mode][key]['mse']:.6g}" for key in PARTS]]
            for ep,v in d["probes"]["epochs"].items() for mode in ("N5","N2")]),
        *long_sections(d),
        "## 已归档断点与权重",
        checkpoints(d),
        "表中哈希对应训练快照。`latest.pt` 随后会滚动更新，历史登记见 `logs/saves.jsonl`。"
        "同名 EMA 在 `checkpoints/` 下为索引。第 15 轮全量补测只用于观察收敛，N=2 选权范围仍为第 10、20、30 轮。",
        "## 复核",
        f"阶段归档在 `review/interim_ep{stage}/`。进入 `{OUT}` 执行 `bash reproduce_commands.sh verify-interim {stage}`。"
        f"CPU 回放检查 {d['sqlite_checked']} 个 SQLite（含自检 20 个）、逐步动作哈希、固定槽位、权重与探针。"
        "逐任务与逐局表为 `per_task_results.csv`、`per_episode_pairing.csv`，配对明细和 Long 前百步统计在 `review/` 内。"
    ]
    return "\n\n".join(rows)+"\n"

def write_report(d,folder,verify):
    stage = d["milestone"]
    prefix = str(folder.relative_to(OUT))+"/"
    names = ["per_task_results.csv","per_episode_pairing.csv","review/pair_summary.csv","review/long_first100.csv"]
    content = {
        "summary_metrics.json": json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
        "failure_analysis_long.md":"# R08　Long 阶段分析\n\n"+"\n\n".join(long_sections(d))+"\n",
        "RETURN.md":overview(d)
    }
    for fn, body in content.items():
        emit(prefix+fn,body,verify)
    root = OUT/"summary_metrics.json"
    current = read(root) if root.exists() else {}
    if current.get("status")=="COMPLETE" or current.get("milestone",0)>stage:
        assert verify
        return
    for name in names:
        emit(name,(folder/name).read_text(),verify)
    for fn,body in content.items():
        emit(fn,body,verify)
    print("PASS",stage, "SQLite",d["sqlite_checked"],digest(OUT/"RETURN.md"),flush=True)

def main(stage,verify):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    folder=OUT/f"review/interim_ep{stage}"
    if not verify:
        (folder/"review").mkdir(exist_ok=True,parents=True)
    d=compute(stage,folder,verify)
    write_report(d,folder,verify)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["publish","verify"])
    p.add_argument("stage",type=int,choices=[20,30])
    args=p.parse_args()
    main(args.stage,args.mode=="verify")
