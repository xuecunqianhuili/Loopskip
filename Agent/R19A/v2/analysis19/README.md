# v2 两域配对分析

`stats19.summarize(domain, cases, out)` 接收上游按协议验签的四路逐局结果。路径键为 `F60`、`U36`、`P42`、`BS2-42`。每行包含 `id`、`task`、`mode`、`pairing_key` 和布尔型 `success`。上游生成的配对键绑定场景、初态、指令及观测。逐路拒绝重复 ID 或配对键。四路身份未完全匹配时，仅输出 coverage.json 与 coverage.md，列出覆盖和缺口。通过后生成 paired.jsonl、summary.md 和 summary.json，记录逐局配对表及 Markdown 的 SHA256。

| 域 | 每路局数 | 闭环区间的抽样方法 | 计时区间的抽样方法 |
|---|---:|---|---|
| RoboTwin-Dev200 | 200 | 每轮有放回抽 50 个任务。每个任务保留 clean 与 randomized 各两局、全部四路。总体与分模式共用同一轮任务索引。 | 每任务保留两种模式各一组四路输入，同步重抽任务。 |
| RoboCasa-GR1 | 1,200 | 固定 24 个任务，每个任务内有放回抽取 50 个配对初态，共用四路。Close、Novel 及四个 Novel 来源分组另列。 | 固定任务，每任务内重抽五个配对输入。 |

使用 NumPy default_rng，种子 42，重抽 20,000 次，取 2.5% 和 97.5% 分位。任务名按字典序排列，任务内闭环记录按 ID 排列，计时输入按 inputs.json 的顺序排列。Dev200 描述研发子集，不能代表官方完整基准或证明独立泛化。仅含一个任务的单元格未另计算任务重抽区间。

主比较为 BS2-42 减 P42。另与 U36、F60 配对。W 为仅 BS2-42 成功，L 为仅参照成功。净局数为 W − L，百分点差为 100 × (W − L) / n。双侧精确 McNemar 使用 W + L 个分歧局，零分歧时 p = 1。该检验未调整任务内相关及多重比较，差异不显著无法证明等效。两步深度和块分配同时变化，结论无法单独归因给互补约束。

`stats19.timing(domain, groups, out)` 要求 out/inputs.json 已按组顺序记录身份和分层信息，并检查实际分母。每组含四个路径键，每路含 total_ms 和 modules_ms。结果写入 timing.md、timing.json、timing_groups.jsonl。总时间与模块均给出均值、p50、p95 和均值的 95% 区间。comparisons 为 BS2-42 对三条参照，relative_to_F60 为每路对 F60。加速比为参照均值除以目标路径均值，每次使用同一组重抽输入计算分子和分母。

从 v2 目录执行 CPU 回归检查。脚本只在临时目录生成合成样本输出，保留 synthetic_checks.json 和代码签名。

```bash
( cd latency && source test_env.sh && "$PY" -Bu ../analysis19/test_stats19.py )
```
