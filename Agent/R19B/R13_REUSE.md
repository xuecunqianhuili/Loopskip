# R19B 首报 · 北京时间 2026-12-26 22:04

|域|R13B 实测|累计 1 / 2 / 3 epoch 有效步|本轮余量|短训正式闭环|新增终点|
|---|---|---|---|---|---|
|robocasa_gr1|10,850 步，1,388,800 / 6,020,058，24,000 条轨迹，0 重复|47,032 / 94,064 / 141,096|130,246 步|旧协议已完成 622 / 1,200，51.83%，无 F 服务。新协议若不兼容须重评全部 1,200|1,200 局|
|robotwin|10,850 步，1,388,800 / 6,075,103，27,500 条轨迹，0 重复|47,462 / 94,924 / 142,386|131,536 步|新签名 45296157… 尚在 GATES，0 / 10,000。PID 2961506，父进程 2961485，监控 2961492。只读跟踪|10,000 局|

## 已验签和保留

- [GR1 切换签名](robocasa_gr1/checks/switch.json) 与 [RoboTwin 切换签名](robotwin/checks/switch.json) 保存源文件哈希、设备拓扑、EMA、头、AdamW 矩、双 rank 的四类随机状态摘要、末批实测与优化器组。两域分别以各自的 `../R13B/<domain>/checkpoints/update_10850.pt` 起步，SHA256 前缀分别为 84d06bbe、045ac138。前一完整步为 10,500。已检查 `latest.json`、`previous.json`、`ema_10850.pt` 及对应 .ok，逐步读完两份各 10,850 行的 logs/updates.jsonl。未改动旧目录。
- [R13A](../R13A/RETURN.md)、[R13B](../R13B/RETURN.md)、[训练与数据](../R13B/shared/review/recipe.md)、[GR1](../R13B/robocasa_gr1/RETURN.md)、[RoboTwin](../R13B/robotwin/RETURN.md)。各域 plans/index.json、schedule.json、windows.npy、anchors.npy、rms.npy、checks/G0–G4.json、scale.json、calibration.json 和原标签签名均已核验。只读复用共享原始 E、统计、Wan 文件和域内单帧 VAE、原生 RGB、T5 缓存。GR1 有效标签 1,322,402，λ=0.0064260750575403916。RoboTwin 有效标签 1,238,230，λ=0.025847329261026755。RoboTwin 模式按 R13 的每任务前 50 条与后 500 条推断。原语言缓存 494,177 条，另需补编 426,855 条。
- 对照 `../R13B/<domain>/weights/F10850_merged.pt`，按在线快照的 EMA 重算 24 个共享 Q/K/V/O 合并矩阵，验证 FP32、独立 FP64 收缩、别名及冻结键。GR1 权重摘要 245ba2ef…，RoboTwin 1521797f…，均只用于部署。K=4、N=2、H=32，执行 12 / 24 步。部署复核见各域 checks/merge.json 和 checks/comparison.json。
- [GR1 正式报告](../R13B/robocasa_gr1/results/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/report.json) 重算 1200 局摘要 100a3030beacb47c27b51d759991ef033f4d5fa599dd76c008633c46c6bf3e22。A 的 GR1 协议尚未 READY。保留历史值，等待冷启动协议验证。
- [RoboTwin 指令漂移](../R13B/robotwin/review/instruction_drift.md)、[新门禁](../R13B/robotwin/recovery/RETURN.md)、[控制器](../R13B/robotwin/recovery/run/eval.json)、[监控](../R13B/robotwin/recovery/STATUS.json)。原 283 局隔离，交接快照中的 114 局不累计。复核新协议固定 Random(42)、原生 unseen、专家候选顺序及拒绝链、B1 图回放。新门禁主卡 7、渲染 2，仍由原总控调度。A 的 RoboTwin 协议此时为 PENDING。
- [GR1 LR](robocasa_gr1/checks/lr.json) 和 [RoboTwin LR](robotwin/checks/lr.json) 已按日志及 AdamW 实际参数组锁定。由 5e-6、3e-5 开始，500 次有效更新升至 2.5e-5、1.5e-4，再单次余弦至 5e-6、3e-5。无独立开发集。固定使用累计 3 epoch EMA，各域 1、2、3 epoch 均永久保留完整断点和 EMA。

## 已启动工作与资源

首次进程检查时 8 张 A800 均有其他计算进程。22:03:48 的 [采样](logs/resources.jsonl) 包含所有物理编号、UUID、进程、显存和预约，R13B 使用 1、5、6，卡 2、7 另有恢复门禁绑定。未发现活动 VAE ahead 进程，R14C 预约已过期。nvidia-smi 的整卡利用率 0 与 pmon 不符，不能按 0 判断空闲。B 暂占 0 卡，未借卡。优先 0–5。已启动 CPU 双域验签、语言缓存检查、计划接续及断连监控 PID 1881230。GPU 自检、有效续训、合并和新计分均未计入本次首报。后续见 [STATUS](STATUS.json) 与 [回执](RETURN.md)。

## 首报后的协议变化与首批验收

22:04 后读到 A 的 [GR1 正式协议](../R19A/handoff/robocasa_gr1.protocol.json)，版本 robocasa_gr1-r13b-egl-msaa4-rgba32f-v1，SHA256 为 30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658。A 明确排除旧 RGBA8 成绩。已验签全部 1,200 个非图像初态，抽查时已发布的 232 个新首帧与旧记录送策略 RGB 均不同。B 须先通过本地双冷启动，再完整重评 F10850 1,200 局。见 [历史证据](robocasa_gr1/review/evaluation.md)。该补评独立于长训版的 11,200 局。

两域均已原样复原 R13B 10,850 个全局批次。首个新批次为零基 10,850，位置 1,388,800–1,388,927。GR1 有效配对 119 个，RoboTwin 110 个。全局计划在每个长度 M 的区间恰好遍历所有窗口一次，末批分别超出三轮 114 和 99 个位置。R13B 旧 T5 缓存全量验签，两个 CPU 解码器各完成 48 个新批次及原校准探针预取。两域均用首批两个真实样本在 CPU 隔离恢复，LoRA 和辅助头实际更新，冻结底座未变。累计训练步数仍以正式日志为准。故障注入已检查最新文件损坏、指针缺失、EMA 重建和永久里程碑保留，详见 [复跑与恢复说明](RUNBOOK.md)。
