# R19B v2 离线续训首报

首批资源快照 2026-12-26T22:49:29+08:00。R13B/RETURN.md 和两个域的 STATUS.json 已标记收尾，现场无 R13 训练、编码或锁。R13A/RETURN.md 的接入历史只用于核实底座。旧 B 总控和预取已退出，v1 有效增量为零，旧自动跟进已停用。见 control/retired.json。

|域|已更新|已消费 / 窗口|累计轮数|1、2、3 轮累计步|余更新|余主窗口（整批）|
|---|---:|---:|---:|---|---:|---:|
|robocasa_gr1|10,850|1,388,800 / 6,020,058|0.2306955|47032 / 94064 / 141096|130,246|16,671,488|
|robotwin|10,850|1,388,800 / 6,075,103|0.2286052|47462 / 94924 / 142386|131,536|16,836,608|

GBS 128。两域切换点 LoRA 与头的 LR 分别为 5e-6 和 3e-5，首批为 5.04e-6 和 3.024e-5。仅在 10850 之后过渡一次，11350 达到 2.5e-5 和 1.5e-4，随后单次余弦回到切换值。每 500 步保存并滚动保留近两个常规完整断点与 EMA，三个里程碑永久保留。无独立开发集，固定训练探针仅用于数值检查。

## robocasa_gr1

- 完整在线断点 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checkpoints/update_10850.pt`，SHA-256 `84d06bbeb16bfe0ef21ea27c67bc2e73df4a33fd10f6204f582c9e6960bb79db`。前一可信步 10500。权重和优化器均从在线断点恢复。
- 数据版本 `ea7ac0b68f87da62f1e726771bba0fe74300802f`，H/E 为 32/12。前缀实际覆盖 24,000 条轨迹、1,388,800 个唯一窗口，重复率 0.000%。下一批起点为零基 1,388,800。24 个分层游标按 plans/schedule.json 的 stratum_order 排列，逐层值见 [assets.json](robocasa_gr1/checks/assets.json) 的 cursor.cursor。
- 原底座 `/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E/policy.pt`，SHA-256 `1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932`。同目录统计量、VAE、索引、标签、代码和日志签名见 assets.json 与 checks/switch.json。离线动作核对见 [switch_action.json](robocasa_gr1/checks/switch_action.json)。
- 预取 PID 2648211。单卡启动最低预留 11000 MiB，含分时 VAE，旧双卡微批 8 的实测整卡进程峰值 7546 MiB。

## robotwin

- 完整在线断点 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checkpoints/update_10850.pt`，SHA-256 `045ac138306352ebce853d913cadb598119fd570d57537794b9fca4c7797a050`。前一可信步 10500。权重和优化器均从在线断点恢复。
- 数据版本 `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`，H/E 为 32/24。前缀实际覆盖 27,500 条轨迹、1,388,800 个唯一窗口，重复率 0.000%。下一批起点为零基 1,388,800。100 个分层游标按 plans/schedule.json 的 stratum_order 排列，逐层值见 [assets.json](robotwin/checks/assets.json) 的 cursor.cursor。
- 原底座 `/home/jmguo/code/LooSkip/Agent/R13A/weights/robotwin50/LoopedWAM-E/policy.pt`，SHA-256 `07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e`。同目录统计量、VAE、索引、标签、代码和日志签名见 assets.json 与 checks/switch.json。离线动作核对见 [switch_action.json](robotwin/checks/switch_action.json)。
- 预取 PID 2648214。单卡启动最低预留 11000 MiB，含分时 VAE，旧双卡微批 8 的实测整卡进程峰值 7616 MiB。

## 首批调度

先启动 GR1 双卡恢复自检，PID 2781743，卡 1、2，VAE 在首卡分时运行。同步在卡 3 启动 RoboTwin 新增指令编码，PID 2781745，常驻模式需求 14500 MiB。首批签名就绪后启动 RoboTwin 训练。启动记录见 logs/launch.log。后续实时进度见 STATUS.json，启动不计有效更新。

|物理卡|UUID|余 MiB|当时计算 PID|共同锁持有 PID|
|---|---|---:|---|---|
|0|GPU-cc79857a-b9e4-9e4b-35ea-0dede4482b7c|16794|14422, 2869734, 3212341|—|
|1|GPU-b52291c1-4c9f-6409-5d80-880108141b1e|16111|2869735, 2742877, 397178|—|
|2|GPU-e846c8a6-3b0e-d274-498f-784b1717edce|27610|2869736, 3764730|—|
|3|GPU-07690882-4a11-05d3-1d37-985ed2ea27a8|21139|2869737, 250931, 2573495|—|
|4|GPU-4d2d1cdb-a9d9-d437-1711-670c48251819|13604|1302139, 2869738, 397179|—|
|5|GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2|18692|2869739, 3240684, 2372624|—|
|6|GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a|14180|2869740, 3581255, 2496294, 2665308|2489066|
|7|GPU-e2e9722b-7c3f-aabb-ea4c-8ef77f1ad405|10817|581153, 2869741, 1573159, 2555056|2545449|

卡 0 有 A 进程的图形上下文，卡 6、7 已由 A 持锁。进程树和各进程分配见 control/initial.json 与 control/occupants.txt。本轮只做离线续训、合并和重载，无闭环成功率结果。

## 资源规则更新

以上快照保留交接时的历史状态。北京时间 2026-12-27 15:01 起八卡均开放共享，已取消跨作业 GPU 独占和固定分配。当前配置和巡检入口见 [RUNBOOK.md](RUNBOOK.md)。
