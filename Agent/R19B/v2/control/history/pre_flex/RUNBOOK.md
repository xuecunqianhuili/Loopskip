# R19B v2 操作与证据

本轮只做两个域的离线续训、三轮 EMA 合并和干净进程重载。没有闭环成功率结果。所有相对路径以本目录为根，历史底座、统计量、分层索引与缓存通过只读路径复用。

## 状态与恢复

```bash
cd /home/jmguo/code/LooSkip/Agent/R19B/v2
bash reproduce_commands.sh status
```

`RETURN.md` 并列实时进度，`STATUS.json` 的 `domains` 保存各域完整数据。分域目录各有同名回执。时间均为北京时间。首报见 [R13_HANDOFF.md](R13_HANDOFF.md)。

已有总控在运行时只看状态。断连后如需恢复，以下命令由带唯一锁的 B 线总控接续。核查存活的训练、编码进程和现有任务锁，避免直接运行工作进程。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19B/v2
bash reproduce_commands.sh start
```

只读验签在分域目录执行，`robotwin` 可替换为 `robocasa_gr1`。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19B/v2/robotwin
bash reproduce_commands.sh verify
```

崩溃后优先让总控恢复。分域 `bash reproduce_commands.sh repair` 仅用于总控与本域训练均已退出、需要离线恢复的场合。它在独占训练锁下检查状态、优化器、采样位置和有效更新日志，隔离未提交的尾部，再由总控接续可信边界。断点重放仍按全局步数取 LR，已通过的里程碑保持原编号。出现不可恢复的缺档时保留现场，查看分域 `logs/`、`run/*.last.json` 和 `checkpoints/recovery/`。严禁用晚期权重填补早期断点。

## 训练账本

|域|主窗口数|示范|分层|H / E|累计 1、2、3 轮有效步|
|---|---:|---:|---:|---:|---|
|robocasa_gr1|6,020,058|24,000|24|32 / 12|47,032、94,064、141,096|
|robotwin|6,075,103|27,500|100|32 / 24|47,462、94,924、142,386|

- 两域均以 R13B 第 10,850 个有效更新为起点，已消费 1,388,800 个主窗口。每批 128，累计轮数等于有效样本数除以主窗口总数。里程碑按首个达到阈值的完整更新计。校验、探针、失败与未提交重放不另外计数。
- `checks/assets.json`、`checks/switch.json` 和 `checks/switch_action.json` 记录训练依赖、完整切换点和离线动作核验。冻结官方 E，按域延续 LoRA、辅助头、优化器矩、EMA、归一化与随机状态。单次线性升温在第 11,350 步抵达原峰值的 50%，再单次余弦降到原峰值的 10%。参数组依次为 LoRA 和头，曲线参数见 `checks/lr.json`，实际 LR 逐步写入 `logs/updates.jsonl`。
- `plans/schedule.json` 定义层次顺序和阶段覆盖。续训复用已验签的原前缀，层内耗尽再重排。分域状态的 `coverage.strata` 由 `plans/cursors.npy` 当前有效步的行计算。每层 `positions` 为累计抽取数，`passes` 为整次遍历数，`cursor` 为本次遍历内的偏移。整体完整遍历数取各层最小值。重复率等于 1 减唯一窗口数除以累计抽取数。原前缀已覆盖全部示范。
- `checks/gate-*.json` 记录每次恢复的隔离验证。首个有效更新、第 100 个有效更新和三个里程碑见 `STATUS.json` 的 `milestones`。表中主损失、未来损失、三个梯度范数和标签率均为当步读数。有效标签率等于有效未来标签数除以 128。无独立开发集，`checks/probe_*.json` 使用固定训练批，只诊断数值健康。
- `step` 表示活跃训练进程已报告的有效步。`saved_step` 是落盘指针指向的可恢复步。若作业退出而尚有未提交更新，表格回到落盘步数。每 500 步保存完整在线状态和 EMA，常规断点滚动保留最近两个。`checkpoints/epoch_1.json`、`epoch_2.json`、`epoch_3.json` 索引永久保存的两类文件和哈希。`checks/readback_*.json` 给出写入后试读结果。

## 资源与停滞诊断

顶层 `STATUS.json` 的 `active` 给出监督进程、子进程、物理 UUID、启动时间和日志路径。`gpus` 是物理卡快照，`allocation` 给出显存准入门槛、参与调度的卡和下一安全释放点。自北京时间 2026-12-27 15:01 起，八张卡按实时显存共享，取消固定分配与物理卡锁。同卡任务的身份和外部锁仅用于审计。

训练吞吐以样本每秒计，运行中取最多最近 100 步，停顿时保留最近落盘读数。ETA 以当前作业开始有效训练后的均速推算，排队、扩缩容和未来停机均会改变它。首步估计波动大。验收后的吞吐取有效样本数除以正式更新记录的步耗时总和。`last_100_wait_fraction` 包括等待和分时编码，`raw_wait_s` 单列等待输入的时间。显存表取各训练进程 PyTorch 峰值的最大值，整卡占用另见物理卡快照。

卡时按分域 `logs/jobs.jsonl` 的实际监督时长乘卡数，另加活跃作业的已用时长，按作业标识去重。含启动、自检和退出，训练卡分时 VAE 已计在训练卡时内。独立编码分为 `ahead` 与 `text`，细分见 `gpu_hours.by_kind`。 共享时同一物理卡的重叠时段分别计入各作业，卡时之和可能高于实际物理卡使用时长。

阶段切换记录在顶层 `logs/changes.jsonl`。若同域连续 15 分钟没有突破有效步高点或推进导出、重载和审计，`logs/stalls.jsonl` 与回执给出简报。每卡缺口以单卡门槛减去该卡当前可用显存计算，最低为零，可用显存扣除已启动 B 作业尚未达到预计峰值的部分。仅进程重启不会重置停滞计时。

## 导出与验收

总控在本域累计三轮后依次进行合并、重载、最终审计。以下是对应的分域离线命令，供独占维护时复现。正常运行时由总控单次派发。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19B/v2/robotwin
bash reproduce_commands.sh merge
bash reproduce_commands.sh reload
bash reproduce_commands.sh final
```

验收后可在分域目录运行 `bash reproduce_commands.sh load` 单独复核现成权重。两个域的 `load` 均在 CPU 上执行。

取三轮 EMA，在本域原始权重上逐目标物理矩阵合并一次。统一产物为 `weights/F3ep_merged.pt`、`weights/dataset_stats.json` 与 `weights/manifest.json`。核验见 `checks/matrices.json`、`checks/comparison.json`、`checks/merge.json`。重载证据记录输入、固定噪声、数值精度、误差阈值和加载命令。最终 `checks/accept_train.json` 关联离线重载结果、全轨迹更新账本、里程碑与覆盖。每域审计通过且自有作业已退出后单独验收，两域均通过且显存已释放后，总控写入 `control/COMPLETE.json` 并结束。完成标记存在时 `start` 只显示验收记录。

## 运行约束与训练参数证据

- 分域的 `config.json` 是首个有效更新后根据训练实现、在线状态和验签回执生成的实际配方。每域 `plans/lr.npy` 从第 10850 步到终点逐行列出 LoRA 和头的实际调度值，行号加 10850 为全局步。独立重核三次全量窗口排列与末批超额的结果见 `config.json` 中的 `sampler`。三个完整遍历是已核查的计划，实时已消费量以 `STATUS.json` 为准。
- 旧版自动调度已停用。新总控只读持有旧控制器文件锁。重启发现已有训练、解码或编码进程时接续跟踪。B 内部使用总控锁、分域作业锁和仅用于复查显存与启动的短时锁。工作进程继承本域作业锁，兼容原训练入口的环境变量名。每个训练组内物理 UUID 唯一，不同作业可共用设备。
- R13B 训练单进程峰值 GR1 为 7546 MiB，RoboTwin 为 7616 MiB。当前训练准入要求为每卡可用 10100 MiB，至少留出 2484 MiB 余量。本轮首次四卡组按当时的 10240 MiB 门槛启动。每个进程分别限制 PyTorch 分配。每约 10 秒复查，单卡余量低于 640 MiB 或连续三次低于 1750 MiB 才因显存风险请求 B 的对应任务在安全边界退出。OOM 后保留日志，180 秒后重新调度，一小时内优先换卡，原卡须额外有 4096 MiB 空间。
- 独立 VAE 按最近有效训练等待占比、剩余样本和预取进度调度。文本编码按需要顺序补齐，显存充足时继续填充，若视觉编码等待显存且文本缓存足够 480 次更新，则在分片边界暂停文本编码，余量不足 100 次更新时优先补充。详见 `logs/tuning.jsonl`。独立编码复查同一历史探针标签，按批次落盘，训练进程可回到首卡分时编码。
- 扩缩容仅在完整更新落盘、作业退出且复查可用显存后执行。新拓扑以 128 全局批次和原微批 8 分片，在隔离首批重放原逻辑分片，对比随机流、主梯度、辅助 LoRA 梯度、头梯度以及总梯度。记录见 `checks/gate-*.json` 中的 `topology`。未通过校验的拓扑不消费有效样本，优先恢复最近通过的卡数。
- 自动恢复由分域训练锁排他执行，按同一步 SHA-256 和完整状态哈希、提交记录反查索引，只从同一步真实在线断点重建缺失的 EMA。拒绝把后续步回填为缺失里程碑。异常归档在 `checkpoints/recovery/` 和 `cache/recovery/`。原始训练记录与历史冻结资产只读。

在两次独立 VAE 作业中，GR1 的实际设备峰值均为 2126 MiB。RoboTwin 观测峰值为 3268 MiB。总控的 VAE 准入要求分别为 5200 MiB 和 6144 MiB。峰值只对应既有视角、编码微批和精度。A 线图形上下文和其他进程本身不会触发退出。

`bash reproduce_commands.sh check` 只读核对持久进程、实际 UUID 租约、签约源文件和每次恢复的梯度差异。跨作业的首百步与各里程碑前 100 步汇总见 `checks/metrics_*.json`。每次包含 12800 个有效主窗口，统计训练步耗时与包含中断的墙钟时间。训练探针与恢复自检不参与更新计数。

## 巡检与切换证据

每 20 分钟及到达终点时，检查两域有效步、梯度、学习率、采样、预取、工作进程、实际显存、断点和 EMA 校验。见顶层与分域的 `INSPECTION.json` 和 `logs/inspections.jsonl`。双域验收还需终点校验、最后一次巡检和显存释放复查全部通过。共享切换前后的快照与首个有效更新证据见 `control/sharing_start.json` 和 `control/sharing_verified.json`。调度逻辑可在 `source env.sh control` 后运行 `CUDA_VISIBLE_DEVICES="" "$PY" -B src/test_dispatch19.py` 做无设备测试。

## 共享时的 VAE 预取

若独立 VAE 已实测至少八批，距离训练不足 12 个批次，且编码慢于消耗或近期已有缓存未命中，总控可在额外可用显存上分发一次 `fill` 作业。它只处理超前 16 到 32 批范围的未提交偶数批，沿用现有冻结 VAE、原始包、标签与写锁。每次启动复核 R13B 探针，首批再读回核对。现有编码进程会跳过已发布的包。该作业没有训练状态，停止和恢复均不改动采样游标。其卡时单列在 `gpu_hours.by_kind.fill`，并计入独立编码。显存起动门槛在原独立 VAE 的基础上增加 2048 MiB。最近证据保存在分域 `run/fill.json` 和 `checks/R19Bv2-*-fill-*.json`。
