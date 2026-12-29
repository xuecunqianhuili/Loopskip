# R13 收尾与 R19 交接

北京时间 2026-12-26 22:36:29。**R13 已退出，自动恢复已关闭，GPU 占用 0 MiB。** 只保留结果、断点、环境与诊断。以此页和两个私有控制器的 PAUSED 回执为准。旧报告内 PID、ETA、启动建议均为历史记录。不要重开 R13 的总控、训练或原评测入口。

## 工作完成度

|工作|已完成|未完成与归属|
|---|---|---|
|R13A 官方 E 适配|两域静态路径接入，32 局工程验收。Twin 历史版通过，GR1 旧 EGL 出现原始像素漂移|工程局不计分，未运行正式矩阵|
|R13B 两域 F|分别通过 G0–G4，正式更新日志各连续 1–10,850 步，终点 EMA 合并、原配统计与加载回执保留|原训练预算已结束，延训归 R19B|
|GR1 F10850，旧渲染|1,200/1,200，622 成功，51.83%|单列历史绝对结果。新渲染下 F10850 需重新评测|
|GR1 官方 E，RGBA32F|264/1,200 已提交，272 个初态已绑定|936 局交给 R19A，含已绑定但未提交的 8 局|
|RoboTwin F10850，修复签名|正式 0/10,000。clean 连跑 5 局，另一遍前 4 局的 471 步、21 次规划一致|第 4 局后已中断，恢复至第 5 局尚未通过。randomized 验收、正式场景与计分尚缺|
|RoboTwin 官方 E|布局 50 任务 × 2 模式 × 100 有效序号|无正式场景或固定子集成绩，交 R19A|

旧 GR1 E 的 106 局和旧 Twin F 的 283 局原地封存。旧 E 在 003-001 出现透明渲染漂移。旧 Twin 在 000-004 同一物理初态生成了不同指令。两者均不能填进新协议，禁止用自检计算成功率。没有同协议全量 E/F 配对结论。

## 停机与资源

两个控制器通过自身 stop 文件退出。北京时间 22:28:03 Twin F 暂停，22:28:05 GR1 E 暂停。已完成的逐局文件按签名原子提交，进行中的工作以最后提交为界。没有删除模型、数据、缓存或场景。R13 仿真和策略进程、私有控制器、两域监控、前缀复核与共享 live13 均已退出。59 个运行锁文件已查无持有者，含 8 个 GPU 锁。保留 9 个停机标记。未查到 R13 的用户 crontab、systemd 定时器、tmux 或 screen 常驻会话。atq 工具不可用。未操作其他用户或 R19 的控制器。

按 NVML 去重统计计算与图形进程，22:28:03 暂停前快照为 **8,775 MiB**，最终为 0，释放 **8.57 GiB**。GPU 1 释放 5,259 MiB，GPU 5 释放 3,516 MiB。此前 22:27:58 和 22:28:00 已因显存压力退让的服务未重复计入。共享作业会改变全卡余量，以下是收尾瞬时读数。

|GPU|释放 MiB|剩余 MiB|
|---|---:|---:|
|0|0|10,321|
|1|5,259|6,079|
|2|0|6,898|
|3|0|9,779|
|4|0|2,797|
|5|3,516|3,790|
|6|0|6,307|
|7|0|3,585|

- 收尾目录 `/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227`。进程、UUID 和逐卡明细在 `/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/before_gpu.json`、`/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/final_gpu.json`。调度与锁记录在 `/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/schedulers.txt`、`/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/released_locks.json`。
- `/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/inventory.json` 记录签名、停机标记、逐任务前缀和未提交键。`/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/SHA256SUMS` 含 6,230 个重要文件的实算摘要，覆盖两域官方 E、统计量、合并权重、全部现存断点、计划和逐局记录。保留原数据及缓存，收尾未重读全部视频。原始报告和状态快照保存在 `/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/before/`、`/home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/paused_original/`。
- 两项当前回执为 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/run/baseline.json` 和 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/run/eval.json`。原始服务日志分别在 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/logs/controller.log` 和 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/logs/controller.log`。

## R19A 接续官方 E

### GR1

R19A 已独立验签 264 条。`/home/jmguo/code/LooSkip/Agent/R19A/gr1_render/verified.json` 的 closed_by_owner 为 true。`/home/jmguo/code/LooSkip/Agent/R19A/gr1_render/partial-F60.jsonl` 的 SHA256 为 `21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a`。`/home/jmguo/code/LooSkip/Agent/R19A/src/recovery19.py` 要求 R13 原控制器保持 PAUSED。`/home/jmguo/code/LooSkip/Agent/R19A/src/tick.py` 已支持这条 E-F60 的缺口接管。按 `/home/jmguo/code/LooSkip/Agent/R19A/results/robocasa_gr1/coverage_live.json` 补齐 936 个缺失键，新增结果写在 R19A。E-F60 表示官方 E 的全深 N=2 推理路径。

保留 seed 0 原生 reset 顺序、动作噪声 42、H32、每次执行最多 12 步、29 维连续控制、每任务 50 局、720 步内任一步成功。复用交接协议文件内的准入设备和 RGBA32F 中间缓冲。已绑定未提交的键为 `000-048, 004-008, 005-006, 006-015, 007-003, 008-009, 017-034, 019-008`，恢复时必须再核对原场景。

- 协议与诊断 `/home/jmguo/code/LooSkip/Agent/R19A/handoff/robocasa_gr1.protocol.json`、`/home/jmguo/code/LooSkip/Agent/R19A/gr1_render/RENDER.md`、`/home/jmguo/code/LooSkip/Agent/R13A/review/render_issue.json`、`/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/review/gr1_scene_003_001.md`、`/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checks/scene_audit/003-001.json`。
- 实现和证据 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/eval/precision.py`、`/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/checks/incident_recovery.json`、`/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/plans/native_reset_keys.json`、`/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/plans/eval/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/manifest.json`。
- 场景库 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/plans/eval/d86f8084ef0447155af1d6c4de96aee2f33513e3fb20604c4484b93c21e30e26/full`。保留逐局 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/results/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/C`。
- 隔离旧 E `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/results/8e3fdb6a0569f3b208e732d245bef348e405e60604922e52aa9c0609bfa64a14/C`。旧 F 汇总 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/results/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/report.json`，逐局 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/results/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/C`。

### RoboTwin 固定子集

`/home/jmguo/code/LooSkip/Agent/R19A/handoff/robotwin.protocol.json` 当前 PENDING。`/home/jmguo/code/LooSkip/Agent/R19A/robotwin/protocol.py` 目前只导入已验签正式前缀，无法自行生成场景。R13 已停且正式库为空，单独运行导入命令不会产生子集。R19B 的独立 F10850 目录也不会回写这个库。

1. 先在 R19A 内固定任务、模式和有效序号清单，记录清单哈希和版本。本轮没有指定子集规模，尚未生成。以 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/plans/eval/4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786/layout.json` 为序号与限步依据。原版清单 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/plans/eval/4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786/manifest.json`，正式场景库 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/plans/eval/fb83105f33ca67e676bb0dc4a45dcece60a2b23f806e531ed0f16d7449537f79/full`。
2. 后续经授权由 R19A 实现独立的无策略场景生成入口或接收同协议的唯一可信场景源，并为新来源单独签名。参照 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/eval_lease/native_twin.py` 的 _candidate、_loop、`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/eval_lease/protocol.py` 的 validate_scene 和 `/home/jmguo/code/LooSkip/Agent/R19A/robotwin/simulator.py`。`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/diag/native_prefix.py` 仅为旧故障的单任务诊断。禁止将它当作正式生成器。
3. 每个任务和模式从 4300000 按原生顺序推进，保留专家可解筛选、拒绝序列与重新建场。描述生成器独享 Random(42)，原生 NumPy 选 unseen，描述池大小仍为 100。即使只取部分序号，也从头重建到目标位置，保持动作噪声 42 独立。冻结实际种子、指令、物理初态、三路 RGB、14 维关节、随机状态和链式摘要。禁止按模型结果选择或更换场景。
4. 对 clean 和 randomized 重过连续与非空前缀恢复，逐项比较。通过后发布不可变清单与前缀头，所有 E/F 路径读取同一版。子集单列，不能作为全量成绩。现有导入器固定读取 R13 的门禁和 full，换源须在 R19A 改接、验签，不得伪造 R13 门禁。

原始证据在 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/checks/eval/4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786`、`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/logs/prefix_audit.log`、`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/review/official_scene_source.json`、`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/review/instruction_drift.md`、`/home/jmguo/code/LooSkip/Agent/R13B/robotwin/review/text_diag/README.md`。旧 283 条位于 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/results/e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422/C`。R19A 接口说明 `/home/jmguo/code/LooSkip/Agent/R19A/robotwin/README.md`。

## R19B 接续训练与 F10850

各域从本域 E 初始化。24 个动作核心注意力投影共享 48 个 FP32 因子，rank 和 alpha 均为 32，共 1,572,864 个 LoRA 参数。训练种子 42，GBS 128，终点各用 1,388,800 个不同窗口。两域 checks/switch.json 已指向下列完整断点，status 为 PASS，effective 为 10,850，cursor 为 1,388,800。原始训练定义在 `/home/jmguo/code/LooSkip/Agent/R13B/shared/review/recipe.md`，训练与导出源码在 `/home/jmguo/code/LooSkip/Agent/R13B/shared/src`。

|域|示范|总窗口|计划有效未来配对|等效 epoch|λ|
|---|---:|---:|---:|---:|---:|
|GR1|24,000|6,020,058|1,322,402|0.230695|0.0064260751|
|Twin|27,500|6,075,103|1,238,230|0.228605|0.0258473293|

使用 update_10850.pt 配合原版 E 恢复在线 LoRA、预测头、EMA、两套 AdamW 状态、调度、每 rank RNG、样本游标与训练签名。保留完整步 100、6,510、10,500、10,850 和 6 个 EMA 里程碑。EMA 文件仅供提取因子，merged 与原统计量用于部署。R13B 固定终点已经完成，延长训练使用 R19B 的独立计划和学习率日程。

R19B 的入口说明见 `/home/jmguo/code/LooSkip/Agent/R19B/RUNBOOK.md`，接续逻辑见 `/home/jmguo/code/LooSkip/Agent/R19B/src/train19.py`、`/home/jmguo/code/LooSkip/Agent/R19B/src/eval19.py`、`/home/jmguo/code/LooSkip/Agent/R19B/eval/dispatch.py`。GR1 在 A 的新渲染协议上做冷启动复核并重评 F10850。Twin 续接修复版协议，旧正式可继承数为零。先与 A 锁定相同场景来源，再进行配对。仅在键与协议全量一致后报告配对结果。

### GR1 资产

- 官方 E `/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E/policy.pt`
- 官方统计 `/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E/dataset_stats.json`
- 在线完整断点 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checkpoints/update_10850.pt`
- EMA `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checkpoints/ema_10850.pt`
- 断点指针 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checkpoints/latest.json`
- 部署权重 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/weights/F10850_merged.pt`
- 部署统计 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/weights/dataset_stats.json`
- 合并回执 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checks/merge.json`
- 训练门禁和断点回读 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/checks`
- 更新日志 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/logs/updates.jsonl`
- 索引 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/plans/index.json`
- 抽样计划 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/plans/schedule.json`
- 抽样位置 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/plans/windows.npy`
- 语言计划 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/plans/text.json`
- 原数据与向量 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/data`
- 帧、语言和视觉缓存 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/cache`
- 数据审计 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/review/gr1_data.md`
- R19B 导入回执 `/home/jmguo/code/LooSkip/Agent/R19B/robocasa_gr1/checks/switch.json`
- R19B 评测目录 `/home/jmguo/code/LooSkip/Agent/R19B/robocasa_gr1/eval/F10850`

合并文件 SHA256 为 `245ba2ef4bd1b342812275d07b57b5f8f5a45737b25c34307bc4989854068bb5`。数据版本为 `ea7ac0b68f87da62f1e726771bba0fe74300802f`。

### RoboTwin 资产

- 官方 E `/home/jmguo/code/LooSkip/Agent/R13A/weights/robotwin50/LoopedWAM-E/policy.pt`
- 官方统计 `/home/jmguo/code/LooSkip/Agent/R13A/weights/robotwin50/LoopedWAM-E/dataset_stats.json`
- 在线完整断点 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checkpoints/update_10850.pt`
- EMA `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checkpoints/ema_10850.pt`
- 断点指针 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checkpoints/latest.json`
- 部署权重 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/weights/F10850_merged.pt`
- 部署统计 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/weights/dataset_stats.json`
- 合并回执 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checks/merge.json`
- 训练门禁和断点回读 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/checks`
- 更新日志 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/logs/updates.jsonl`
- 索引 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/plans/index.json`
- 抽样计划 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/plans/schedule.json`
- 抽样位置 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/plans/windows.npy`
- 语言计划 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/plans/text.json`
- 原数据与向量 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/data`
- 帧、语言和视觉缓存 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/cache`
- 数据审计 `/home/jmguo/code/LooSkip/Agent/R13B/robotwin/review/DATA.md`
- R19B 导入回执 `/home/jmguo/code/LooSkip/Agent/R19B/robotwin/checks/switch.json`
- R19B 评测目录 `/home/jmguo/code/LooSkip/Agent/R19B/robotwin/eval/F10850`

合并文件 SHA256 为 `1521797f4c50b7b375ab9313c824919ab8ffa7d0588acd236ce30af8606a12d5`。数据版本为 `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。

### 共享依赖

- RoboTwin 原示范 `/home/shared/RoboSIM/RoboTwin/robotwin2.0`，clean 和 randomized 的训练分层依据及局限见上述 DATA.md。GR1 数据 `/home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/data/ea7ac0b68f87da62f1e726771bba0fe74300802f`。
- R13A 历史报告 `/home/jmguo/code/LooSkip/Agent/R13A/RETURN.md`，模拟器及版本 `/home/jmguo/code/LooSkip/Agent/R13A/vendor`、`/home/jmguo/code/LooSkip/Agent/R13A/env`、`/home/jmguo/code/LooSkip/Agent/R13A/checks/devices.json`。R13A 环境和原版权重保留只读。
- LoopedWAM `/home/jmguo/code/LooSkip/third_git/LoopedWAM`，代码 51aac2536c4857275a66f0229ad02a1351a5c341，模型 79fd79721b80dead1a38fca88183164d81d02d54。Wan VAE、UMT5 与 tokenizer 位于 `/home/jmguo/code/LooSkip/checkpoints/Wan2.1-T2V-1.3B`。
- 双框架入口 `/home/jmguo/code/LooSkip/Agent/R13B/shared/accel`、`/home/shared/RoboSIM/vla-evaluation-harness`。同域全深部署固定 B1、Kv=Ka=4、N=2。切换模型、硬件或路径重新构图验证。独立多环境共享模型只有历史日志排队模拟，未部署。

## 恢复命令和边界

**本次没有执行以下恢复命令。** 收尾后保留 R13 停机标记和 PID 历史。不要执行 R13B 的 resume both、train 或 live13.py。以下第一组为文件查询，不唤醒服务。

```bash
cat /home/jmguo/code/LooSkip/Agent/R13B/STATUS.json
cat /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32/run/baseline.json
cat /home/jmguo/code/LooSkip/Agent/R13B/robotwin/recovery/run/eval.json
cat /home/jmguo/code/LooSkip/Agent/R19A/handoff/robotwin.protocol.json
/home/jmguo/code/LooSkip/Agent/R19A/reproduce_commands.sh inspect
/home/jmguo/code/LooSkip/Agent/R19B/reproduce_commands.sh status
```

下列两条分别为 R19A 和 R19B 既有队列的恢复命令。仅供后续负责人获得授权后按需单独执行。先查 STATUS 和唯一锁，控制器已在运行时无需重复执行。A 命令可能唤醒整个 A 队列，B 命令可能启动两域训练及评测，均非单一任务命令。R13 不应同时启动。

```bash
/home/jmguo/code/LooSkip/Agent/R19A/reproduce_commands.sh resume
/home/jmguo/code/LooSkip/Agent/R19B/reproduce_commands.sh resume
```

下列命令供后续负责人核查交接。第一条会更新 R19A 的前缀交接文件，依赖已验签场景源。第二条检查 R19B 两域评测入口。第三条按清单只读校验原始资产，涉及大文件。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/robotwin
/home/jmguo/miniconda3/envs/loopskip/bin/python -B protocol.py
/home/jmguo/code/LooSkip/Agent/R19B/reproduce_commands.sh inspect both
sha256sum --check --quiet /home/jmguo/code/LooSkip/Agent/R13B/shared/closeout_20261226_2227/SHA256SUMS
```
