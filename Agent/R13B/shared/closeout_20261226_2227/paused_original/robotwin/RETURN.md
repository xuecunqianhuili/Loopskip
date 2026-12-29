# RoboTwin 2.0 · R13B · BLOCKED

北京时间 2026-12-26T22:28:28+08:00。正式更新 10,850 / 10,850。G0 PASS，G1 PASS，G2 PASS，G3 PASS，G4 PASS。

控制、解码及准备进程见 STATUS.json 和 run/*.pid。调度器最近 PID 为 3038955。

当前阻塞为 PAUSED。查看 logs/super*.log 与 run/job.json。

## 数据、计划与来源

训练集 revision `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。clean 与 randomized 合用一套权重。发布数据未逐条标注模式，按每任务前 50 条、后 500 条推断分层，已逐层抽查。[时序、布局、许可与样本](review/DATA.md)。

共 6,075,103 个主窗口，其中 5,415,103 个有同轨 t+24 目标。计划抽取 1,388,800 个位置，覆盖 27,500 条轨迹，重复率 0.0000%，等效 0.228605 次遍历。计划标签有效 1,238,230 个，RMS 固定 12,800 对。实际抽样以更新游标为准。

固定 H32、执行 24 步、连续动作 14 维。按实际指令去重 494,177 条。每个任务共用本域 E、LoRA、辅助头及统计量。数据索引、训练计划、语言计划分别为 plans/index.json、plans/schedule.json、plans/text.json。

基座来自 R13A/weights/robotwin50/LoopedWAM-E。已与官方清单及指定值吻合。

```text
07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e  robotwin50/LoopedWAM-E/policy.pt
7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095  robotwin50/LoopedWAM-E/dataset_stats.json
```

24 处共享注意力投影共 1,572,864 个 LoRA 参数。辅助头 657,664 个参数。详见 [训练定义](../shared/review/recipe.md)。

## 证据

原始核验记录在 logs/inspect.log、checks/cpu.json、checks/g0_data.json 和 checks/G*.json。[实际 CPU 诊断](review/cpu.md) 写入 checks/native_cpu.json，不替代 GPU 门禁。只引用已存在的回执。

G2 已落盘，aux_lora_norm=0.003708548068153078，aux_head_norm=0.4424731270786115，frozen_unchanged=True。

G3 已落盘，relative_L2=0.0，rank_counts=[0, 52]。

G4 已落盘，steps=12，pids=[[2573352, 2573353], [2583296, 2583297], [2590288, 2590289]]，counted=0。

calibration 已落盘，lambda=0.025847329261026755。

merge 已落盘，step=10850，sha256=1521797f4c50b7b375ab9313c824919ab8ffa7d0588acd236ce30af8606a12d5，stats_sha256=7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095。

第 1 步验证回执见 checks/update_00001.json。主损失 0.00120764，未来项 0.998412，辅助梯度 0.00127902，LoRA 增量 0.000215521，有效标签 92.19%，4.44 样本/秒。

第 100 步验证回执见 checks/update_00100.json。主损失 0.00179016，未来项 0.920671，辅助梯度 0.00107504，LoRA 增量 0.0157969，有效标签 92.19%，5.03 样本/秒。

第 10,850 步验证回执见 checks/update_10850.json。主损失 0.000450454，未来项 0.540706，辅助梯度 0.145156，LoRA 增量 0.00140198，有效标签 89.06%，8.90 样本/秒。

已用 1,388,800 个位置，当前进程平均每秒 8.90 个样本，按当前速度的训练预计终点为 2026-12-26T18:57:38+08:00，不含后续排队和评测。签名断点见 checkpoints/latest.json 和 previous.json。逐步证据见 logs/updates.jsonl，独立探针见 checks/probe_*.json。

## 实际覆盖与时间

按第 10,850 步的逐批记录复核，已访问 1,388,800 个位置、27,500 条轨迹，未来标签有效 1,238,230 个，重复率 0.0000%，等效遍历 0.228605 次。

正式进程启动前 2.505 小时，含准备、验收与等待。正式占卡 44.108 小时，计 88.215 GPU 小时。跨进程等待 778.6 秒。正式墙钟吞吐 8.704 个样本/秒，最近最多 100 步的更新吞吐 8.846 个样本/秒。各阶段进程时长及含编码的数据等待见 [时间与覆盖核算](review/account.json)。

训练进程保持双卡、每卡微批 8、累积 8 次。可选 VAE 提前编码使用独立 GPU 进程。先复核门禁批和正式首批哈希，证据在 checks/ahead-*.json。按需重启该可选进程可从 R13B 顶层执行 `bash shared/src/ahead.sh robotwin`。

尚无本域终点全量闭环分数。R13A 没有本协议完整的官方 E 基线。自检不可计分。

## 命令

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robotwin
./reproduce_commands.sh inspect
./reproduce_commands.sh prepare
./reproduce_commands.sh train
./reproduce_commands.sh resume
./reproduce_commands.sh merge
./reproduce_commands.sh eval
./reproduce_commands.sh verify
```

以上为独立入口。当前任务一键续接用 resume。合并及评测要求正式终点签名。仅经单独选择才执行官方基线命令 `./reproduce_commands.sh baseline`。
