# RoboCasa-GR1 tabletop · R13B · DONE

北京时间 2026-12-26T22:28:02+08:00。正式更新 10,850 / 10,850。G0 PASS，G1 PASS，G2 PASS，G3 PASS，G4 PASS。

控制、解码及准备进程见 STATUS.json 和 run/*.pid。调度器最近 PID 为 1984256。

已验签 48,120 个文件，42,023,804,165 / 42,023,804,165 字节。逐条审计 24,000 条。下载速度受服务端限流影响。

## 数据、计划与来源

训练集 revision `ea7ac0b68f87da62f1e726771bba0fe74300802f`。单目视野排除上下黑边。源数据部分 train 字段仅列 100 条，按 LoopedWAM 准备器及 1,000 条示范清单取每任务全部轨迹。[时序、布局、许可与样本](review/gr1_data.md)。

共 6,020,058 个主窗口，其中 5,732,058 个有同轨 t+12 目标。计划抽取 1,388,800 个位置，覆盖 24,000 条轨迹，重复率 0.0000%，等效 0.230695 次遍历。计划标签有效 1,322,402 个，RMS 固定 3,072 对。实际抽样以更新游标为准。

固定 H32、执行 12 步、连续动作 29 维。按实际指令去重 186 条。每个任务共用本域 E、LoRA、辅助头及统计量。数据索引、训练计划、语言计划分别为 plans/index.json、plans/schedule.json、plans/text.json。

基座来自 R13A/weights/robocasa_gr1/LoopedWAM-E。已与官方清单及指定值吻合。

```text
1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932  robocasa_gr1/LoopedWAM-E/policy.pt
4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544  robocasa_gr1/LoopedWAM-E/dataset_stats.json
```

24 处共享注意力投影共 1,572,864 个 LoRA 参数。辅助头 395,008 个参数。详见 [训练定义](../shared/review/recipe.md)。

## 证据

原始核验记录在 logs/inspect.log、checks/cpu.json、checks/g0_data.json 和 checks/G*.json。[实际 CPU 诊断](review/cpu.md) 写入 checks/native_cpu.json，不替代 GPU 门禁。只引用已存在的回执。

G2 已落盘，aux_lora_norm=0.00976003770868507，aux_head_norm=0.8098043279043561，frozen_unchanged=True。

G3 已落盘，relative_L2=0.0，rank_counts=[0, 56]。

G4 已落盘，steps=12，pids=[[2553595, 2553596], [2560187, 2560188], [2563994, 2563996]]，counted=0。

calibration 已落盘，lambda=0.0064260750575403916。

merge 已落盘，step=10850，sha256=245ba2ef4bd1b342812275d07b57b5f8f5a45737b25c34307bc4989854068bb5，stats_sha256=4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544。

第 1 步验证回执见 checks/update_00001.json。主损失 0.00130253，未来项 1.07604，辅助梯度 0.003733，LoRA 增量 0.000193423，有效标签 92.97%，5.10 样本/秒。

第 100 步验证回执见 checks/update_00100.json。主损失 0.00100359，未来项 0.947，辅助梯度 0.00194544，LoRA 增量 0.00603455，有效标签 93.75%，6.25 样本/秒。

第 10,850 步验证回执见 checks/update_10850.json。主损失 0.0010359，未来项 0.508858，辅助梯度 0.350259，LoRA 增量 0.00122793，有效标签 98.44%，13.81 样本/秒。

已用 1,388,800 个位置，当前进程平均每秒 13.81 个样本，按当前速度的训练预计终点为 2026-12-26T02:49:10+08:00，不含后续排队和评测。签名断点见 checkpoints/latest.json 和 previous.json。逐步证据见 logs/updates.jsonl，独立探针见 checks/probe_*.json。

## 实际覆盖与时间

按第 10,850 步的逐批记录复核，已访问 1,388,800 个位置、24,000 条轨迹，未来标签有效 1,322,402 个，重复率 0.0000%，等效遍历 0.230695 次。

正式进程启动前 2.239 小时，含准备、验收与等待。正式占卡 28.417 小时，计 56.834 GPU 小时。跨进程等待 110.6 秒。正式墙钟吞吐 13.561 个样本/秒，最近最多 100 步的更新吞吐 13.943 个样本/秒。各阶段进程时长及含编码的数据等待见 [时间与覆盖核算](review/account.json)。

训练进程保持双卡、每卡微批 8、累积 8 次。可选 VAE 提前编码使用独立 GPU 进程。先复核门禁批和正式首批哈希，证据在 checks/ahead-*.json。按需重启该可选进程可从 R13B 顶层执行 `bash shared/src/ahead.sh robocasa_gr1`。

正式结果和逐局原始记录目录见 /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/results/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/report.json。未将整体后训练变化单独归因为辅助项。

## 命令

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1
./reproduce_commands.sh inspect
./reproduce_commands.sh prepare
./reproduce_commands.sh train
./reproduce_commands.sh resume
./reproduce_commands.sh merge
./reproduce_commands.sh eval
./reproduce_commands.sh verify
```

以上为独立入口。当前任务一键续接用 resume。合并及评测要求正式终点签名。仅经单独选择才执行官方基线命令 `./reproduce_commands.sh baseline`。
