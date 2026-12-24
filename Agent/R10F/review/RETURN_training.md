# R10F 进行中 · 训练启动记录

北京时间 2026 年 12 月 22 日 18 时 27 分，F3 恢复、C5 提取和 G0–G3 已通过，八卡正式续训已启动。18 时 30 分，独立脚本确认正式前 12 步共 96 份逐 rank 记录与恢复门禁逐位一致。最新进度见 [STATUS.json](STATUS.json)。**还没有可发布的 F5 或 C5 分数，暂不作替换决策。**

| 模型 | 来源与步数 | 噪声 42 和 43 |
|---|---|---|
| F3 | R09-F，6,510 | 历史复算完成，待 G4 |
| C3 | R09-C，6,510 | 历史复算完成，待 G4 |
| F5 | F3 追加 4,340 次更新，目标 10,850 | 训练中，待合并及全量评测 |
| C5 | R10 第 5 轮 EMA，10,850 | 合并通过，待全量评测 |

本轮八卡训练固定每卡 16、无累积，全局批量 128，沿用 R09-F 末次实际学习率。自第 6,511 步开始，仅续训原 F 的 LoRA 和预测头。剩余工作包括 F4 和 F5 探针、部署门禁、八组冷启动核验、四组新闭环、独立统计及 B1。

```bash
cd /home/jmguo/code/LooSkip/Agent/R10F
./reproduce_commands.sh inspect
./reproduce_commands.sh resume
```

[预检修复记录](review/start.md) · [任务签名](plans/locked.sha256) · [评测协议](review/eval.md) · [统计口径](review/statistics.md) · [G0](checks/G0.json) · [G1](checks/G1.json) · [G2](checks/G2.json)
