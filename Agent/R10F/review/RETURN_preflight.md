# R10F 进行中 · 预检记录

北京时间 2026 年 12 月 22 日 17 时 05 分，F3 恢复、C5 提取、G0–G2 已通过。八卡 G3 已排队，新增正式更新为 0。最新进度见 [STATUS.json](STATUS.json)。**还没有可发布的 F5 或 C5 分数，暂不作替换决策。**

| 模型 | 来源与步数 | 噪声 42 和 43 |
|---|---|---|
| F3 | R09-F，6,510 | 历史复算完成，待 G4 |
| C3 | R09-C，6,510 | 历史复算完成，待 G4 |
| F5 | F3 追加 4,340 次更新，目标 10,850 | 待训练、合并及全量评测 |
| C5 | R10 第 5 轮 EMA，10,850 | 合并通过，待全量评测 |

最低准入要求为八卡每卡空闲 10,622 MiB。盘点时物理卡 2、3、6 分别约 6.3、6.0、6.3 GiB 可用。主控自动复查，容量允许后先做连续 12 步及进程重建恢复，再重载 F3 进入正式续训。待完成项还包括正式前 12 步核对、F4 和 F5 探针、部署门禁、八组冷启动核验、四组新闭环、独立统计及 B1。

```bash
cd /home/jmguo/code/LooSkip/Agent/R10F
./reproduce_commands.sh inspect
./reproduce_commands.sh resume
```

[预检修复记录](review/start.md) · [任务签名](plans/locked.sha256) · [评测协议](review/eval.md) · [统计口径](review/statistics.md) · [G0](checks/G0.json) · [G1](checks/G1.json) · [G2](checks/G2.json)
