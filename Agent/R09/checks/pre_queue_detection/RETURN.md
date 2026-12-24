# R09 未来视觉监督与 8/8 固定策略

**实验未完成，尚无可宣告的收益。** 当前阶段 `BLOCKED`，截至 2026-12-21T12:18:08.079795+00:00 已提交 0/12,000 局。已完成的两组训练为 无，通过的完整门禁为 G0, G2。已归档整组评测为 无。

|动作噪声|B0 成功和 Long|C 成功和 Long|F 成功和 Long|F−C W/L/p|F−B0 W/L/p|距 1950 及 1970|
|---|---|---|---|---|---|---|
|42|待复核|待复核|待复核|待配对|待配对|待计算|
|43|待复核|待复核|待复核|待配对|待配对|待计算|

训练卡时和独占 B1 以对应阶段实测为准。当前进度、资源和异常见 [STATUS.json](STATUS.json) 与 [阶段记录](logs/stages.jsonl)。执行受阻，已保存证据。RuntimeError('GRADIENT_GATES exited 1 see /home/jmguo/code/LooSkip/Agent/R09/logs/GRADIENT_GATES_1797855423353073305.log')

## 已核验

指定 B0 的 SHA256 为 `797f0e87fbd7ee99c988de8484c957b1c3ff4d7384d5416e0ce164ebf4142bce`。实查原生 8/8、N=5、四轮共享核心和 338 处动作张量别名。C 与 F 共用一份初始快照、固定样本及独立噪声计划，只有 F 允许辅助损失回传至策略。每组指定 6,510 步，训练端按全局有效数量规约，部署仅加载最终合并权重。

277,713 个主窗口全部保留，其中 264,017 个有真实 t+8 目标，另有 11,984 个动作填充窗口和 1,712 个无后续画面的完整动作窗口。数据核验、缓存、训练及评测协议详见 [数据审计](review/data_audit.md)、[模型审计](review/architecture.md)、[评测审计](review/eval_audit.md) 和 [统计说明](review/statistics.md)。CPU 自测不计入正式门禁或闭环局数。

R08 历史 B4 前向包含不同控制步的异步请求，R09 固定每波四槽同步，故六组全部重测。历史分数只作复现诊断，主检验是 seed42 的配对 F−C。两次推理噪声分开汇报。

## 剩余工作与恢复

按 G0–G4、C、F、FP32 合并验证、六组闭环、B1、独立复算依次执行。资源忙时每 20 分钟复查，实测吞吐后再估算用时。详见 [命令记录](logs/commands.jsonl) 与 [门禁进度](checks/final_validation.json)。当前仍未核实的阶段不得视为通过。

```bash
cd /home/jmguo/code/LooSkip/Agent/R09
bash reproduce_commands.sh inspect
# 调度进程意外退出后恢复，运行锁防止重复启动
bash reproduce_commands.sh resume
```
