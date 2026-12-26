# GR1 双模型加速闭环

本轮单独授权 GR1 的官方 LoopedWAM-E 和训练终点 F10850 EMA 各一轮。已在运行的 F 先行，E 在 F 的 1,200 局及复验全部完成、控制锁释放后启动。RoboTwin 作业保持原样。顶层训练状态的 DONE 只表示原有 F 流程完成，两模型状态以 [run/pair.json](../run/pair.json) 为准。

使用同一份 24 × 50 桌面任务清单和只写一次的场景记录，环境 seed 0，动作每次规划 seed 42，固定 C、B1、Kv=Ka=4、N=2、H=32、执行 12 步、上限 720 步。两模型独立通过两任务逐位对照、冷启动、进程中断恢复和加速检查，其他卡核对主卡轨迹及原始渲染。正式局走 vla-evaluation-harness 的同步服务和分片、UltraFast 的 CUDA Graph 驱动，原生 starVLA 环境和判定。每张卡最多两个独立 B1 服务，按峰值、可用显存和训练优先级动态准入。所有自检局单列。正式失败与超时保留。

[已签名的配对清单](../checks/pair/52917435f3bcfb43392c04b5b68ea7b2fb2c74d7020c286927a69bb1a04d55bf/plan.json) 包含两条运行签名、权重、统计量和加速版本。F 和 E 的逐局文件分别在 results 下各自签名的 C 目录。两者共用 plans/eval 下协议签名对应的 full 场景目录。监控每 30 秒验证新文件签名、对应场景、控制步数、首帧、噪声、加速调用数和硬件记录。漂移和签名错误须先诊断，不放宽阈值。全量后先复验 E，再复验 F 并要求双向逐局键集合相等。配对报告含 F 独胜 W、E 独胜 L、净胜、双侧精确 McNemar p 值、按任务分层配对重采样的 95% 区间。只能解释为整体后训练差异。

## 监控与验收

在服务器运行下列命令查看状态。仅监控进程意外退出且评测健康时，可用同一入口重接，锁已持有时不会重复启动。它不会重启训练，也不会绕过评测的停止标志。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1
cat run/pair.json
tail -n 10 logs/pair.log
./monitor_pair.sh
```

原有 F 的进度和日志为 run/eval.json 和 logs/super-*.log，E 的进度和日志为 run/baseline.json 和 logs/pair_baseline.log。每服务的独立日志保存在 logs/eval 下。队列控制单元测试见 logs/pair_control_test_v2.log。最终须看到 run/pair.json 为 DONE，checks/pair 下该 F 签名的 verified.json 记录 1,200 对，并与 F 的 paired.json 及 E 的 absolute.json 一致。两个报告的独立复核命令如下。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
source shared/env.sh robocasa_gr1
"$PY" "$OUT/shared/eval/run.py" verify --verify-baseline
"$PY" "$OUT/shared/eval/run.py" verify
```
