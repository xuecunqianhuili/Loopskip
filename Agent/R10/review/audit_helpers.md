# 现场复核与监控

每个训练阶段持有私有的 runtime/train.lock。评测控制器持有独立的 runtime/eval.lock，实际子进程继承锁。总监控持有 runtime/run.lock，持续检查每个已启动阶段的锁、进程退出码、状态和验收文件，约每 19 分 40 秒或在阶段改变时原子发布 STATUS.json 并追加 logs/monitor.jsonl。补充守候进程每 65 秒只读检查主监控的锁，若主监控因系统查询超时等意外退出，两次检查后仅调用 resume。门禁失败或应用错误需诊断，不能据此绕过。独立评测控制器对基础设施故障最多只重算未原子提交的原波，所有进程日志保留。

```bash
cd /home/jmguo/code/LooSkip/Agent/R10
source env.sh
nohup setsid --wait "$TRAIN" src/sentry10.py </dev/null >>logs/sentry.log 2>&1 &
"$TRAIN" src/engineering10.py --live
```

运行中只有 --live 写入 checks/training_audit_live.json。完整工程复核、成表和独立验收由总监控在计分记录全部就位后执行。训练吞吐取近 200 次更新，阶段 ETA 只推算当前训练段或当前评测组，不包含后续其他阶段。每一条闭环记录的时延见独立统计说明。
