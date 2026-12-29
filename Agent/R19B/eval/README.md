# R19B 全深 F 闭环

[入口](../src/eval19.py) 只接收 robotwin、robocasa_gr1 和 F10850、F3。F3 只认本域第 3 个里程碑的合并、重载和完整断点签名。每个服务进程独立装入一次权重，再捕获本进程的 CUDA Graph。每局核对请求与回放数。门禁保留官方逐字节 Step-0、156 处张量、双进程冷启动和断点恢复，原生 F 与同一 F 的加速路径在空卡上每例交替预热 20 次、计时 100 次。服务不加载官方 E 对照，不从官方测试集选轮次。

## CPU 查验

从 Agent/R19B 执行以下命令。inspect 不提交数据，verify 会把本地核验摘要写入 B 目录。完成短训后，F3 还要复核同一套场景清单和部署条件。

```bash
source ./env.sh control
"$PY" -B eval/test_cpu.py
for b in robocasa_gr1 robotwin; do
    "$PY" -B src/eval19.py inspect "$b" F10850
    "$PY" -B src/eval19.py verify "$b" F10850
    "$PY" -B src/eval19.py inspect "$b" F3
done
```

[测试日志](test_cpu.log) 记录本机模拟环境版本核验、GR1 原协议排除与 1,200 条非图像身份、错误身份拒绝、RoboTwin 10,000 局原布局和缺口拒绝。未执行模型推理或 GPU 仿真。适配器与调度器分别见 [adapter.py](adapter.py) 和 [dispatch.py](dispatch.py)。只有 B 总控持有相应的 UUID 排他锁后才会执行 run，按物理编号传入单卡。每个版本的 run/shard.lock 与 GPU 锁共同覆盖一个新进程分片。总控接续时会重新检查已签门禁与分片前缀，只对缺失局调用策略。

## 证据与恢复

- RoboTwin 只接受 [R13B recovery](../../R13B/robotwin/recovery/RETURN.md) 中隔离指令随机流的签名。旧 283 局保持隔离。inspect 显示 FOLLOW 时，原总控锁、作业或服务仍在，不会接管。若原进程均消失且有合格前缀，先逐条验签，再把原签名的场景和已提交局写入 B 私有计划。单独的 adapter.json 绑定本轮实际执行文件。原签名存在漂移或指令链中断时停止计分。
- GR1 的 [旧回执](../robocasa_gr1/eval/F10850/archive_validation.json) 复算为 622 / 1,200，A 发布的 RGBA32F 协议排除此版。按 [A 的交接](../../R19A/handoff/robocasa_gr1.protocol.json) 验签设备、入口、模拟器、资产、布局和全部 reset 索引。调用其只读入口在 B 的空目录独立复放两次 003-001，每次 96 次原图重绘，成功后才落盘 robocasa_gr1/eval/protocol_lock.json。首帧完整身份在给策略前复核。两版各评全部 1,200 局。未获准的物理卡 2 始终排除。
- 输出位于各域 eval/F10850 或 eval/F3 的 run、checks、plans、logs、results。run/eval_F.json 指向签名，results/签名/C 保存原生逐局证据。每个任务与模式按已提交前缀接续。已提交的正常失败和超时保留。基础设施故障记录在 run/eval.json 与 logs/eval，退出码 75 可由总控重试。身份、渲染或签名不一致保留证据并停止正式计分。只读配对汇总由 [stats19.py](../src/stats19.py) 读取。
