# R13B 加速评测接入记录

原有两个后台进程均运行 `super13.py resume`。训练、合并、自动触发和验签续接命令保持原样。第 10,850 步 EMA 合并和部署对照通过后，各域独立启动 `shared/eval/run.py eval`。更新后的同名入口要求通过加速验收，禁止回退到原速全量。原版 E 全量基线也受此约束，仍需单独授权。

## 实际运行的组件

- [vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) 固定在本机 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。按原文件散列加载 `PredictModelServer.predict` 和会话，进程内同步分发单请求。按 AST 签名提取原版 `_shard_work_items` 和常量，以整任务和模式为分片单位，保持每个任务的原生种子流。实际加载记录见 [harness 锁](harness/harness.lock.json)。共享模拟器、原有环境均只读。
- [UltraFast 的 A800 图运行模块](https://github.com/ultrafast-embodied/ultrafast-embodied/blob/582229304b28c576f6187780c3dbcff95a3f6b34/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py) 锁定 `582229304b28c576f6187780c3dbcff95a3f6b34`。导入原文件的 Rank，子类仅为单 GPU 创建流、图池、运行库句柄与控制状态。使用原生 capture、launch、release 接口，指定显式流及 width=None。许可见 [LICENSE](vendor/ultrafast/LICENSE) 与 [NOTICE](NOTICE)。
- [LoopedWAM 适配](../eval/fastpath.py) 在图内执行原模型的一次视觉预填充和两次动作速度计算，30 个视觉槽、60 次动作块调用。每次覆盖全部图输入，保留原生 VAE、T5、seed 42 CPU 采样、反归一化和控制器。全程 B1，关闭动态合批、投机推理、量化和跨请求视觉 K/V 复用。GR1 仍为 29 维、执行 12 步，RoboTwin 仍为 14 维、执行 24 步。
- [评测调度](../eval/run.py) 每域 16 个逻辑 worker，八张卡共享，先铺不同物理卡。通过门禁后才允许每卡最多两个独立服务，各有私有模拟器、模型与固定 B1 槽。第二个服务要求前一服务连续两次有进程组显存记录，且能容纳两个服务的预计峰值和余量。跨域锁、训练优先、R14C 避让和 GR1 漂移卡排除继续生效。
- 显存准入取历史容量、实测峰值乘 1.12、模型与渲染预算三者最大值，再加 4 GiB 与同卡已有服务的预计增长。单服务策略侧 PyTorch 预算为 Step-0 13 GiB，冷启动与正式执行 9 GiB。另留 GR1 3 GiB 或 RoboTwin 7 GiB 渲染预算。每卡余量低于 3 GiB 时释放本评测服务，预计余量不足时先释放最新服务。外部进程或原生渲染器突然增加显存仍有风险。

## 全量放行条件

1. [评测签名](../eval/protocol.py) 绑定模型、统计量、原生协议、两个框架的版本与代码散列、评测代码、任务和逻辑分片。旧签名不直接续接新评测。
2. 每张候选卡用两个任务做原生 Step-0，与图执行后读取的 156 个张量、完整动作及实发前缀核对。主卡另做独立冷启动两遍和中断续评。其他卡必须对齐主卡记录。漂移阻断该域。
3. 主卡同一候选权重、同一观测、热文本缓存下交错测官方入口和加速入口。两个任务各预热 20 次、正式测 100 次。200 次样本合并后的加速 B1 p50 必须低于同权重官方入口 p50。首次建图、仿真、IPC 和审计不计入该延迟。此判定仅表示请求延迟降低，整轮一小时目标仍需看实测闭环墙钟。
4. [控制器与服务双重检查](../eval/metrics.py) 通过后才能开始全量。每局提交前核对请求次数、图重放次数和实际规划数。结束时复查每个回执和逐局键。缺少加速证据、计时未改善、图构建失败或不一致都会停止，保留错误。没有原速全量后备路径。

## 当前证据与边界

- [原生栈检查](logs/native-robocasa_gr1.log) 和 [RoboTwin 栈检查](logs/native-robotwin.log) 均通过。[CPU 回归](logs/release-cpu.log) 覆盖资源调度、断点、签名、旧记录拒绝、漂移、真实输入的更换与恢复。[harness 单元测试](harness/logs/native_cpu.log) 与 [UltraFast 主机分支调用测试](logs/host.log) 均通过。主机分支测试使用记录调用的模拟 CUDA 接口。
- [GR1](logs/offline-robocasa_gr1.log) 和 [RoboTwin](logs/offline-robotwin.log) 各以一条真实示范、完整官方 E、冻结 VAE 和已缓存的该指令 T5 特征做 CPU FP32 比较。对照时图内计算在 CPU 直接执行。RoboTwin 的官方图像入口写死 CUDA，CPU 对照从相同预处理后的策略输入开始。两域各 156 个张量与原生命令相同。此检查没有生成 GPU 凭据。
- [资源采样](logs/quiet.log) 期间没有满足隔离条件的 GPU，未在训练期间占卡。真卡示范、图捕获和重放、冷启动复现及加速比留给自动验收。当前没有正式成绩和一小时完成证明。
- 各域实时记录位于 `run/eval.json`，检查 `phase`、`committed`、`episodes_per_hour` 和 `eta_s`。主卡通过后看 `checks/eval_gate.json`、`checks/eval/<签名>/timing.json` 和 `logs/eval/<签名>/`。完整结果在 `results/<签名>/report.json`。

## 独立复查

以下两项只使用 CPU。第二项另加载完整官方 E。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
bash shared/accel/harness/test.sh
bash shared/accel/check_cpu.sh --weights
```

可选的单前缀 E 探针仅在安静卡上运行，不计分，连续四分钟内找不到卡则退出。真实控制回执写入各域的 `checks/accel_probe/<时间>/`。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
(source shared/env.sh shared && CUDA_VISIBLE_DEVICES='' nice -n 16 ionice -c 3 "$PY" accel/quiet_probe.py)
```

运行中的训练与自动评测无需再次调用。意外退出后，原来的[续接命令](../../reproduce_commands.sh)仍可分别使用，验收失败则先检查对应日志。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
./reproduce_commands.sh resume robocasa_gr1
./reproduce_commands.sh resume robotwin
```
