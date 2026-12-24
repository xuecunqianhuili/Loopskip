# R10F 固定路径评测

所有命令从 R10F 目录启动。CPU 核验及隔离复测可单独执行。

```bash
source env.sh
"$EASY" src/evalf.py prepare
"$EASY" review/eval_transportf.py
"$EASY" review/eval_reusef.py
```

按 12 月 23 日的[用户调度授权](../plans/dynamic_request.md)，以下入口自动检查任务锁和既有证据。只在完整波次间动态调度。避免直接运行旧的固定分片入口。

```bash
./reproduce_commands.sh inspect
./reproduce_commands.sh resume
./reproduce_commands.sh verify
```

## 证据链与恢复

- `src/protocolf.py` 重新计算 R09 原协议，核对 500 波、硬件 UUID、EGL 映射、8 个 worker、easywam 解释器、vla-evaluation-harness 提交、环境源码、数据、视觉塔与动作塔协议及 Min-Max 统计量。`plans/evalf.json` 另签本轮计时与观测代码。每次启动核验两份签名，禁止在签名之后覆盖源码或调参。
- `checks/candidate_*.json` 只说明原始记录是否满足复用候选条件。历史顺序为 F3_42、C3_42、C3_43、F3_43。每组必须另过 8 波双重冷启动，才会写入 `checks/reuse_*.json` 决定。轨迹差异保留字段与键，整组同协议重测。比较时仅忽略计时字段和新增的实际进程及设备字段，并在旧记录与新记录之间排除旧版没有的物理调用顺序。原始状态、双视角帧、预测动作、实发命令和批槽不忽略。
- `src/evalf.py` 以独占文件锁保护评测进程组。所有进程只通过四条私有管道发请求。物理 0–7 按当前空闲显存准入，单开至少 12,032 MiB，自检同时双开至少 24,576 MiB。正式评测逐卡先开一个进程，完成整波后复查，满足剩余 14,848 MiB 才加第二个进程。新派波次前若加载后余量不足 5,376 MiB 或运行中余量不足 2,458 MiB，释放对应的本任务进程，其他设备继续处理队列。B1 同卡同时驻留两份策略，按 15360 MiB 准入。单工作进程和四个 EGL 客户端实测占用见 [显存抽样](gpu_dynamic.md)。外部作业不受控制器管理。
- `checks/restart_*.json` 验证自检 A 前四波在独立进程中先发布，重启时仅补后四波，复核旧文件哈希、时间、inode、进程和尝试编号。`checks/repeat_*.json` 复核 A 与 B 两次冷启动的完整轨迹及占位。`checks/G4_*.json` 在对应整组发布并复核后生成。自检不入分。
- 正式每波四槽通过校验后，用同文件系统临时文件、fsync、重读、禁止覆盖的硬链接与目录 fsync 发布。每次恢复核对全部已提交波次的行哈希、执行元数据、原尝试清单和软件签名，保留疑似故障现场。历史原件只读。复用的本地映射仅改模型名与组名，保留来源摘要。
- 每次 R10F 新运行的 `logs/eval/<case>/<stage>/<attempt>/execution.json` 记录完整启动命令和尝试占用时间，`gpu*_events.jsonl` 记录逐批到达、派发、物理块顺序、批耗时、槽位结束和整波提交。执行净时长为该组 formal 阶段所有尝试占用时长之和，含模型加载与实际中断前的处理。整组墙钟从首次 formal 启动至最后一次完成，中间停顿另计。历史组沿用来源的计时值。

## 跨卡复测与调度

- `plans/dynamic.json` 固化已完成的 35 波自检文件哈希与新增设备字段。每张新参与的物理卡先通过 F3-42 的 0、62 两个整波迁移验证。原始四槽、初态、静态占位、种子、状态、观测和动作轨迹均按签名核对。逻辑分片保留在原字段，实际执行设备及进程另存于 `physical` 和 `execution`。迁移验证不入分。
- `src/dynpool.py` 的主进程仅发放尚未提交的完整波次。正式组优先向空闲进程发放相同任务的相邻初态，减少重置仿真器时重放跳过初态的成本。队列在多进程情况下可拆分连续波次范围，每个波次始终只有一个执行进程。空闲进程无需等待其他设备。队列测试命令为 `"$TRAIN" review/test_queue.py`，结果在 [wave_queue.json](../checks/wave_queue.json)。
- 仅调度和设备记录发生变化。固定协议通过 `src/dynproto.py` 与 `src/dynworker.py` 在各工作进程重新验证。实际启动记录为 `logs/dynamic_admission.jsonl`、`logs/eval/*/*/*/execution.json` 和对应 GPU 的事件文件。源文件旧版按哈希存于 `review/dyn_versions/`。

## 观测点与时钟

- `src/workerf.py` 的 TimedBenchmark 只在本地包装原 ResumeBenchmark 的 reset 与 step。每槽从 30 步稳定完成后的 reset 返回到该槽自身的成功或到限动作结束。同步等待计入，终止后的占位时间排除。`start_ns`、`end_ns`、`request_start_ns`、`request_end_ns` 使用进程内单调纳秒时钟。请求起点在传输观测前，终点在完整 8 步动作到达后，`request_ms` 为每个真实请求的毫秒数，`planning_s` 为各请求时间之和，`episode_s` 为该槽整局秒数。兼容字段 `wall_s` 包含重置，不能代替整局时间。旧记录没有新计时字段，缺项保留 NA。
- `batch_ms` 为 B4 推理前后同步计时，同波同次请求只算一批。`call_trace` 通过进程内原生方法包装获取两塔真实块对象的顺序、输入批形状、实际预填充和去噪次数，无额外模型前向。每次核验证明一次视觉预填充、30 个视觉块、5 次动作速度前向及 150 个动作块。完成槽由原签名实现静态独立补齐。动作噪声由原签名 `inference.initial_noise` 每次以 CPU 独立生成器固定种子重置并复制到四槽。
- `results/b1.json` 来自 F3_42 自检 A 第 0 波的 4 个真实观测，各模型按同一序列轮换。F3/C3 与 F5/C5 分别在同卡同进程成对执行，每个模型先预热 20 次，随后每对执行 5 轮 A–B–B–A，各块 10 次，合计每模型 100 次。预处理、模型、后处理及端到端以同步单调墙钟计，VAE、视觉及动作通过 CUDA 事件计时。分段相加可能有同步与调度差异。采样保留同卡 PID、利用率、频率、功耗、CPU 时间、负载、上下文切换和可用时的 CPU 压力。仅在观测期间始终独占才会标注独占，仍应结合干扰样本解读尾延迟。

## 源码定位和 CPU 预检

|文件和起始行|核验事项|
|---|---|
|`src/inference.py` 17、60、93、109|独立 CPU 噪声、当前帧视觉塔与动作步进、BF16 和反归一化、静态槽位|
|`src/adapter/harness.py` 85、128、215、241|原生稳定、物理命令、双视角、原始预测及环境动作转换|
|`src/workerf.py` 51、96、199、276、337|请求时间、终止时间、物理块、波次调度和原子发布|
|`src/protocolf.py` 31、48、87、112|部署来源、评测签名、计时一致性、复用候选审核|
|`src/evalf.py` 95、173、209、240、285、319、376、411|恢复、双次自检、重新启动、复用判定、历史映射、整组发布、顺序和 B1|
|`third_git/LoopedWAM/src/loopedwam/models/loop_mot.py` 44、89|四轮共享的物理块顺序和原生视觉预填充|
|`third_git/LoopedWAM/src/loopedwam/models/elastic.py` 62、75、169|动作物理块、共享计算、速度前向|

`review/eval_transportf.py` 使用独立 CPU 场景与同步 harness 验证四槽、提前结束、超时、占位、计时与原子发布。`review/eval_reusef.py` 在自动清理的私有临时目录测试 2,000 局历史映射，注入时钟与调用测试数据，检验初态、首帧、动作哈希及设备和槽位损坏时能否拒收。另注入可解析的历史轨迹差异，确认能写入 JSON 诊断并判定整组重测。合成数据均不进入评测目录。C5 合并验证后，可用下列 CPU 命令检查真实 F3 的观测包装在 FP32 下能否保留 B4 原始输出。以上测试均不抵扣 GPU 自检或正式局数。

```bash
source env.sh
"$EASY" review/eval_observerf.py
```
