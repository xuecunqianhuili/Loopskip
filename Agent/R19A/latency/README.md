# 独占 GPU 单请求计时

每域的一次有效计时都须在同一张 A800 上完成。调度器按物理 UUID 取得共享锁，计时进程检查继承的锁文件描述符和 CUDA UUID。进场、切换阶段、出场和运行期间使用 nvidia-smi XML 查计算和图形进程，并通过 NVML 约每 50 毫秒再次检查两类 PID。进程采样存在间隔，具体起止时间见各次 occupancy.jsonl。发现外来进程或无法核对 PID 时退出 75，记录仅保留在 attempts，调度器随后整场重测。只有四路全部配对且回放一致时才发布 acceptance.json。

| 域 | 配对输入数 | 覆盖 | 计时入口 |
|---|---:|---|---|
| LIBERO | 120 | 40 个任务各取存档的初态 0、17、34 | easywam、LiberoE.plan，原生控制转换 |
| RoboTwin 2.0 | 100 | 50 个任务的 clean 和 randomized 各一组 | loopskip、Engine.predict、B1 CUDA 图 |
| RoboCasa-GR1 | 120 | 24 个任务各取 5 个初态 | loopskip、Engine.predict、B1 CUDA 图 |

每次预热和正式计时均按 Williams 拉丁方交错。任意完整四轮中每路各占每个位置一次，每个有向相邻组合出现一次。按四轮为一组整体轮换策略编号。每路先做 20 次预热，正式计时按表中分母逐组执行。指令嵌入提前装入内存，每次实测仍执行文本查表、图像与状态预处理、种子 42 的完整噪声生成、视觉、动作、求解调度、后处理和同步。请求从原始策略观测开始，止于 CPU 控制命令就绪，排除仿真器。B4 闭环吞吐另报。

- plain.jsonl 记录无插桩实测，replay.jsonl 保存独立的插桩回放，两者各含预热标记。原始时间单位为纳秒，耗时单位为毫秒。
- raw.jsonl 每个正式配对输入含四行，记录执行次序、身份、原始输入、噪声、输出与命令摘要和两遍时延。两遍输入及结果应逐位一致。
- 插桩回放单独重建 CUDA 图，模块采用 CUDA 事件的设备时间。vision_condition 含视觉预填充及动作条件构造，action 汇总两步动作，schedule_and_solver 汇总网格调度和两步更新，vision_including_vae 汇总 VAE 和视觉。各汇总行与分项有重叠。时间边界跨主机和设备，包含阶段间等待，不能将模块直接相加作为端到端延迟。
- timing.md、timing.json 和 timing_groups.jsonl 使用整组重抽 20,000 次，种子 42。主差值为 BS2-42 减 P42，主加速比为 P42 均值除以 BS2-42 均值。

从 R19A 启动时，总控在已持锁的子进程中调用 `latency/bench19.py <domain>`。独立 CPU 复核可运行以下命令。新域准备好全部真实输入后，亦可在对应环境用 `--check-inputs` 逐一核对。已验收的场次使用 `--verify` 复核。

```bash
( source libero/env.sh && CUDA_VISIBLE_DEVICES="" "$EASY" -Bu latency/bench19.py libero --check-inputs )
( cd latency && source test_env.sh && "$PY" -Bu test_bench.py )
```

CPU 回归检查使用 R13A 两组 RoboTwin 工程帧和一组 GR1 历史诊断像素。GR1 的夹具按真实字段规格填零状态。两域均检验了归档往返和模型入口预处理。合成样本只用于测试计时结构、次序、拒绝混入及统计接口。检查不启动模型，也不产生正式计时。
