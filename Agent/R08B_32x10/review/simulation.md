# 闭环仿真与物理设备核验

本记录是 PREP_CPU 静态审阅。截至 2026-12-20 08:56 UTC，尚未导入框架、启动模拟器、查询 EGL 或取得实测结果。以下设计需要由 RUN 阶段的真实重启及逐局 G3 验证。

## 只读来源

以下各文件从 `Agent/R08/src/adapter/` 复制到本次实验的 `src/adapter/` 并设为 0400，逐文件比对了源文件和副本的 SHA256。后续 R08 的修改不会改变本次版本。

|文件|SHA256|
|---|---|
|__init__.py|e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855|
|eval_libero.py|d6160c0d25a3c4565a0529e6da681ce340b4f557a712f6f83df7c01c7d24c7d0|
|harness.py|6357c4fb1c7197a43fcb57abb0da83fb34938c8c06e07699110ec298b53271c2|
|rendering.py|a127f8eef4cdd24e81237c6e5fba65d9f420439609c832a6a068053f8a0fe0bf|

* 本次取用 `harness.py` 第 39–161 行的 WAMBenchmark。排队、动态合批及 WAMServer 均不启用。每次建立四槽都检查 /home/shared/RoboSIM/vla-evaluation-harness 的 HEAD 为 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8 及 src 相对 HEAD 的差异。实际通过 src/vla_eval/benchmarks/base.py 第 259–270 行调用 start_episode、apply_action 和 get_observation。libero/benchmark.py 第 103–137 行确定 env_seed 和清理行为。
* 按 simulator/LIBERO/libero/libero/benchmark/__init__.py 第 71–85、111–122、172–214 行使用四套件官方原始顺序。记录 task.name，模型读 task.language。每槽每局新建 benchmark 与环境，重新播种 Python、NumPy 和 PyTorch CPU，按官方初态执行 30 次 NOOP。env_wrapper.py 第 92–100 行的原生场景初始化内部可能处理随机化异常，外层不重试策略，子进程超时作为异常退出。
* env_wrapper.py 第 20–90 行指定主视角和腕部摄像头。沿用 eval_libero.py 第 7–67 行的 256 方形渲染、两轴反转、主视角在左、抗锯齿 224 方形缩放、轴角与双指本体状态。动作须为模型侧已转换的 float32 七维，转为环境命令时 g=0.5 得 0。重规划时才采集真实新图像。rendering.py 第 36–124 行按 R08 关闭多重采样并保留传感器时钟。每次重置后核验 offSamples 为 0。
* 与 R08 的进程调度分离。父进程持有固定四槽模型，四个独立 easywam 子进程各管一个槽，通过私有双向管道通信，保持同一进程组。子进程隐藏 CUDA，先按 EGL_DEVICE_UUID_EXT 查找唯一匹配序号，再由 robosuite/renderers/context/egl_context.py 第 36–67 行选中对应设备。实际上下文通过 glGetUnsignedBytevEXT 读取物理 UUID。任一核验失败均抛错，无默认设备回退。每次子进程启动写独立的 checks/egl/时间戳-PID-槽号.jsonl，记录导入路径、绑定及每局上下文证据。父进程另行负责 CUDA 核验与资源监控。

## 稳定后状态

`simulation._snapshot` 在稳定后、策略观测请求前，以 MuJoCo 的 mjSTATE_INTEGRATION 和各原生字段记录可恢复的积分状态，包括求解器热启动、外力、约束、控制及插件。另覆盖可变模型位姿与颜色、OSC 目标和增益、初始关节、夹爪、任务目标、可视标志、时间步和随机状态。任务谓词见 envs/problems/libero_tabletop_manipulation.py 第 136–186 行，炉灶状态见 envs/objects/articulated_objects.py 第 222–264 行。采集状态不再次触发成功判定。

按 `waves.bit_hash` 对 physics、model、task、controllers、rng 分项及五项组成的映射逐层取摘要。保留 dtype、字节序、形状、原始数值，排除墙钟、进程及地址。另存 R08 简单扁平状态摘要便于定位。此处覆盖积分所需状态与上述任务状态，不对渲染驱动内部缓冲区、静态模型的每个字节或进程内存做快照。最终还须比较实际首帧、完整规划输出和执行动作，不能凭初态摘要推断跨拓扑成绩等价。
