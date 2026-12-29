# GR1 仿真耗时诊断

只在全新隔离版的非计分分片使用 [timed_sim19.py](timed_sim19.py)。本目录没有调度器、模型或自行启动仿真的程序。包装只向标准输出追加一条汇总记录。未触碰历史作业、计分入口、环境或锁定文件。

## 1. 集成方法

沿用已验签 [simulator.prepare](../../../gr1_render/v1/simulator.py)、同一私有 runtime、设备、解释器、环境、socketpair 与 pass_fds。上游仍要完成 UUID、渲染和任务身份核对。诊断使用独立输出目录，父进程只接收计划和诊断回执，不写正式逐局目录。计时脚本 SHA-256 为 `4ed3868a3cc465b873731ca92c58aed4648dec069ef9e8f530f8407fe63f1fc1`，在新版本留档并核对脚本和原协议的签名。

新诊断子进程仅使用下列命令片段。其余参数仍按原顺序传入文件描述符、gr1、完整任务名、tabletop、结束序号、起始序号、full。这里的 full 指原桥接器正常执行动作和提交事件，外层诊断始终排除计分。

```bash
set -eu
source "$OUT/src/gr1_env.sh"
exec "$OUT/env/gr1/bin/python" -u \
  /home/jmguo/code/LooSkip/Agent/R19A/v2/robocasa_gr1/profile/timed_sim19.py \
  --non-scoring "$OUT/src/bridge.py" "$@"
```

入口明确检查非计分标志、原始参数、A 目录、工作目录、环境身份、禁用 R13_RENDER_AUDIT，以及五个文件的来源和摘要。私有 src/bridge.py 应继续链接到 [R13B sim_entry.py](../../../../R13B/robocasa_gr1/official_e_fp32/eval/sim_entry.py)，其 main 逻辑加载 [R13A bridge.py](../../../../R13A/src/bridge.py)。原始命令行和解释器脚本搜索目录在转发时还原。一次性导入钩子只在 bridge 加载后安装计时，先让原 prepare_mjcf 完成 EGL 初始化代码的安装，再代理原调用。保留原始写入审计、MSAA4、RGBA32F、控制、奖励和终止逻辑。没有新建上下文、读写像素、同步 GPU、复制载荷、改动随机种子或更改进程环境变量。

## 2. 如何读数

日志行以 `GR1_SIM_PROFILE ` 开头，后续为单个 JSON。只有子进程正常返回、退出码为零且 returned、linked、prepared 都为真时，才可按完整分片分析。scored 始终为 false。count_and_ms 的每个值为调用次数和累计墙钟毫秒，wall_s 为执行原入口直至返回的总秒数。缺失项表示未观测到调用。

|字段|计时范围|
|---|---|
|setup|一次 SeededSimulation.setup_environment，包含环境构造|
|reset|每次 SyncVectorEnv.reset，包含从第 0 个场景推进至 start 之前的所有重置|
|step|每次 SyncVectorEnv.step，即至多 12 个实际控制步，包含观测、控制和渲染|
|setup、reset、step 或 other 后接 .mj_step、.mj_step1、.mj_step2|对应阶段内部的 MuJoCo 物理函数。默认 lite_physics 走拆分的 step1 和 step2，两个调用合起来才是一对|
|各阶段后接 .mjr_render、.mjr_readPixels|渲染提交和像素读回的主机调用耗时。读回可能等待先前 GPU 队列，不能单独解释成 GPU 内核耗时|
|ipc.send_plan、ipc.recv_plan|向上游发送请求并等待模型响应。recv 含上游排队、推理和通信，无法拆出纯传输时间|
|ipc.send_commit、ipc.recv_commit、ipc.send_done|发送局末记录、等候确认、发送退出标记|

setup、reset、step 已含内部 MuJoCo 时间，禁止与子项相加。每次调用只转发一次，计时会引入少量 Python 调用开销。核对 ipc.send_plan、ipc.recv_plan 和 step 次数是否与计划数吻合，确认 reset 次数符合原始前缀。用原输入和固定动作复放核对初态、每次观测、控制序列及终止，再决定诊断结果是否可用。此脚本不替代版本验签或正式独占 B1 计时。非计分标志用于准入并标记日志，父进程负责隔离计分输出。

## 3. CPU 夹具与边界

在本目录执行 `python -B test_timed_sim19.py -v`。测试只用标准库，在本目录的临时子目录构造模拟入口和内存替身，不导入仿真环境。已在系统解释器及 loopskip 的 Python 3.10 通过三项测试，覆盖锁定摘要与拒绝错误参数、转发顺序和对象身份、原处理器恢复、随机状态、环境不变以及原异常对象传播。尚未对实际 MuJoCo 或 EGL 运行过此计时包装。

若仍沿用原签名的正式命令，可独立使用 [observe19.py](observe19.py) 做外部只读观察。运行 `python -B observe19.py --worker-pid PID --seconds 180`，将 PID 替换为本线 control/running 中 GR1 score 记录的 worker_pid。程序会核对工作进程身份和子进程入口，只读取 /proc 和新提交的逐局记录，向 stdout 输出 GR1_OBS。setup、模拟与通信、排队和规划取自已签逐局记录，模拟子进程的 CPU 时间、主线程就绪排队、等待点和 IO 取自系统计数。外部模式无法区分单个 MuJoCo 函数。已执行 `python -B observe19.py --self-test` 复核协议、历史样本、错误 PID 拒绝和合成计数，未接入在途进程。
