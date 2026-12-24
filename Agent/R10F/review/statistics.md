# R10F 统计与核验口径

## 文件与复现

在实验目录执行以下命令。若尚未采集 B1，可在三条 Python 命令后均追加 `--pending-b1`，仅发布首版。复核器不调用统计器的计算函数。

~~~bash
source env.sh
"$TRAIN" src/statsf.py
"$TRAIN" src/verifyf.py
"$TRAIN" src/reportf.py
~~~

`checks/analysis.json` 记录各表、逐局文件以及生成程序的 SHA256。`checks/stats_validation.json` 记录独立复算、波次、调用及依据文件的哈希。`checks/final_validation.json` 同时绑定工程验收和中文报告。首版状态为 PENDING_B1，正式版在 B1 同卡共享实测时仍标记 precise_b1_pending 为 true。更新报告时原文按内容哈希归档到 review。

发布前需要 checks/engineering.json、review/engineering.md 和 checks/durations.json。工程审计、阶段日志与统计检查使用同一份已完成的产物。

辅助检查可单独执行以下命令。第一、二条仅检查历史原始结果，不能替代本次 G4。第三条仅对已提交的完整组有效，可将组名换成其他组。最后一条在本实验的 runtime 下创建隔离合成数据，覆盖计时、复用和重跑、空成功子集、重启与篡改拒绝路径。合成数据会在退出时删除，测试结果不计入实验。

~~~bash
source env.sh
CUDA_VISIBLE_DEVICES='' "$TRAIN" review/preflight_historyf.py
CUDA_VISIBLE_DEVICES='' "$TRAIN" review/check_wavef.py archive
CUDA_VISIBLE_DEVICES='' "$TRAIN" review/check_wavef.py F3_42
CUDA_VISIBLE_DEVICES='' "$TRAIN" review/test_statsf.py
~~~

## 配对与主检验

`results/index.csv` 每行对应同一个套件、任务和官方初态。episode 为官方初态编号。八组都必须覆盖一致且无重复的 2,000 个键，并通过相同稳定后状态、双视角首帧和硬件槽位检查。0 和 1 表示该组在这个初态的失败和成功。每组的 action_sha256 是逐步实发 7 维命令的 FP32 字节哈希。D_42 和 D_43 是每初态的两条续训轨迹之差。每个模型的 flip 为两种噪声下成功标志的异或。

`summary.csv` 列出绝对成功数、成功率和距目标的有符号差距。负差距表示超过目标。`paired.csv` 按种子和比较给全量、前三套件、各套件及 Long 2/4/6/8 的统计。`per_task.csv` 给逐任务结果。X−Y 的 W 为仅 X 成功，L 为仅 Y 成功。net 是 W 减 L，delta_pp 是 net 除以分母再乘 100。双侧精确 McNemar 以 W+L 为二项分母，零分歧 p 取 1。唯一主检验为噪声 42 的全量 F5−F3，阈值 0.05。其他检验均作描述，不作多重比较后的确认性推断。

`interaction.csv` 中 net 是 (F5−F3)−(C5−C3) 的逐局总和，delta_pp 是该变量的样本均值乘 100。交互差可取 −2、−1、0、1、2，不作二元检验。`noise_stability.csv` 给两种动作初噪声下的成功四格及翻转率。`flip_comparison.csv` 对同一初态的两模型翻转指示量做配对，W 为仅前者翻转，L 为仅后者翻转，负的百分点差表示前者翻转更少。dual_success_net 是两模型均在两次噪声下成功的数量之差。`transition.csv` 的行对应 42，列对应 43。X_only 和 Y_only 分别表示仅前者或仅后者成功。两次都出现分歧时区分同向与反转，分歧消失为变平，仅后一次出现分歧为新增。

所有百分位区间使用固定 PCG64 种子 42，按 Spatial、Object、Goal、Long 及从 0 开始的任务编号顺序，为每个任务抽取 10,000 行 × 50 列的 int64 初态编号矩阵，独立均匀有放回。每行代表一次重抽，所有模型和噪声共用同一套初态索引。分层汇总后取线性插值的第 2.5 和 97.5 百分位。统计程序使用逐初态索引，独立复核改用每个初态的出现次数矩阵乘以事件向量，并从整数二项系数复算精确概率。

`long_first100.csv` 记录各 Long 轨迹前 100 个实发命令的统计。若不足则使用已发命令。结果字段为实际观察步数、相邻六维命令差的边界及块内均方和离散夹爪翻转次数。边界是下标 7 到 8、15 到 16 等跳转。汇总先求每局均值再按局等权平均。

## 耗时与实际调用

`per_task_time.csv` 含 F5 和 C5 在 42、43 下共 160 行。`historical_per_task_time.csv` 含 F3 和 C3 的 160 行并区分复用和重跑。每行 50 个初态，字段 episode_mean_s、episode_p50_s、episode_p95_s 单位秒，按单槽从 30 步稳定结束后到成功或到限的单调时钟计时，含等待、推理及仿真，排除终止后的占位。planning_mean_s 是各局所有请求耗时之和的组内均值。request_mean_ms 是所有真实请求的总耗时除请求总数，单位毫秒。success_episode_mean_s 只按成功局求平均，样本数见 success_n。缺少时间戳或没有成功样本时填 NA。R09 旧 wall_s 含环境重置，不用于单槽整局对比，其逐请求时长可独立求和。

Kv_mean 为每次请求的平均视觉轮数，Ka_mean 为每次速度预测的平均动作轮数，N_mean 为每次请求的平均速度预测次数。video_rounds_per_episode 和 action_rounds_per_episode 为每局累计视觉和动作轮数的均值。velocity_calls_per_episode、video_depth_per_episode、action_blocks_per_episode 依次为每局速度预测次数、实际视觉层调用、实际动作层调用均值。只对有真实调用记录的轨迹输出这些数字。复用记录缺少调用链的字段为 NA。

`paired_time.csv` 按每组比较和噪声列 40 个任务及 7 个汇总范围，仅对同一初态双方成功的交集计算耗时均值及前者减后者的配对平均差，不改变成功率的完整分母。若仅一侧有整局时钟，保留已知一侧的均值，另一侧和差值填 NA。

`latency.csv` 中 wall_s 是实际执行各次尝试用时之和，full_elapsed_s 为含中断整轮墙钟，downtime_s 为二者非负差额。吞吐分别给净执行和整轮。批次按波次及重规划序号去重，真实请求保留各活动槽的独立耗时。占位率为 1 减去真实请求数除以 4 倍批次数。B1 来自单独交替计时，四模型各 100 个样本，同模型在两条噪声行重复展示同一次单独测试。重放验证同时使用独立事件日志中的批次、活跃槽及命令哈希，核对本次物理块序列和各槽请求起止纳秒时间戳。B1 各段 CUDA 事件采用设备时间，同步端到端、预处理、模型与后处理采用墙钟，分段和与墙钟可不同。

## 物理卡迁移

以 plans/dynamic_request.md 为新的物理设备调度说明。每波保持原四个初态和槽位，配对复核使用原逻辑编号、相机输入、状态、环境与动作随机种子。每局记录顶层的 gpu、worker、uuid、egl、pci 保留逻辑值。动态调度记录额外提供 physical 对象，实际设备与进程键以该对象为准。旧版固定调度波的实际值与逻辑值相同。

results/wave_devices.csv 用组名和波次编号索引，每组 500 行，共 4,000 行。mode 标识 fixed 或 dynamic，migrated 标识物理 GPU 编号是否与原分配不同。逻辑与实际卡号相同但启动额外常驻进程时，physical_worker 记为卡号加进程序号，例如 1.1，每个键使用独立的命令收据和事件日志。index.csv 中每个策略和种子的 physical_gpu 列可直接查到该初态在哪张卡运行。

每张接收动态任务的物理卡先独立复测 F3_42 的第 0 和 62 波，与迁移前的 repeatA 原始轨迹做完整逐字段比对，只忽略计时和物理位置。核验覆盖实际设备登记、代码和计划签名、进程命令、调度日志、四槽轨迹、请求、逐次预测、调用顺序和终止结果。另要求正式波及自检波引用有效的准入哈希，且准入早于工作进程开始执行。统计和复核仍按原先的双向完整键集进行配对。

CPU 增量复查可执行以下命令。仅统计已签署的迁移证书和已完成的自检，缺失项由最终全量复核阻止发布。

~~~bash
source env.sh
CUDA_VISIBLE_DEVICES='' "$TRAIN" review/check_dynamicf.py
~~~
