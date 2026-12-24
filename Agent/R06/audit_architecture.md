# R06 架构与数据审计

Gate 0 通过。UTC 2026-12-19T04:26:38.595392+00:00。仓库起点 `90abcd412fb41598a4292b3224ef90a0bcf3a873`，工作区原有差异见 `raw/baseline_git.txt`。开工前没有 R06 目录。进程、持久会话和磁盘快照见 `raw/before.log`。本次所有写入均隔离在 Agent/R06，历史结果只读。

## 归档与基线

R05 使用 plans 记录评测计划，recordings 保留逐任务原始 SQLite 和轨迹，results 保存任务及套件 JSON，logs、raw、variants、versions、work 保存日志、环境、配置与复现记录。RETURN.md 首屏给结论、四套件、配对和成本。R05 的 tasks.csv、paired.csv、pair_summary.csv、runs.csv、audit.json、manifest.json 与 reproduce.sh 在本轮由明细 CSV、summary_metrics.json、manifest、checks 和 reproduce_commands.sh 对应，新增 training、weights、src、review。原始完整目录名清单见 checks/gate0.json。
B0_N2 1922、B0_N5 1921、R05 C 1927，分母均为 2000。三组稳定 30 步后的初态哈希逐局匹配数为 2000 和 2000。B0_N2 仅有逐局 JSON，后两组每组对照 40 个 SQLite。R05 C 含旧策略，仅供跨代参考。详见 checks/history.json。

## 初始化与执行图

- `/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`，SHA256 `1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8`。
- `/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json`，SHA256 `d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4`。归一化固定为官方 min/max。VAE、UMT5、文本、干净观测 latent 与数据文件散列见 checks/cache_hashes.json。仅使用冻结的 Wan VAE 编码观测，不加载裸 Wan DiT。
- 原生 elastic.load_elastic 返回的 parent.video_expert 和 student_action 分别为 1536/6144、512/2048 隐层/FFN，12 头 × 128。loop_mot.virtual_schedule 在两侧都是 `[0, 1, 2, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 9, 10, 11]`（从 0 计）。核心 4–9 轮用四次。源码中轮号只指定共享块与缓存槽，没有独立轮次参数、AdaLN 或归一化偏置。全局 StepCondition 为 32→128→3072，叠加到 6×512 时间调制，与轮次无关，保留原值并冻结。
- 物理深拷贝后双侧各 30 块。自注意力为 Joint Attention，视觉只看当前帧。每层 K 在投影、QK-Norm 与 RoPE 后缓存，V 在投影后缓存。动作拼接同层视觉和自身 KV，文本与本体用独立 cross attention。动作两轮用相同 RoPE、t 和 d。P2 只在第二轮 16–21 加 e₂，22–30 恢复原条件。独立二轮副本沿用对应视觉槽。
- P1 冻结基础块、步长条件、本体编码、输入输出头、VAE 和文本表示。两侧每层自注意力与交叉注意力 q/k/v/o 及 FFN 两个线性层各挂独立 LoRA，rank=alpha=64，A 用 Kaiming，B 为 0，dropout=0.05。动作 FM 对最后一层视觉自注意力 K、V 以外的八个旁路无梯度，保留挂载，以零系数连接末输出供 DDP 完成归约，不引入视频目标。P2 全冻 P1，只训二轮 LoRA、RMSNorm、A_re、B_re、e₂、b₂。

## 示范、坐标与训练

`/home/jmguo/code/LooSkip/data/libero/lerobot_v30` 的 LeRobot v3.0 四套件均只有 train。40 个任务、1712 条示范、277713 帧。重新读取原始示范，动作、本体、时间戳、episode 边界、prompt ID 与缓存逐项相等。输入清单见 checks/inputs.json、task_inputs.json。训练视频按原存储方向，仿真两路相机各翻转上下及左右，agentview 在左、腕部在右，分别抗锯齿缩放 224²，再水平拼接到 224×448 并映射到 [−1,1]。本体为 xyz、轴角及两指位置，动作是平移、旋转、夹爪 7 维，二者均走官方逐列 min/max，保留原始 ±5 保护限幅。夹爪标签 0/1 归一后 −1/+1，反变换后按 sign(1−2g) 送环境。
示范 FM 使用 elastic.py 的 anchor 约定，d=0，原生 elastic_noise 逐窗口种子生成独立标准正态 ε 与均匀 u，t=1000u，shift=1。x=(1−u)a+uε，目标 ε−a。原生权重 [exp(−2((t−500)/1000)²)−exp(−0.5)]/(0.249093530003+1e−10)。逐样本对 7 维和非 padding Token 取均值，排除补齐空样本。无教师目标、视频损失或附加夹爪损失。推理由 1 向 0 按官方 Euler 表更新，d=1/N，每次规划重置 CPU seed 42，H=32、E=10，不衔接、不路由、不跳层。

|项目|P1|P2|
|---|---|---|
|全局 batch、种子、步数|128，42，13020|128，42，13020|
|峰值 LR → 终值|1e-4 → 1e-6|2e-4 → 2e-6|
|预热与衰减|651 步线性后余弦|同左|
|优化器|fused AdamW，β=(0.9,0.95)，eps=1e-8，wd=0.01，clip=1|同左|
|EMA|min(0.999,(step−1)/(step+9))|同左|
|加速|8 卡 DDP、BF16 AMP、TF32、SDPA、bucket view、非末微步 no_sync|同左|

## 设备与评测

8 张 A800-SXM4-80GB。用户允许显存安全时共享，不结束任何其他作业。空闲量为体检时快照。逐进程 PyTorch 分配上限按启动时空闲显存扣除 5 GiB 计算，每次启动重新采样。详见 checks/health*.json、logs/occupancy.jsonl。
    
|卡|UUID|PCI|EGL|空闲 MiB|CUDA、BF16、GL|
|---|---|---|---|---|---|
|0|GPU-cc79857a-b9e4-9e4b-35ea-0dede4482b7c|0000:3d:00.0|0|41035|通过|
|1|GPU-b52291c1-4c9f-6409-5d80-880108141b1e|0000:42:00.0|1|41033|通过|
|2|GPU-e846c8a6-3b0e-d274-498f-784b1717edce|0000:61:00.0|2|25668|通过|
|3|GPU-07690882-4a11-05d3-1d37-985ed2ea27a8|0000:67:00.0|3|25667|通过|
|4|GPU-4d2d1cdb-a9d9-d437-1711-670c48251819|0000:ad:00.0|4|35183|通过|
|5|GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2|0000:b1:00.0|5|41033|通过|
|6|GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a|0000:d0:00.0|6|37457|通过|
|7|GPU-e2e9722b-7c3f-aabb-ea4c-8ef77f1ad405|0000:d3:00.0|7|41033|通过|

独立评测框架 `/home/shared/RoboSIM/vla-evaluation-harness`，版本 `0.8.1.dev3+ga7d3f9d7f`，Git `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`，src 校验干净。使用 easywam 环境和已有适配器。每卡 1 常驻服务、4 个并行环境、15 ms、批上限 4，按整任务领取，CUDA Graph 关闭。固定 30 步稳定，控制上限 400/400/400/700。正式每组 40×50，Step 0 为 Long 10×5。

## Gate 1 通过

P0 权重 SHA256 为 `523c5c7e1cfada350231ce90c464a239d64e3b5141355dd0fdec809e03844131`。双侧均为 30 个独立物理块，逐参数核验与对应来源数值相等且存储地址独立。FP32、eval、TF32 关闭，真实双视图示范窗口 0、1 上的最大误差依次为 {'velocity': 0.0, 'ode_n5': 0.0, 'physical': 0.0}。LoRA 合并误差 {'velocity': 0.0, 'ode_n5': 0.0, 'physical': 0.0}，重载误差 {'velocity': 0.0, 'ode_n5': 0.0, 'physical': 0.0}。主体参数 1,416,514,759，含 LoRA 1,534,479,559，可训 117,964,800，其中视觉 76,677,120、动作 41,287,680。VAE 另计 126,892,531，冻结 UMT5 使用已核验文本缓存。

Long 10×5 自检成功 46/50，稳定哈希 50/50，实际轨迹哈希与历史相同 0/50。首 100 控制步共 500 次重规划，同输入、同批 BF16 的首动作与前 10 步物理动作最大误差分别为 0、0。首六维重规划边界均方 0.00243103，相同 50 初态历史值 0.00229593。详见 checks/step0_parity.json。


## P1 试跑与正式配置

50 步稳定段采用第 16–50 步。16 × 累积 1 × 8 卡 = 128。每个 epoch 末批保留全部实际窗口，按全局有效数求均值。重计算 True，训练图捕获 True，DataLoader 每卡 2 进程、pin_memory、persistent_workers、预取 4。每次更新仅末微批同步，第 2、13、25、50 步跨卡梯度范数一致。试跑 1.7212 秒/步，分配峰值 13.85 GiB，预留峰值 13.97 GiB，最小实测余量 10.39 GiB，各卡最大数据等待 0.036%。记录在 checks/P1_dry.json。训练按相同配置重置到第 0 步。


### 历史回放与现场对照的区别

50 局中与历史 B0_N5 的整局动作 SHA 相同 0 局。历史首次预测的 40 局使用 batch 2 或 3，本次对应请求使用 batch 1。其余 10 局两边均为单样本，其中 9 局首 10 条指令逐位一致，另 1 局的最大差约 0.00412。跨运行的首 10 条指令最大差约 0.01449，不能据此推断唯一原因。逐局数据见 checks/step0_historical.json。门禁采用现场完全相同的双视图、本体、文本、初噪声及混批顺序，两个模型独立编码并推理。首 100 步的 500 次规划中，反归一化后及夹爪取符号后误差均为零。历史与现场均按初态哈希做配对，不以动作哈希筛选结果。

### P1 显存配置依据

卡 3 进入测试时 CUDA 可见空闲 24.66 GiB。微批 16 且关闭重计算时，自设 19.66 GiB 分配上限拦截了增加 74 MiB 的申请，现场仍有 4.94 GiB 物理空闲。未终止其他进程。相同微批只对视觉块开启非重入式重计算，保留 dropout RNG，容量检查剩余 9.72 GiB。正式配置沿用通过的 50 步设置。微批数 1，无需 no_sync；多微批分支仅最后一次同步。试跑与正式训练分进程初始化。DDP 第一步实测 600 个 B 矩阵中 592 个非零梯度，八个零梯度恰好落在最后视觉块不影响动作的旁路。

### 训练流量与共享显存复查

CPU 独立复核见 checks/contract.json。官方检查点的 dataset_stats.json 和准备目录的同名文件解析后逐项相等，文件字节散列不同，实际绑定前者。使用原生 Windows 逐项比对 254 个样本，覆盖每个任务、序列首尾和无效占位样本。动作、本体、文本、掩码、观测缓存、时刻和噪声一致。检查 16、8、4、2 各档微批的一轮采样顺序，均覆盖相同的 277,713 个有效窗口。最后一批 81 个有效窗口、47 个零权重占位。四组增量 Gram 矩阵与显式 BA 内积的 FP64 最大误差为 2.73e−12。

北京时间 12:46，另一个进程在 GPU 1 新增约 24 GiB 显存占用，现场整卡空闲量下降至约 1.26 GiB。本次训练的 rank 1 显存保持 15,020 MiB，已采用固定大小训练图及视觉重计算。按共享授权只读跟踪，不干预外部进程。监控触发后每 10 秒额外记录低余量卡的 PID 与用量至 logs/free_memory.jsonl。训练 CSV 内显存为 rank 0 局部指标，全卡最低余量以同时刻巡检及训练收尾汇总为准。

### 12 月 19 日首次训练中断及恢复措施

13:10 首次保存时，官方来源字段 source 与阶段底座字段重名，rank 0 在 step 1000 抛出 TypeError，正式训练提前退出，未生成任何可恢复权重。原训练曲线、配置、代码、报告及日志完整保留在 versions/P1_first_attempt 中。训练损失与动作评测不合并两次尝试。source 始终绑定官方权重，新增 parent_sha256 绑定 P0 或所选 P1，保存、加载、恢复及导出采用同一规范。CPU 合成小张量测试覆盖 P1 和 P2 的步号 1、1000、6510、13020，含错误散列拒绝、恢复后下一次优化器更新完全相同及指标回滚，见 checks/checkpoint_regression.json。重新训练从 P0 步 0 开始，沿用先前通过的 8 卡 50 步测试配置，正式步 1、100、每 500 步和轮次结束增加存盘与回读。显存排队按试跑峰值预留 13.97 GiB 加 6 GiB（CUDA 上下文及 5 GiB 安全空间）向上取整，8 张卡分别满足条件后再申请 CUDA。

## Gate 2 通过

底座为 ep6，SHA256 `8841efab5eabb2052432a61943aaa47f4f2704fa59f02b60d882d06280dc02ad`。初始 K=1 与 K=2 最大差分别为 0.0、0.0，试更新后 K=1 仍逐位相同。首步 B_re、e₂、全部 B_lora 的梯度范数为 0.0123429、0.00566785、0.003462。第二步 b₂ 梯度范数 1.55121e-05。逐模块 hook 证实视觉 30 层和动作 1–21 首轮无梯度，视觉 K、V 每层投影一次。第二轮六层与冻结后段保留反传图。测试更新未写入训练。P2 可训 8,392,704，详见 checks/p2_gate.json。


## P2 试跑与正式配置

50 步稳定段采用第 16–50 步。16 × 累积 1 × 8 卡 = 128。每个 epoch 末批保留全部实际窗口，按全局有效数求均值。重计算 False，训练图捕获 True，DataLoader 每卡 2 进程、pin_memory、persistent_workers、预取 4。每次更新仅末微批同步，第 2、13、25、50 步跨卡梯度范数一致。试跑 0.4867 秒/步，分配峰值 9.45 GiB，预留峰值 9.52 GiB，最小实测余量 29.55 GiB，各卡最大数据等待 0.169%。记录在 checks/P2_dry.json。训练按相同配置重置到第 0 步。

