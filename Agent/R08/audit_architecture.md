# R08 架构、动作窗口与步长审计

本页以 `/home/jmguo/code/LooSkip` 为仓库根。下文的 `U` 指 `third_git/LoopedWAM`，本地提交 `51aac2536c4857275a66f0229ad02a1351a5c341`，`M` 指 `U/src/loopedwam/models`。R08 的源码和证据路径相对 `Agent/R08`。

## 官方参数与坐标

在 `r08_h8e8` 中计算文件散列，见 [原始记录](checks/official.sha256)。两项完整值均通过前缀核验。

|文件|SHA256|
|---|---|
|`/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`|`1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8`|
|`/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json`|`d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4`|

[CPU 读取结果](logs/official_source.log)显示官方文件的训练步为 21,700，格式为 `loopwam-s-v1`，含 `step_condition` 和 `student_action`。逐项比较学生动作张量，均与 `mot` 下同名动作张量相等。`mot` 中权重为 FP32。本体投影为 8→4096。视觉、动作分别有 12 个物理块，隐藏宽度 1536、512，各为 12 头、头宽 128。两侧都按 `[0,1,2] + [3,4,5,6,7,8] × 4 + [9,10,11]` 运行，核心块复用，30 个视觉 KV 槽与动作虚拟层一一对应，参见 `M/loop_mot.py:16,32–48,89–114` 和 `M/elastic.py:75–85`。R08 在 `src/model08.py` 用 `strict=True` 装入上述参数，固定 Kₐ=4。官方权重历史中的 Wan 来源只描述模型谱系。R08 不从裸 Wan 初始化策略。

`data/prepared/libero/dataset_stats.json` 仅因 JSON 键序与末尾换行产生不同字节散列，解析值相同。训练与评测指定上表的官方文件。按 `U/src/loopedwam/data/normalizer.py:19–47`，逐维令 `s=2/(max−min)`、`b=−1−s·min`，前向 `clip(s·x+b,−5,5)`，反向 `(y−b)/s`。各维均未触发极小跨度分支。物理夹爪值 g 的示范取值为 0 或 1，归一化后为 −1 或 +1，送入仿真时取 `sign(1−2g)`，恰好 0.5 时输出 0。见 `U/experiments/libero/eval_libero.py:50–70` 与 `src/adapter/eval_libero.py`。

## 早期 j8 的证据与可比性

[FullEval 报告](../FullEval/RETURN.md)中的 j8 为 Spatial 460、Object 492、Goal 459、Long 373，共 1,784/2,000，即 89.20%。它同时改变了训练、步数、深度和评测批处理。单凭此数无法归因于 H=8 或 10 轮训练。

|环节|j8 历史记录|R08 约定|
|---|---|---|
|初始化和训练|冻结 LoopedWAM 教师，复制动作专家训练七挡学生，启用 fast12 视觉配置。动作挡位为 4/6/9/12/18/24/30 层，搭配 N=2/5/10|官方 LoopedWAM-E 单策略，视觉与动作都按 30 个虚拟层计算|
|目标|32 步教师轨迹为 8 步学生提供局部速度、前 8 步端点与夹爪监督，另加全深度示范 FM。四项系数为 1、0.5、0.1、0.5|无冻结教师，用同模型两半步与真实示范，见下节|
|优化|10 轮、全局 128、21,700 次更新，动作峰值 3e−5，条件层 1e−3，预热 3%，末步分别 3e−7、1e−5|30 轮、全局 128、65,100 次更新，动作和条件层 1e−4，视觉 2e−5，预热 5%|
|部署|10 轮 EMA，N=2，Joint balanced，自动视觉阈值 0.12、动作阈值 0.08/0.16，动态合批上限 4，等待 15 ms|固定槽位 batch=4，N=5 比较轮次，整套最高分权重再测 N=2|

配置与记录可查 [训练 YAML](../../results/libero/training_logs/h8_e8_stage1_wam_skip.yaml)、[末步日志](../../results/libero/training_logs/h8_e8_stage1_skip7_metrics.jsonl)、`loopskip/wam/model.py:37–45,58–82,180–212,444–535` 和 [j8 评测计划](../FullEval/plans/j8.json)。[历史路由汇总](../../results/libero/summary_2026-12-16/README.md)显示，49,172 次重规划中第一去噪步有 46,957 次选最浅挡 G0，两个去噪步合计 98,344 次均未选满深度 G6。R08 的轮次比较应以同一训练轨迹和同一评测协议为准。

## H=32 切换到 H=8

按 `U/scripts/prepare_data.py:54–96` 读取 `data/libero/lerobot_v30` 后，逐项核对动作、本体、时间戳、示范边界、任务编号和提示词，见 [输入检查](checks/inputs.json)。四套件按上表顺序为 434/457/433/388 条示范、53,229/67,309/52,895/104,280 个锚点。合计 40 任务、1,712 条示范、277,713 个锚点，联合训练。每帧均可作锚点。每轮随机排列，2,170 个全局批次的末批有 81 个有效样本、47 个占位样本。占位样本需排除在损失和有效样本计数之外。

|接口|上游风险与 R08 核对|
|---|---|
|示范窗口|`U/src/loopedwam/data/windows.py:23,62–74` 默认长 32。`src/data08.py` 直接取 t 至 t+7，越界位置夹到本示范最后一帧，物理空间前六维清零、夹爪保持末值，再做 Min-Max。布尔 `pad` 为真表示该步不计损失，与整样本 `valid` 分开。|
|尾窗测试|对所有示范依次取剩余 1 至 8 步的锚点，13,696 个窗口逐一检查动作与噪声形状、掩码、反归一化末动作和补齐值。11,984 个含 padding，265,729 个完整窗口。固定探针每任务取两条不同示范中的无 padding 窗口，见 [测试及索引](checks/windows.json)。|
|双视角和状态|原始数据按 agentview 左、wrist 右，各抗锯齿缩放至 224×224 后拼成 224×448，映射至 [−1,1]。仿真端先把两路原始视图各旋转 180°。本体为 xyz、轴角和两指位置。训练读冻结首帧 VAE 缓存 [B,16,1,28,56] 与冻结 UMT5 文本缓存。见 `U/scripts/precompute_latents.py:88–98`、`loopskip/wam/observations.py:73–97`、[缓存散列](checks/cache_hashes.json)。|
|动作噪声|`U/src/loopedwam/data/plans.py:130–138`、`M/elastic.py:257–258` 固定 32。训练 `window_noise` 每窗直接生成 [8,7]，批形状 [B,8,7]。评测 `src/inference.py::initial_noise` 每次以 CPU 种子 42 生成 [1,H,7] 后按槽复制，无去均值。|
|注意力和位置|`M/elastic.py:159,167` 默认展开 32 行。训练 `Policy.prefill` 与推理 `Resident.steps` 分别显式使用 H。单帧共 392 个视觉 token，动作读 392+8 个键，动作掩码 [8,400]。文本 128 加本体 1，动作交叉注意力掩码 [B,8,129]。RoPE 从第 0 位开始，`M/action_dit.py:97–109` 按序列长度切频率表，训练传 8，推理 `M/elastic.py:178` 传 z 的实际长度。输出头逐 token 512→7。|
|反归一化和执行|`Resident.plan` 在 N 次完整 Euler 更新后反归一化，再由评测适配器把最后一维转为夹爪命令。H8 预测和执行均 8 步。官方对照保留 H=32，分别执行前 10 或 8 步。H8 路径不调用上游固定 32 的窗口、噪声或掩码构造函数。|

## 原生 d 目标与无教师适配

`M/elastic.py:46–55,169–180,233–246` 中步长 d 为正数 1/N，与轨迹时间 τ 不同。条件层将 d 的 32 维正弦余弦位置编码经 32→128→3072 的 SiLU 网络转为 6×512，加到 `1000τ` 的动作时间调制上。动作调度器 shift=1，τ 从 1 到 0，更新方向为 `z ← z−d·v`。R06 的 `Agent/R06/src/model06.py:180,207–223` 训练时默认 d=0，推理时显式 d=1/N。

上游有正步长训练，但三个正步长监督项都依赖冻结教师。`M/elastic.py:25–28,88–116,182–231` 和 `U/configs/libero/elastic.yaml` 的原生损失为
`L = L_local + 0.5 L_end + 0.1 L_grip + 0.5 L_anchor`。
其中 local 是学生速度对教师 10 步网格上相应区间平均速度的掩码 MSE，跨 N 步平均。end 为执行前缀上学生与教师终点的 MSE，LIBERO 默认前缀 10。grip 为 `softplus(−5·σ_teacher·(1−2g_student))` 的均值，教师命令非负时 σ 取 +1，否则取 −1。anchor 为满深度 d=0 示范 FM。原始入口还冻结视觉与本体。直接调用它会违反本轮禁用教师蒸馏及要求视觉可训的约束。

`src/model08.py::Policy.forward` 保留四项系数，替换依赖教师的监督来源。令 a 为归一化示范，ε 为独立高斯噪声，`z=(1−τ)a+τε`。每个完整微批按随机排列取 75% 做 d=0 FM，τ 均匀，目标为 ε−a，以 `M/scheduler.py::training_weight(1000τ)` 加权。余下 25% 等概率抽取 N∈{8,5,4,2}，d=1/N，τ 在 {d,2d,…,1} 上均匀取值。用当前参数且关闭目标梯度计算

- `v₁ = v(z,τ,d/2)`，`v₂ = v(z−d·v₁/2, τ−d/2, d/2)`。
- `L_local = MSE_mask(v(z,τ,d), stop_gradient((v₁+v₂)/2))`。
- 仅在 τ=d 的末个宏步，令 `ŷ=z−d·v(z,τ,d)`，用真实示范计算 `L_end=MSE_mask(ŷ,a)` 和 `L_grip=mean_mask(softplus(−5·sign(a₇)·ŷ₇))`。末维为归一化夹爪，命令等于其负值，示范与预测的两个负号相消。
- 自洽样本计 `loss_sc=L_local+1[τ=d]·(0.5 L_end+0.1 L_grip)`，FM 样本计 `0.5·loss_fm`。所有项排除 padding，按有效样本汇总。N=2 和 N=5 分别在 d=0.5、0.2 的实际推理网格上获得直接训练。无视频生成目标、额外教师或路由分支。

以上为源代码与数据接口审计。正式训练还受设备状态、八卡实测和跨进程断点回归门禁约束。


## R08 实现与门禁

本轮从实测 SHA 对应的官方 policy.pt 中严格载入 mot、student_action、proprio_encoder 与 step_condition。src/gate0.py 用同一张量经 EMA 导出路径反查全部键和值。两个专家各 12 个物理块，3 个前置块、6 个共享核心块循环 4 次、3 个尾块，30 个视觉 KV 槽分别供 30 个动作层读取。架构与权重不做复制展开，唯一参数组边界是 mot.mixtures.video.* 峰值 2e-5，其余峰值 1e-4。动作目标对视觉最后一个 K/V 之后的计算及视频输出头没有监督信号，保留所有参数和 DDP 零梯度连接，不增加视频损失。VAE、UMT5 仅用已核验哈希的冻结缓存，推理 VAE 在线计算。

CSV 分项分别按两类有效样本数取均值。

探针从每项任务的两个不同示范中固定抽取窗口，按执行端同样的 42 号初噪声完成 N=5、2 的全 ODE，在反归一化后按物理量统计连续 L1/MSE，夹爪在二值化前计误差。探针来自训练集，不用于挑选权重。

### 视觉梯度检查点

在正式训练前按用户补充要求启用 `use_gradient_checkpointing=true`。原生通用 MoT 的后处理读取该标志，R08 直接调用 LoopMoT 的张量接口，需在视觉预填充显式接入。只在训练时对第 3、6、9、…、30 个视觉虚拟层调用非重入 torch.utils.checkpoint，返回相同的输出与对应的 K/V，反向按需重算。不会改变前向层数、共享关系、输入张量、动作侧或评测。若显存不足，容量探测可将间隔从 3 改为 1，再减小微批。实际间隔和被重算的层见 checks/training_config.json、checks/checkpoint_gate.json。先前未重计算的门禁原件归档在 checks/no_recompute/，两组测试权重均不会用于正式训练。
