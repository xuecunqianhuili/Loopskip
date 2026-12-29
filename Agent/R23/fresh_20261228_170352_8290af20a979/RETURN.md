# R23 RoboTwin 2.0 运行回执

截至北京时间 2026-12-29T00:10:42+08:00，原生工程局 2，harness 工程局 6。其中 clean 和 randomized 各有一对直连与服务对照，另有同清单的 4 个吞吐复测终局。工程局未进入训练或开发确认。

首个框架终局为 **click_bell / clean**，种子 23000000，指令 “Direct the right arm to click the blue bell with glossy finish's top.”。实际规划 3 次，执行 55 步，第 55 步以 eval_success 终止，成功位 1，含建场墙钟 167.037 秒。
评测 ID 为 `R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e`，shard 0/1，服务 PID 2024374，推理卡 `GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2`，渲染卡 `GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a`。
逐步原件在 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/controls.jsonl`，环境轨迹在 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/sim_steps.jsonl`。同目录含 result.json、requests.jsonl、plans 下每次原始观测、动作包及输入张量。

| 设置 | 场景种子 | 入口 | 规划 / 控制 | 原生终止 | 墙钟秒 | 跨端核对 |
|---|---:|---|---:|---|---:|---|
| clean | 23000000 | native | 3 / 55 | eval_success | 166.613 | 逐字段相同 |
| clean | 23000000 | harness | 3 / 55 | eval_success | 167.037 | 逐字段相同 |
| randomized | 23010000 | native | 3 / 55 | eval_success | 128.023 | 逐字段相同 |
| randomized | 23010000 | harness | 3 / 55 | eval_success | 158.600 | 逐字段相同 |

| 环境 / 副本 / 分片 / batch | 有效局 | 局/小时 | 建场均值秒 | 排队均值毫秒 | 总显存峰值采样 MiB | 异常 |
|---|---|---:|---:|---:|---:|---:|
| 1 / 1 / 1 / 1 | 2 | 35.34 | 74.01 | 0.19 | 10144 | 0 |
| 2 / 1 / 2 / 1 | 2 | 34.74 | 150.23 | 749.47 | 15570 | 0 |

两分片共享服务 PID 2906142，两个环境的原生 take_action 同时执行 60 段共 5.159 秒。经同进程连续重置验证，前一局剩下的 17 条可执行动作未进入下一局。两局含冷启动的吞吐样本未显示提速。双环境首帧同步等待计入墙钟。详见 [闭环与并发核验](checks/harness.md) 和 [重置核验](checks/sim_reset.json)。

## Dev200 配对结果

本轮 `R23_20261228_170352_8290af20a979` 在 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979` 完成 400 个开发评测原生终局，共 4,335 次规划、98,948 个控制步。已逐项核对 200 对初态、任务、设置、种子、指令、相机及噪声。200/200 对首个路由特征摘要相同。

|设置|有效对|Fixed42|Adaptive|Adaptive W/L/T|净胜|差值及配对 95% 区间，百分点|双侧精确 McNemar p|
|---|---:|---:|---:|---:|---:|---:|---:|
|clean|100|93/100 (93.0%)|96/100 (96.0%)|3/0/97|+3|+3.00 [0.00, 7.00]|0.25|
|randomized|100|88/100 (88.0%)|87/100 (87.0%)|5/6/89|-1|-1.00 [-7.00, 4.00]|1|
|overall|200|181/200 (90.5%)|183/200 (91.5%)|8/6/186|+2|+1.00 [-2.00, 4.00]|0.790527|

W 表示仅 Adaptive 成功，L 表示仅 Fixed42 成功，T 包括双成功和双失败。差值按 Adaptive 减 Fixed42 计算。配对区间以任务为单位有放回重采样 20,000 次，保留同任务下两种设置和场景配对，取差值的第 2.5 和 97.5 百分位。没有不一致对时精确双侧检验记为 1。JSON 另列基于独立场景对假设的保守区间，以两个分别为 97.5% 的 Clopper–Pearson 区间约束不一致率和不一致对中的胜率。

**本轮无法确认在配平预算下提高了闭环成功率。** Adaptive 在 clean 多成功 3 局，在 randomized 少成功 1 局。总体多成功 2 局，即 +1.0 个百分点。两者共同成功 175 局、共同失败 11 局，仅 14 对结果不同。配对区间包含零，精确双侧 McNemar p=0.7905。补充审计的一对为双方均成功，对 W/L 和净胜没有贡献。

Adaptive 每次规划比 42 多调用 0.1924，超过允许偏差 0.10。其每局累计调用均值较低，主要因为规划总次数由 2,214 降至 2,121。局长和终止时刻会影响该数值，不能据此推断独立推理更快。Adaptive 在 189 局中发生过预算切换，使用了三个档位。两策略都共用同一底座和选块器，且没有独立随机预算对照，结论仅限这两个封存策略在本轮开发清单上的比较。

### 计算量与局内切换

|设置|策略|实际规划|39 / 42 / 45 占比|换档次数 / 相邻规划|发生换档局数 / 多次规划局数|每次规划调用|每局调用均值|累计调用|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|clean|Fixed42|1044|0.00% / 100.00% / 0.00%|0/944|0/100|42.0000|438.48|43848|
|clean|Adaptive|976|11.99% / 65.16% / 22.85%|351/876|94/100|42.3258|413.10|41310|
|randomized|Fixed42|1170|0.00% / 100.00% / 0.00%|0/1070|0/100|42.0000|491.40|49140|
|randomized|Adaptive|1145|17.64% / 62.10% / 20.26%|321/1045|95/100|42.0786|481.80|48180|
|overall|Fixed42|2214|0.00% / 100.00% / 0.00%|0/2014|0/200|42.0000|464.94|92988|
|overall|Adaptive|2121|15.04% / 63.51% / 21.45%|672/1921|189/200|42.1924|447.45|89490|

调用数按实际执行的两个去噪步原槽逐项相加。各档位的分母为活跃请求数，换档只统计同一局内相邻规划。

* clean 的 Adaptive 平均调用相对 42 偏差为 +0.3258，超出 ±0.10，预算未配平。两策略实测初态完全相同的场景有 100/100。
* randomized 的 Adaptive 平均调用相对 42 偏差为 +0.0786，落入 ±0.10 范围。两策略实测初态完全相同的场景有 100/100。
* overall 的 Adaptive 平均调用相对 42 偏差为 +0.1924，超出 ±0.10，预算未配平。两策略实测初态完全相同的场景有 200/200。

- Fixed42 共执行 50,584 个控制步，2,214 次规划，按 39、42、45 顺序的真实档位次数为 0、2,214、0。Gate 通过 138 次，局内实际路径改变 143 次，每局累计调用的中位数为 294.0。
- Adaptive 共执行 48,364 个控制步，2,121 次规划，按 39、42、45 顺序的真实档位次数为 319、1,347、455。Gate 通过 129 次，局内实际路径改变 800 次，每局累计调用的中位数为 297.0。

**独立 B1 为 B1_PENDING，合格样本 0。** [同卡交错测量预检](checks/b1_attempt01.json) 时观察到外部显存预留变化。两组进程全部退出后，[三次 NVML 复测](checks/b1_final_availability.json) 均观察到 8 张卡上有外部活跃计算。下表中的服务耗时包含共享设备负载，不能作为独立延迟或模型加速比。

### 评测吞吐与恢复

每组 5 个逻辑分片、2 个 B1 推理服务，实际环境进程随共享资源动态增减。按首个有效局开始到最后一个有效局结束计时，包含区间内的等待、退让和原键恢复。显存为同轮完成有效局的进程采样峰值。

|策略|有效局|并发有效局峰值|墙钟秒|有效局/小时|建场均值秒|排队均值毫秒|服务均值毫秒|环境 / 服务单进程峰值 MiB|框架异常 / 未提交尝试|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Fixed42|200|5|6528.1|110.29|37.92|39.22|486.55|16830 / 4334|66 / 7|
|Adaptive|200|5|9941.7|72.42|39.22|36.42|553.24|15818 / 4334|42 / 11|

所有框架异常均为策略请求之前的建场异常。未提交尝试包括共享资源退让时中断且未到终局的局。逐项清单见 [独立重算及异常目录](checks/recount.json)。没有对任何已达原生终局的键再抽样。Fixed42 的一个原键在 13 次专家失败后，先按原建场进程次序复建 7 个筛选候选，再进入原签名分片，详见 [记录](logs/priming.jsonl)。前序候选没有策略请求，未计分。

**399 局按原录制规则通过，1 局按原生终局补充审计。** Adaptive 的 `dev.place_burger_fries.clean.53580001` 在第 220 步原生成功。服务完成 10 次请求、420 次动作块调用。让卡导致进程在框架写库前收到 SIGTERM。原仿真日志缺少 closed，服务最终 result 为空。保留这两份原件，未重跑。用全部 220 条控制、仿真步、动作包、边界观测与原生终局复核后，经 EpisodeRecorder 恢复该条和队列完成位。试写库与提交时摘要一致。此局采用原生 setup_s 和最后控制结束时刻，框架收尾耗时未知。原生墙钟 66.1704 秒。[恢复凭证](checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82/proof.json)、[恢复前数据库](checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82/before.sqlite)、[原始事件](records/R23_20261228_170352_8290af20a979_dev_Adaptive/episodes/104d6901-8a0c-4722-9112-a7464e054d82/sim_events.jsonl)、[补充审核差异](checks/audit_extension.diff)。

### 逐局原件与独立复算

[逐局 CSV](checks/recount.csv) 包含每局目录、sid、eid、终止原因、累计调用和逐请求路径。[成对原件索引及统计](checks/dev200.json) 含每个键的两组结果、服务调用、原槽、特征与噪声摘要。[配对报告](checks/dev200.md) 含直接复算命令。每个 episode 目录的 controls.jsonl 和 sim_steps.jsonl 对应逐步控制，requests.jsonl 与 service_requests.jsonl 对应两端请求，plans/NNNN 中存放原生输入、动作包和模型张量。

- Fixed42 使用 `R23_20261228_170352_8290af20a979_dev_Fixed42`。[分片目录](records/R23_20261228_170352_8290af20a979_dev_Fixed42/episodes) 和 [框架数据库](records/R23_20261228_170352_8290af20a979_dev_Fixed42/recording-R23_20261228_170352_8290af20a979_dev_Fixed42.sqlite)。
- Adaptive 使用 `R23_20261228_170352_8290af20a979_dev_Adaptive`。[分片目录](records/R23_20261228_170352_8290af20a979_dev_Adaptive/episodes) 和 [框架数据库](records/R23_20261228_170352_8290af20a979_dev_Adaptive/recording-R23_20261228_170352_8290af20a979_dev_Adaptive.sqlite)。

协议摘要为 `8eca59fb01e0c6685d6b8314cb45195c9c68a27d2014b2f3750bd5b8f728b9b4`，最终运行封存清单摘要为 `4d293338700ccd78d2e7c644cc4596e3677842f6c6952ce52ed2055d888d29e2`。逐请求核验入口为 [paired_recovered.py](checks/paired_recovered.py)，仅上述一个 eid 使用 [补充规则](checks/recording_exception.py)。独立计数入口为 [recount.py](checks/recount.py)。其输入直接来自原生事件和物理块记录，并独立核对 McNemar、唯一终局与预算。

## 模型、环境与实际调用

本轮使用 [LoopedWAM](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341) 的官方 RoboTwin 入口和评测补丁、[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/bf44be51cf5717a5595ce59447f2cf5263d2aa95)、[作者权重](https://huggingface.co/anhdao69/LoopedWAM/tree/79fd79721b80dead1a38fca88183164d81d02d54/robotwin50/LoopedWAM-E) 及 [RoboTwin 公开数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186)。上游代码、依赖与文件索引见 [协议](plans/protocol.json)、[仿真](plans/sim.json)、[运行环境](plans/environment.txt) 和 [模型校验](plans/policy.sha256)。RoboTwin 使用 LoopedWAM 的 `experiments/robotwin/robotwin_eval.patch`。独立 Python 3.10 使用基础 PyTorch 2.11.0+cu128，cuRobo 按 sm80 编译。环境加载路径保存在每局 sim_modules.json，服务路径和参数保存在各次 job 同目录 loaded 文件及 [首轮加载检查](checks/policy_smoke.log)。

- 官方弹性学生的 338 项参数和 step condition 的 4 项参数匹配，底座冻结，未叠加 LoRA。策略文件为 `weights/robotwin50/LoopedWAM-E/policy.pt`，SHA-256 为 `07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e`。同目录 dataset_stats.json 为 `7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095`。
- VAE、UMT5 与分词器使用独立存放的官方原件，按 [Wan 发布版](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) 核对。[文件摘要和绝对路径](plans/wan.sha256)。为适应共享显存，T5 嵌入在 CPU 查表，各层流式送入 CUDA 做 BF16 计算。原生对照和框架端均使用此加载方式。
- 显式指定 `--action-loops 4 --steps 2`，覆盖脚本默认的 10 步，每步 d=0.5。每次只做一次视觉预填充。原生 RGB 经 PIL 双线性缩放，头部 320×256，左、右腕各 160×128，按上整幅、下左右拼至 [3,384,320]。沿用作者 BF16 和归一化次序。两种设置均用环境实际 unseen 指令，按 DEFAULT_PROMPT 格式化一次。CPU 每次重建 seed 42 的 FP32 [1,32,14] 噪声，和场景种子分离。
- 读取 joint_action.vector，执行 14 维绝对 qpos，保留左右臂与连续夹爪、官方 Z-score 和截断、反归一化。32 步动作包在环境端最多执行前 24 步，逐步控制并检查原生成功和逐任务上限。仅在规划边界读取新三目图像和本体。首局控制边界为 0、24、48，最后只执行 7 步。保留原始观测和动作，关闭额外视频输出。[反馈、原槽与闭环时间证据](checks/harness.md)。
- 框架从 `/home/shared/RoboSIM/vla-evaluation-harness` 的提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8` 独立导出。使用真实 serve_background、PredictModelServer、Orchestrator、分片领取和 SQLite 录制。[版本](plans/harness.json) 与 [调用说明](checks/harness_api.md)。环境端保留作者专家筛选和二次建场。作者脚本没有重置 Python 文本洗牌的 RNG，本轮按场景种子隔离该 RNG，两个入口均核对最终指令。首次本机握手受继承代理影响，在建场前失败，通过本轮 NO_PROXY 修复。[首错](logs/harness_clean_a4371ac157.log) 与 [修复日志](logs/repairs.jsonl)。

## 训练、分叉与封版

[轨迹索引](raw/expanded.jsonl) 从公开示范原件新建，按任务与设置分层。每个任务和设置组合训练 4 条、隔离校准 1 条，共 400 和 100 条不同轨迹，分别形成 3,862 和 975 个窗口。步幅 24，长度 32，只对前 24 步有效动作计入 Z-score MSE。先用 [4 条小样本](checks/demo_pilot.json) 校验动作对齐、padding、反归一化并执行一次有效更新。原件经区间读取、CRC 和内容摘要核验。索引 SHA-256 为 `ad33dd7b8db2c95c0a463e842116d2d034be66b48f8a34513dc23d26d27782ae`。

[61 条路径实测](checks/policy_actual/validation.json) 覆盖 20 个 Fast、21 个 Standard、20 个 Slow，另核验 F60、P42 和 BS2-42。两步固定保留槽 0–2，分别追加选中块号加 2 的原槽与 21–29、9–29 的固定尾部。在线每次仅走一条路径。Selector 只接收当前视觉末层 V 均值 1536 维、有效文本均值 4096 维、归一化本体 14 维，统计量只用训练轨迹拟合。Gate 拒绝拆分时仍保留 U 供 39 和 45 使用。详见 [训练接口与损失](checks/policy_router.md)。

- [Fixed42](router/fixed/done.json) 更新 976 次，学习 20 种提案相对 P42 的对数误差收益。离线同窗复算 [35,923 条路径](checks/policy_labels_recomputed.json)。隔离窗 Gate 接受 59/975，平均对数收益 +0.001465，算术平均 MSE 为 0.002629，高于 P42 的 0.002392。该离线指标不能代替闭环成功率。
- [训练分叉审计](checks/training_forks.json) 覆盖 5 条独立母轨迹。初次 click_bell 后增加 handover_block 和 stack_blocks_two 的两种设置。重放前 24 步并核对状态、控制、指令、RNG 和观测，在第二次规划仅改变一次预算，随后各支按自身观测恢复相同 Fixed42。母轨迹和三分支共 20 个真实终局，另有 5 段前缀诊断。三支间成败不一致的母轨迹为 0，终局监督权重取 0。样本量和任务覆盖不足以估计同状态下预算的因果收益。
- [Adaptive](router/adaptive/done.json) 保持同一选块和 42 档规则，以同窗多预算示范误差训练 976 次，另有 [14,511 条路径复算](checks/policy_budget_labels_recomputed.json)。两阶段各更新 976 次，加上试训练 1 次，共 1,953 次。示范校准时三档为 233/509/233，平均 42。两阶段均独立重载复核 975 个校准决策。
- [独立整局校准](checks/cal20_audit.json) 用 20 局、201 个活跃请求和两个设置，3 个环境、3 个分片、1 个服务，B1。旧价格 0.140665 下实测三档 16/125/60，平均 42.6567。全局价格改为 0.4050813093781471，旧轨迹上的重算为 33/134/34，投影均值 42.0149。改变预算会改变后续观测，投影不能保证新策略实际均值。开发集结果未参与调价。
- [干净进程重载与动作核对](router/frozen/verified.json) 及 [冻结清单](runtime/final_seal.json) 绑定签名 `b019ace2f0b9cc9d88377b23ab84e2f62521cd464e34564a9b1279fab80b1ac3`。[Fixed42 权重](router/frozen/Fixed42.pt) 的 SHA-256 为 `f8bfd695421a0017eda89c406d9550d3298ee364d90797a568e18ede73efdeb4`，[Adaptive 权重](router/frozen/Adaptive.pt) 为 `e4e1d377d7c00a039e2bc642b4a14e7670d521a1b9f3af4e03af02184b81f937`。

## 场景与复现

[场景审计](checks/scenes.md) 与 [全量复核](checks/audit_scene_all.json) 记录工程、训练、校准、Dev 的独立候选流。开发集按任务和设置预定顺序，从 341 个不同候选中接受 200 个，拒绝 141 个，另保留 4 次建场异常和同键重试。每个任务在两种设置各有两个有效初态。训练 5、校准 20 和开发 200 的 225 个场景互相隔离。[Dev200 清单](scenes/dev/manifest.json) 的 SHA-256 为 `e68c7c91e0402cc54ba7fa60f29631b79a6489ded6c19c55990065a44fa03108`。[候选及拒绝原件](scenes/dev/attempts.jsonl) 和 [实际噪声](scenes/dev/noise.fp32)。

[操作手册](plans/runbook.md) 给出首次启动、同轮续跑、训练、整局校准、全量复算和未来正式配置命令。末段的资源调度、异常恢复与完整复算命令见手册最后三节。首次工程命令为 `bash bin/control "$WORK" "$RUN_ID"`。开发中断时只在本轮窗口停止后使用 `bash bin/continue_dev "$WORK" "$RUN_ID"`。已完成的正常终局不重跑，不自动查找权重或清单。[工程启动记录](logs/commands.jsonl)、[阶段启动记录](logs/stages.jsonl)、[分片与设备调度](logs/pool.jsonl)、[进度](logs/progress.jsonl) 和 [每 19 分钟增量](logs/intervals.jsonl)。[正式配置](plans/formal.json) 和 [手动入口](bin/formal.py) 已准备，正式起始候选为 4,300,000。未派发万局正式评测。

## 工程原件绝对路径

- native_clean 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_clean_302552f079/engineering.click_bell.clean.23000000/result.json`。

- harness_clean 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/result.json`。

- native_randomized 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_randomized_e0de594ac1/engineering.click_bell.randomized.23010000/result.json`。

- harness_randomized 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/result.json`。

- eng_parallel 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_parallel/episodes/09ec30b7-4dcc-402e-a0f0-c2605146d4ce/result.json`。

- eng_parallel 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_parallel/episodes/c05d534c-70aa-4caf-92c5-27e00f38268e/result.json`。

- eng_single 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_single/episodes/57f2f89b-999b-42a0-a3f2-8239f941f1ef/result.json`。

- eng_single 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_single/episodes/9cd3f0dd-e2a3-41e5-a9f5-831e1bf0b194/result.json`。
