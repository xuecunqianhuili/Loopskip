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
