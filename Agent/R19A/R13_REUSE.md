# R19A 复用边界与运行目标

## 当前目标

北京时间 2026-12-26 22:33 起，RoboTwin 仅使用 **RoboTwin-Dev200 研发子集**。只读取 R13 发布的 `Agent/R13B/robotwin/dev200_v1/READY.json` 和 `manifest.jsonl`。R13 唯一负责生成和 F10850 计分。确认发布路径、协议签名、生成命令、清单哈希和 100 组 × 2 个原始场景后才锁定。[协议状态](handoff/robotwin.protocol.json)随验签更新。清单、初态或指令冲突会阻塞该域。小差距只能视作研发比较的方向性信号。

A 切换时未有 RoboTwin 在跑局、历史 E 得分、重试或计时。原万局状态、日志和分母见[停派归档](archive/robotwin_full_20261226/)，原协议另存于 robotwin/robotwin-r13-recovery-fb83105f33ca67e6-v1/。旧方案保持未完成，不可恢复。独立启动的总控与工人均须校验[永久目标](control/robotwin_goal.json)，只为已验签的清单调度。检查见[断点和进程恢复测试](checks/robotwin/queue.json)。

RoboTwin 首期使用[单服务锁](handoff/robotwin.concurrency.json)和物理 UUID 锁，核对其他服务进程，冲突时立即归还锁。每张候选卡先用真实 clean 与 randomized 场景做同卡冷启动复放和第二初态恢复，对照四路各步速度、原始槽和控制输出。仅对通过设备发放计分。每轮每组 P42、BS2-42 一对，全部任务及模式后补 F60、U36。首轮全部完成后才做下一初态。B1 只取每组第一初态的首个观测，整组交错计时，独占同卡。指标见 [RETURN.md](RETURN.md)。

## 首报时间线

2026-12-26 22:04 北京时间。工作树起点 c026b14。A 线首个常驻进程为 PID 1914583，独占 control/supervisor.lock，每 75 秒采样，首批资源及后续快照见 logs/resources.jsonl。首查 0–7 均有现有服务和其他用户八卡训练，未发现独立的 VAE 提前编码进程。A 优先 7、6，不占用运行中的 R13 卡。实时状态见 STATUS.json。此时尚无 R19A 新局。A 线只跟踪 R13 的现有总控。

## LIBERO

../R08/RETURN.md 里 32/10 是 N5，H8 属于另训权重。../R08B_32x10/results/{A0,A1}/episodes.jsonl 是官方 E、32/10、B4、N2 的 F60/U36 候选，各 2,000 条。逐波审计及三种占位模式实跑输出对照通过后才复用。P42 和 BS2-42 各缺 40×50，无法通过 R14B/C、R17 或 R18C 的后训练结果补齐。B1 用 R14C/checks/bench/observations.json 绑定的 120 个真实观测，历史计时不沿用。

## RoboTwin 2.0

../R13A/RETURN.md，checks/twin/407959e3… 为自检。../R13B/robotwin/review/instruction_drift.md 提示全局随机流造成第 5 条 unseen 指令分叉。原 283 局封存，均为后训练结果。../R13B/robotwin/recovery/RETURN.md、run/eval.json、logs/controller.log 与 plans/eval/45296157… 对应 PID 2961506。现场处于恢复门禁，0 条正式场景，不能把已定义的 100×100 布局当作已冻结初态。保留独立 Random(42) 生成器及原生 NumPy 流作为复建依据。原恢复目录已关闭。Dev200 E 可复用 0 局，四路各缺 clean 和 randomized 各 100 局。

## RoboCasa-GR1

../R13A/review/render_issue.json 与 ../R13B/robocasa_gr1/review/gr1_scene_003_001.md 保留原漂移。旧 E 的 106 局、旧 F 的 1,200 局不可并入新版。../R13B/robocasa_gr1/official_e_fp32/ 下 RETURN.md、run/baseline.json、eval/{sim_entry,precision}.py、plans/native_reset_keys.json 及 checks/eval 对应新 E-F60，签名 0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085。父进程 4030811，总控 4030817，监控 4030813。首轮只读重验通过 212/1,200，余 988 局由原总控执行，实时量见 gr1_render/verified.json。新协议沿用有序方盒、4×MSAA、RGBA32F 中间缓冲和原生读回。原渲染版本不兼容，GPU 2 无资格。其余三路各缺 24×50。

## 签名及运行时

三域依次使用 LoopedWAM 代码 51aac2536c4857275a66f0229ad02a1351a5c341，模型仓库 revision 79fd79721b80dead1a38fca88183164d81d02d54。路径、统计量、VAE 和实现哈希见 signatures/weights.json。../R13B/{robotwin,robocasa_gr1}/plans/{index,schedule,text}.json、checkpoints/latest.json 和 checks/merge.json 只作来源审计，指纹见 signatures/history.json。每域恰有一个 E。

|域|policy.pt SHA256|
|---|---|
|LIBERO|1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8|
|RoboTwin|07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e|
|GR1|1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932|

R13B 的 fastpath.py 固定 C、(4,4)、单请求。保留原生服务、驱动和原生外层，按域、权重、路径及输入形状重新捕获，不能加载历史图。LIBERO 保留 easywam、FP32 权重与 BF16 自动混合精度、关闭 WAM 图、固定 B4。R14B/C 的 Resident 锁定 F5 和 H8，只用于核对槽号。原生 elastic.action_core 在 Ka=2 时读 15–26，Ka=1 时读 21–26。H 均为 32，N=2，d=0.5，求解器 shift=1，CPU 发生器每请求重置 42。

## 22:28 封存后的接手及最新缺口

R13B 在北京时间 2026-12-26 22:28 主动结束两条原评测。已读取[停机凭据](../R13B/shared/closeout_20261226_2227/stopped.json)、两个 run/stop、run/stop_eval、总控和监控的 PAUSED 记录，独立复查 PID、进程树、GPU、锁，原评测均已停止。R13 的脚本、封存标记、结果和环境继续保持只读。旧总控不再承担余量。A 独立接续官方 E。原来计划共享的 GR1 后续 936 局现列入 A 新增目标。

|域|已核验可复用|A 本轮缺失|凭据|
|---|---:|---:|---|
|LIBERO|4,000|4,000|[E-F60](libero/results/F60/acceptance.json)、[E-U36](libero/results/U36/acceptance.json)、[稳定状态与观测](libero/scenes.json)|
|RoboTwin-Dev200|0|800|[协议状态](handoff/robotwin.protocol.json)、[场景约束](robotwin/README.md)，等待修复版签名场景|
|RoboCasa-GR1|264|4,536|[修复版门禁](gr1_render/v1/render_evidence.json)、[逐局核查](gr1_render/verified.json)、[缺失身份](results/robocasa_gr1/coverage_live.json)|
|合计|4,264|9,336|新总量 13,600 局|

LIBERO 两路各 500 波均通过原始提交、规划、占位和成功判定复核，精度、布局、初态及逻辑槽一致。两路各 1,933/2,000，Long 分别 461、453。A 新局仍须通过三套真实 B4 输入的 CUDA 对照。已有 120 组计时输入全部验签。R14B 用于计时的输入与闭环初态的对应差异见 [LIBERO 核查](libero/README.md)。

GR1 新版配置只纳入已提交的 [264 局](gr1_render/partial-F60.jsonl)，文件 SHA256 为 `21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a`。见[原总控停止证明](gr1_render/audited_suspension.json)。任务 0、1、2、3、4、5、6、7、8、17、19 的合法前缀长度分别为 48、50、33、50、8、6、15、3、9、34、8。余下 13 个任务从初态 0 开始。已保存场景但缺少提交的 8 个初态继续检查原场景摘要。启动时从种子 0 重新推进至对应 reset 序号。正式 E-F60 门禁后只派缺失身份，完整验收前不交付分数。不复用归档 CUDA 图，保留图驱动、服务、权重、模型、原始观测、预处理、精度和 B1 控制口径。硬件限已获修复版资质的 7 张卡。

RoboTwin 原恢复签名在 0/10,000 时停止。A 不启动任何 F 作业，不独立重筛专家种子。只加载锁定的 Dev200 场景。工程夹具仅用于 CPU 检查。等待期间继续其他域。

A 首个持久进程与资源策略不变。运行和借卡状态由 [STATUS.json](STATUS.json) 报告。[恢复入口](reproduce_commands.sh) 的 resume 复用总控锁，wake 立即复查。verify 在 CPU 复核官方签名、路径、锁、逐局和恢复点，test 运行合成故障及计时结构测试，cpu 重放三域无计分路径，audit 重新检查三套凭据。锁文件永久保留，错误留档于 control/incidents，未解决的非基础设施错误留在 control/blocked。
