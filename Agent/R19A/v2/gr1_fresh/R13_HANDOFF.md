# R19A · GR1 全新闭环从零计数

2026-12-27 北京时间 15:46:58，旧账本在安全边界封存。P42 已有 326 局，BS2-42 已有 319 局，F60 含历史复核的 264 局，共 909 局。本轮计入 0 局。仅运行 RoboCasa-GR1 官方 E，四条路径各 1,200 局。RoboTwin 已暂停。下方历史接手记录只用于追溯来源和原始协议。

[封存凭据](../control/previous_gr1/closed.json) · [旧轮验签](../control/previous_gr1/verified.json) · [新轮版本](control/RELEASE.json) · [最新进度](RETURN.md)

---

# R19A v2 接手记录

2026-12-26 北京时间 22:44 开始现场复查。唯一工作范围为两域的官方 LoopedWAM-E，N=2、d=0.5、H=32，四轮视觉和每次规划独立的视觉前向。版本清单在 [scope.json](../control/scope.json)。

|域|合法历史成绩|待新增|本轮范围|
|---|---:|---:|---|
|RoboTwin-Dev200|0|800|每路 clean 100、randomized 100，研发子集|
|RoboCasa-GR1|264|4,536|E-F60 补 936，P42、BS2-42、U36 各 1,200|
|合计|264|5,336|5,600|

## 停派与接管

[原总控身份](../control/retired.json)绑定旧 A 的 PID 1914583、启动时间、程序参数、进程启动计数与工作目录。旧总控的锁和进程树确认无在途工人、无活跃单局后，22:45:20 停止该总控。旧 supervisor、tick 和作业入口禁止直接启动，旧复跑入口转接 v2。上级 [UUID 锁目录](../../control/gpu_locks) 原样保留。新总控只允许官方 E 和无策略的专家筛选。没有接管旧训练、F10850 或其他额外任务。

R13B [收尾记录](../../../R13B/RETURN.md)、[状态](../../../R13B/STATUS.json)及 [GPU 释放快照](../../../R13B/shared/closeout_20261226_2227/stopped.json)与实际进程相符。旧总控不再派发。[物理卡与进程](../control/first.json)、[进程命令和启动时间](../control/first_jobs.txt)、[GPU 原始快照](../control/first_gpu.xml)保留首次核查证据。GPU 处于 Default 计算模式，有其他负载，独占 B1 单独排队。共享时必须保留安全余量，逐卡核对 B 的状态及锁。首个实际作业为卡 6 的 GR1 门禁，监督 PID 2489066，完整记录见 [事件日志](../logs/job_events.jsonl)。

## 来源与签名

官方代码位于 third_git/LoopedWAM，提交 51aac2536c4857275a66f0229ad02a1351a5c341。模型 revision 为 79fd79721b80dead1a38fca88183164d81d02d54。权重与统计量见 [签名](../signatures/weights.json)及 [R13A 官方文件清单](../../../R13A/weights/SHA256SUMS)。每域只使用下表一套原版权重，部署路径为 Agent/R13A/weights/ 下的对应目录。

|子目录|policy.pt SHA256|dataset_stats.json SHA256|
|---|---|---|
|robotwin50/LoopedWAM-E|07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e|7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095|
|robocasa_gr1/LoopedWAM-E|1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932|4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544|

沿用 [R13A 适配](../../../R13A/RETURN.md)、[官方策略](../../../R13A/src/policy13.py)、[原生对照](../../../R13A/src/policy_audit.py)、[仿真桥](../../../R13A/src/bridge.py)和 R13A/env 下只读模拟器。R13B 的原 Fastpath 固定 C 路。仅复用锁定的 NativeB1 服务和 UltraFast 驱动，后端签名 31be4ec1d8187e1aaad34688cb745a015300a699a4f03739070c987394a24ef3。每域、路径、权重、批大小和动作维度重新捕获。每次规划重新注入当前图像、状态、文本与原生 seed 42 噪声。各 UUID 通过独立实机门禁后再计分。实测证据落在 checks/ 各域目录。

## GR1

原 [微波炉漂移诊断](../../../R13B/robocasa_gr1/review/gr1_scene_003_001.md)、[差异图与复核](../../gr1_render/RENDER.md)表明 003-001 在零动作重绘中即有差异。沿用 [修复版](../../../R13B/robocasa_gr1/official_e_fp32/RETURN.md)与[锁定协议](../robocasa_gr1/protocol.json)，协议 SHA256 为 30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658，E 签名 0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085。复用有序方盒、4×MSAA、RGBA32F 中间颜色缓冲与原生读回，保留材质、几何、相机与控制语义。设备 2 排除。旧 E 106 局和旧 F 结果不合并。

[停机验签](../../gr1_render/audited_suspension.json)、[264 条前缀](../../gr1_render/partial-F60.jsonl)及 [v2 重新核对](../logs/gpu_preflight.log)逐个绑定完整首帧、任务、初态、指令、控制轨迹与物理设备。前缀 SHA256 为 21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a。8 个仅有首帧的身份仍待补。24 任务各 50 个 reset，环境 seed 0，29 维原生控制，每次执行前 12 步，720 步上限，任一步官方 reward 大于零计成功。

## RoboTwin-Dev200

首查 Agent/R13B/robotwin/dev200_v1/ 不存在，旧 A 仅有任务和序号骨架。A 在 [v2 唯一清单目录](../robotwin/dev200_v1/)按 [原生候选流](../../../R13B/robotwin/recovery/eval_lease/native_twin.py) 补筛。沿用环境 seed 42、每任务模式独立的指令随机流、unseen、专家可解、原控制上限、原生 32/24。首轮核验可复用 adjust_bottle clean 的两个有序筛选场景。旧 283 条 F 受指令漂移影响，不作 E 分数或抽样依据。完整清单验签才开放所有 200 个键，每组先做首个场景，第二轮补同组第二个。评测按 P42 与 BS2-42 交错，再补 F60、U36。筛选进度与证据见 [专家进度](../robotwin/progress.json)和 [筛选目录](../robotwin/dev200_v1/screen/)。

## 现场复核与新增约束

物理 6 与物理 1 两台 GR1 实例分别做了微波炉 003-001 冷启动，每台两次各 96 次重绘。两台的原生及加速路径记录仅设备和时间不同，原始证据见 [GR1 设备校验](../checks/robocasa_gr1/gates/)。第一个尝试在物理 6 完成 P42 和 BS2-42 各两局。23 点前外部显存负载增长使下一分片中断，当时没有新局提交。原始日志和准入快照见 [作业历史](../control/history/) 及 [显存退让](../control/pressure/)。同卡额外保留 4,096 MiB，连续故障会继续提高余量。资源不足时不占卡排队。

[官方 PromptEncoder](../../../../third_git/LoopedWAM/src/loopedwam/data/text.py) 的默认行为是复用同一字符串的文本向量。为严格执行 v2 的跨请求限制，整批首四局已[归档排除](../checks/robocasa_gr1/initial_native_prompt/excluded.json)。原始候选身份、首帧及轨迹保留。新正式入口 [request19.py](../src/request19.py) 禁止外部文本缓存，每次规划重新调用原生 T5 并清空字典，记录每个请求的调用次数和实现 SHA256。图只复用计算结构，不复用上次请求的输入或 K/V。每台设备先核对[相同真实输入的指令、张量及控制](../checks/robocasa_gr1/request_gates/)。B1 含每次实际 T5 编码和前后同步，不使用预填指令。

R13 原始 264 条 E-F60 按历史记录单列。仅当其全部 40 条不同指令分别独立编码两次，文本向量和掩码都逐字节一致，且逐局原始签名、场景、命令和加速协议相符时，允许复用成功标记。历史服务的原生文本记忆和历史耗时不作为本轮速度依据。[文本复核证据](../checks/robocasa_gr1/static_instruction_equivalence.json)和[复核入口](../src/verify19.py)可独立查验。

RoboTwin 的候选组 001–003 生成时，SAPIEN 在物理 0 额外创建了 6 MiB 的图形上下文。排查经过及物理 4 完整首帧复放见 [设备隔离说明](../robotwin/README.md)。每个后续仿真子进程只可访问租用卡的设备节点。跨卡上策略须先通过相同输入的门禁，所有候选均复验初态及实际指令。

## 复跑与恢复

在服务器执行以下命令即可查看、复验或接续。各命令均不改变 R13 和 B 的状态。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/v2
./reproduce_commands.sh inspect
./reproduce_commands.sh history
./reproduce_commands.sh verify
./reproduce_commands.sh test
./reproduce_commands.sh resume
```

`verify` 用 CPU 只读核对原始来源、场景、两域设备、已落盘逐局、队列缺口及验收文件。`test` 额外在私有临时目录执行断点、场景、统计、计时和归档负例，合成数据不参与评测。`resume` 在同一总控存活时只唤醒一次检查。原总控已退出且未完成时，依据不可变提交和存活租约继续，无需手动指定卡或分片。故障记录见 [incidents](../control/incidents/)，确定性校验失败会在 [blocked](../control/blocked/) 挡住该阶段，先解决记录中的具体差异并复验。所有锁文件保留。

[第一轮 CPU 重读](../logs/prefix_verification.json)确认了历史 264 局，包含 40 条不同指令与 80 次实编码。[重新提交 000-000 后的复验](../logs/verified_first_fresh.json)验证了 60 次新请求的 T5 计数和控制命令。独立计时入口见 [B1 说明](../latency/README.md)。渲染修复细节及资产验签见 [GR1](../robocasa_gr1/README.md)，场景筛选见 [RoboTwin-Dev200](../robotwin/README.md)，推断方法见 [统计说明](../analysis19/README.md)。

## 2026-12-27 现场续接

RoboTwin 的 open_microwave clean 在 00:26 触发原生初态摘要相同的保护。14:41 从相同候选流恢复，验证原两场微波炉位置相差 2.69 cm，三路首帧均不同。未更换种子或指令。原始 65 条记录验签不变。[复核与清单绑定](../robotwin/README.md) · [原始位姿与摘要](../robotwin/checks/pose_update/verification.json)

原进度监控只看两个基准中较新的提交，GR1 持续推进掩盖了 RoboTwin 的暂停。现分别记录每域最近一次提交、有效筛选证据和 15 分钟停滞。已将该段 51,302.5 秒中断从资源等待估计中分离，保留[修正前数值与重算记录](../control/screen_interruption.json)。原总控持续运行，未另起总控。
