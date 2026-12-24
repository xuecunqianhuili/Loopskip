# R10 续训代码和取证说明

## 资产与边界

初次盘点时本目录尚未创建。签名见 [identity.json](../plans/identity.json)，代码、数据顺序与门禁输入的哈希见 [manifest.json](../plans/manifest.json)。原 R09 签名见 [原任务](../../R09/plans/manifest.json)。本目录沿用 R09 的训练环境 loopskip 和闭环环境 easywam，独立设置 TMPDIR、各缓存、LIBERO 配置、离线模式和进程组。资源申请与端口记录分别在 [admission.jsonl](../logs/admission.jsonl)、[commands.jsonl](../logs/commands.jsonl) 与 [资源说明](../plans/resources.json)。八卡允许与其他进程共享。每个新训练 rank 只预留一次，根据 G2 单卡实测预留增加 0.16 GiB DDP 缓冲和 6.5 GiB 安全余量。启用八卡 16×1 后固定拓扑。闭环新增进程每卡要求空闲 12 GiB，沿用 UUID 和 EGL 映射。

主仓库提交为 `2118c4f910db61467660294d6a869f0e228e1e58`，LoopedWAM 为 `51aac2536c4857275a66f0229ad02a1351a5c341`，harness 为 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。执行前对三者检查了已跟踪的 diff，均为空。[环境清单](../checks/environment.json) 包含依赖、运行入口、R09 的训练和评测源码、原始命令与报告的校验和。训练资产采用 [asset09.py](../src/asset09.py#L6) 对照 R08 已签名清单逐文件读取，包含逐帧缓存、窗口和编码器，文件名 [future_sources.json](../checks/future_sources.json) 沿用了 R09 的命名。正式训练不读取任何未来特征文件。

R09-C 是控制组，R09-F 是允许未来损失反传的实验组。R10 仅恢复 C。C3 的独立部署文件为 [C_ep3_merged.pt](../../R09/weights/C_ep3_merged.pt)。训练直接从未合并的 [step_06510.pt](../../R09/checkpoints/C/step_06510.pt) 恢复。R08 的 H8 第 30 轮 EMA 只提供冻结底座。复核 R09 的 [报告](../../R09/RETURN.md)、[运行状态](../../R09/STATUS.json)、[完成回执](../../R09/checks/final_validation.json)、[启动脚本](../../R09/reproduce_commands.sh) 与 [合并映射](../../R09/checks/merge_C.json)。[core10.py 第 10 至 55 行](../src/core10.py#L10) 校验初始状态和所选组别，恢复 6 个动作核心块各 4 个物理投影，直接用在线 A、B 构造适配器。只在 G2 旧 C 沙箱中恢复旧头。第 58 至 82 行恢复唯一策略优化器和 EMA，比较哈希，按参数对象逐一核对。

## 主损失和辅助隔离

[原策略第 136 至 171 行](../../R09/src/policy09.py#L136) 与 [本轮副本](../src/policy09.py#L136) 逐字节一致。每卡 16 个位置前 4 个按正步长自洽，余下 12 个按 d=0 的示范 FM。正步长从 1/8、1/5、1/4、1/2 等概率抽取，先得到所在网格的右端点。两次半步使用同一个在线模型带 LoRA，均在 no_grad 内，均值为自洽目标。示范 FM 目标是噪声减去动作，保留 R09 的原生时刻权重。自洽的末端和夹爪项仅在跨至零时刻生效，系数 0.5、0.1。示范项整体系数 0.5，局部自洽系数 1。保留动作 padding 掩码和有效窗口计数。没有额外的视频生成监督。梯度路径参见 [混合注意力重计算](../src/policy09.py#L83) 和 [主损失入口](../src/core10.py#L53)。

R09 的 [train09.py 第 52 行](../../R09/src/train09.py#L52) 在固定训练窗口计算梯度比时调用 [gates09.py 第 93 至 106 行](../../R09/src/gates09.py#L93)。该诊断显式使用 F 图，比较假如开放未来监督可产生的梯度。实际 C 在 [policy09.py 第 203 行](../../R09/src/policy09.py#L203) 断开 h4，原 [state09.py 第 63 至 90 行](../../R09/src/state09.py#L63) 将头和策略分别裁剪并交给不同优化器。[sampling09.py 第 9 至 11 行](../../R09/src/sampling09.py#L9) 以独立 CPU Generator 产生辅助噪声。R10 [隔离脚本第 25 至 100 行](../src/isolate10.py#L25) 从同一份 C3 原始状态按每个 rank 的相同样本比较带头与去头两条计算路径，逐层检查共享调用和冻结项。只在沙箱保留这一对照。

## 数据、复位和部署

四分片 40 任务、1,712 条示范、每轮 277,713 个有效起点，详见 [输入清单](../checks/inputs.json)。沿用 224×448 双视角拼接和 8 维本体，动作 7 维。原始 [数据入口](../src/data08.py#L78) 与 [窗口随机流](../src/data08.py#L108) 不变，动作及状态按官方 Min-Max。沿用 R09 的 [采样器](../../R09/src/sampling09.py#L16)，[stream10.py 第 10 至 45 行](../src/stream10.py#L10) 先重放并核对前三轮编号和正步长选择，再固化第 4 至 6 轮。各 rank 的输入哈希逐步验证。训练批次以所有 rank 的有效窗口总数 n 归一化，每 rank 在反向前乘 8/n，由 DDP 平均梯度。每轮最后 81 个真实窗口分为 60 个 FM 和 21 个自洽窗口，47 个占位不计损失。

[train10.py 第 21 至 87 行](../src/train10.py#L21) 处理初次恢复和重启，参数和优化器在包装 DDP 后再次核对，每个 rank 最后恢复随机流。第 88 行以后进行更新和原子存盘。[state09.py 第 10 至 36 行](../src/state09.py#L10) 在同盘写入临时文件、同步、重读和校验后发布。仅完成 JSON 标记的断点作为恢复入口。[restart10.py](../src/restart10.py) 用独立进程在写入中途退出，逐 rank 比较重启和连续运行的样本、噪声、梯度、更新、EMA、调度、RNG 和游标。[probe10.py](../src/probe10.py) 固定 80 个训练窗口并复位在线权重与 RNG。探针不决定终点。

[部署核验](deploy10.md) 给出 FP32 合并、别名和原生加载的逐层证据。[评测入口](../src/eval10.py#L343) 在独立重启和完整重复校验通过后才提交计分记录。每模型每种子固定 8 波各 4 个槽，32 个初态分别重跑两遍，共 64 次执行。每模型两个种子合计 64 对轨迹。自检不计入正式分数。原 R09 的 C3 记录仅在每种子复用核验和自检同时通过后计分。详见 [统计口径](statistics.md)。

## 运行入口

初始盘点和门禁按下列顺序执行。已存在的封签实验只运行后面的恢复入口。前置核验的 stdout 存放在本目录 logs 下。实际 torchrun 参数、随机端口和 CUDA 设备按每次调用记录，无需手工复用旧端口。

```bash
cd /home/jmguo/code/LooSkip/Agent/R10
source env.sh
"$TRAIN" src/asset09.py
"$TRAIN" src/stream10.py
"$TRAIN" src/core10.py
"$TRAIN" src/deploy10.py G1
"$TRAIN" src/launch10.py 16
"$EASY" src/eval10.py prepare
"$TRAIN" src/seal10.py
```

本次首发的训练驱动和 C3 复核先独立启动，随后统一监控接管。恢复入口使用内核锁识别存活中的阶段，不重复训练。

```bash
nohup setsid --wait "$TRAIN" src/driver10.py </dev/null >>logs/driver.log 2>&1 &
nohup setsid --wait "$TRAIN" src/phase10.py G4_C3 "$EASY" src/eval10.py c3 </dev/null >>logs/phase.log 2>&1 &
nohup bash reproduce_commands.sh resume </dev/null >>logs/monitor.log 2>&1 &
```

续跑和验证从本轮目录调用。运行中可随时用 inspect 读取现场。若只需重新处理已完成的训练和闭环记录，应使用 verify。

```bash
bash reproduce_commands.sh inspect
bash reproduce_commands.sh resume
bash reproduce_commands.sh eval
bash reproduce_commands.sh verify
sha256sum --check weights.sha256
```

## 历史报告版本

G0 验收时的 R09 报告与总验收回执已按原始哈希保存在 [R09_snapshot/RETURN.md](R09_snapshot/RETURN.md) 和 [原回执](R09_snapshot/checks/final_validation.json)。续训及闭环数据生成完毕后，用户另行要求收束 R09 结论，R09 的正式报告和回执中的报告 SHA256 已同步更新。[工程复核](../src/engineering10.py) 仍以冻结清单中的旧哈希验证这两份快照，且逐字段比对当前回执，仅允许报告摘要随正文变化。原始结果、样本、代码、协议、权重和其他证据均按原签名复查。
