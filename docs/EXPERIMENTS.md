# 实验协议与执行顺序

## 约定修正

1. 使用最终版 7 挡位，深度为 2/4/7/12/22/32/42。最大深度不是 48。
2. 不保证原稿的 2–8 小时训练时长、1.1× 训练开销、6–12× 加速或成功率增益。深度监督额外运行 Coda，必须实测。
3. K=1/2/4 是 Euler 步数消融；K=1 没有经过一步蒸馏，不能预设保持 K=4 的成功率。
4. 多层深度不等于完整 FLOPs（包含编码器、注意力 token 数和路由成本），Oracle selected depth 更不等于真实开销。
5. XSA 与 loop embedding、LoRA 分开开关。LoRA 是每个核心块第 2–4 环各自的低秩残差适配器，不宣称复现 TaH 的原始 LoRA 注入位置。
6. 1D 取固定零 t/零动作的 Prelude；简单从联合特征中删除 t 输入会泄漏 t。为保证公平需计入其多一次 Prelude 的成本。
7. ε 是**归一化速度场 MSE**单位，不是总 L2，也不是成功概率保证。Oracle 只是对教师一致性的代理上界。
8. 动作二阶差分和三阶差分分别报告，未标定控制变量单位与 dt 时，不称为机械臂真实物理 jerk。
9. 参数总数实际统计；Static-2/12 与 Static-42 训练预算均按 optimizer steps、全局 batch 和数据曝光对齐，同时报告训练计算开销。统一模型的七挡位不得与独立静态权重混淆。

## 两周任务表

| 时段 | 运行内容 | 可交付证据 |
|---|---|---|
| Day 1–2 | 四任务数据审计、状态→RGB、环境 reset/step、动作尺度和相机方向验证 | 输入样例、split/statistics、回放视频、环境版本 |
| Day 3–4 | 三 seed Static-2/12/42，K=4 | 四任务每任务 50 episode 的配对成功率与 CI |
| Day 5–7 | Elastic 七挡位、XSA/监督/蒸馏消融 | 统一权重的深度–成功率图；Gate 1 |
| Day 7–9 | 验证集 Oracle ε 扫描，真实 Oracle rollout | 深度节省与成功率差异；Gate 2 |
| Day 8–10 | 1D、2D、skip-only、loop-only Router；K=1/2/4 | 每任务/每 seed 表、混淆矩阵或直方图、路由准确率 |
| Day 10–12 | LIBERO Spatial+Long 主干及 Router | 20 任务、50 episode、长程视频和深度热图 |
| Day 13–14 | 独占 3090 编译计时、平滑度、配对统计 | 主表、成功率–延迟图、Gate 3 与负结果说明 |

`scripts/experiment_matrix.py` 生成命令清单。正式消融需保持数据划分、训练步数、batch、encoder、seed、K、replan 步数、环境版本一致；只改变被检验项。改变 Prelude/Coda 数后，深度为默认表加偏移，不沿用 2/42 标签。

## 数据与泄漏控制

状态实验四任务用各自的 `object` 信息，最多 53 维并 padding。RGB 输入只保留 9 维本体状态（LIBERO 8 维）。所有归一化统计来自训练 demo，验证 demo 永不参与统计或 Router 优化。默认 frame-proportional 混合，不是均匀任务采样；需要汇报各任务帧数。

HDF5 可用 `tasks[].splits.train/val` 指定固定 demo 清单；否则按 `(split_seed, task_name, demo_name)` 哈希切分。数据不足导致空 split 时硬报错，不自动重复数据。

Oracle 标签只从训练轨迹生成训练集。每条样本的全部挡位共用同一噪声、t 和观测。可选 `--max-batches` 使用全数据均匀间隔抽样，仅用于调试；正式提取不设限制。接触阶段自适应 ε 尚未实现，不能把未来演示夹爪变化作为部署 Router 的可见输入。

## 判定规则

- Gate 1：浅挡位简单任务成功率至少为 Static-12 的 95%；困难任务 Gear-6 相对同权重 Gear-3 至少 +5 **个百分点**。
- Gate 2：Oracle 平均选中深度 ≤14，成功率与 Gear-6 差距不超过 2 个百分点；这一容差可按实验计划调整。物理相位对齐必须结合视频/接触信号检查。
- Gate 3：正式 Router 困难任务接近 Gear-6；与 skip-only、loop-only 比较相同 K 和硬件下成功率–实际延迟。数值脚本不自动把深度优势判为 Pareto 支配。

最终至少给每个 seed 的数据和 95% Wilson 成功率区间。比较方法用相同任务/初始状态/episode seed，保留逐 episode 数据便于 paired bootstrap 或 McNemar 检验。当前数值 gate 使用点估计，不能代替显著性判断。

## 当前未覆盖

- ManiSkill 环境已克隆，尚无动作/观测 schema 转换与闭环适配。
- 未实现 SigLIP、DreamZero Flash、Savitzky–Golay 平滑；默认视觉编码器是从头训练的 ResNet18，测试可用 tiny CNN。
- 未进行任何新颖性结论确认；skip-only/loop-only 是相同主干上的受限策略消融，不是 MoLe-VLA/LoopVLA 的原论文复现。
- CPU 冒烟与共享 A800 上的小模型编译结果不是 3090 正式性能报告。
