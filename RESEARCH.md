# 设计依据与核对记录

## 先核对同名工作

调研基于项目论文和本地独立检出的源码。完整版本和仓库地址见 `references.lock`。以下路径均相对 `third_git/`。三项 WAM 工作解决的问题有区别。

| 工作 | 核对过的源码 | 在本工程的取舍 |
|---|---|---|
| [LoopWAM](https://arxiv.org/abs/2610.18873) · [代码](https://github.com/loop-wam/LoopWAM/tree/3400f1c1c1f7243cb9fbc3456ae05092964bc6cd) | `LoopWAM/rollout_collect/` 和 `src/fastwam/trainer.py` | 这里的闭环指部署数据回流和质量条件训练。参考采集与训练分离，当前策略只使用专家演示。 |
| [LoopedWAM / LoopedWAM-E](https://arxiv.org/abs/2611.25595) · [代码](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341) | `LoopedWAM/src/loopedwam/models/{loop_mot,elastic}.py`、`data/normalizer.py`、`experiments/libero/eval_libero.py` | 直接调用逐维 min/max Normalizer，参照单次观测编码、多步动作采样、共享初始噪声和动作维掩码。原作以视频专家及十步教师轨迹蒸馏多个预算，本项目用 PDF 指定的同点速度场蒸馏。 |
| [Looped-WAM](https://arxiv.org/abs/2611.36219) · [代码](https://github.com/Looped-WAM/Looped-WAM/tree/ad6cf56e30d47c9d630755e05ca9a44fd0511db5) | `Looped-WAM/src/looped_wam/recurrence.py` 和 `looped_wam_gate/inference.py` | 对照 `run_recurrence` 的分支解码和整环退出。这里固定首尾各一层，Router 从 Prelude 一次选出本流步的完整路径，支持环内子集。 |

[Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT/tree/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341) 的 `looped_dit/model.py` 和 `diffusion.py` 分别提供 `exclusive_self_attention` 和 `deep_supervision_weights`。直接从锁定的检出目录导入，入口为 `loopskip/upstream.py`。XSA 在每个头移除沿本 token 的 value 方向的分量。仅在核心层启用。四环 final_plus_mean 权重为 1/3、1/3、1/3、1，总和 2。可选 exponential 和 uniform。图像去噪双流网络与动作 DiT 的输入、时间条件及输出头不同，无法直接共享训练权重。

另核对了 [FLOWER](https://github.com/intuitive-robots/flower_vla_calvin/blob/acb32ee85719e51aa94139b184c64b1b29f11d33/flower/models/flower.py) 的流时间方向、[MoDE](https://github.com/intuitive-robots/MoDE_Diffusion_Policy/blob/72cf8a25eafa54316f0c6c961b620e4b6c9c3e6b/mode/datasets/libero_dataset.py) 的序列窗口和 [TaH](https://github.com/thu-nics/TaH/blob/78ddf9a2c25713fced03a736c5746161f6ee590c/tah/model/iter_decider.py) 的决策 MLP。TaH 的词表 logits 不适用于连续动作。MoLe-VLA 与 LoopVLA 在这里对应受限挡位实验，未声称复现其完整训练。DreamZero 的双分支噪声调度与动作单分支任务不同，K=1、2、4 共用同一条 Rectified Flow。上述工作已经覆盖弹性深度、预算蒸馏、整环自适应等部分机制，不能据此宣称方法首创或一定加速。

## 逐页核查 LoopSkip.pdf

| 页 | 核查结论 |
|---|---|
| 1 | 序列级选挡、流时间与物理步区分，先主干后离线路由。一次决策作用于整块动作。 |
| 2 | 前版六挡与第 7 页互斥，以后者为准。复用第 2 页的循环索引、共享前缀、停止梯度原则。 |
| 3 | 四任务低维或双视角输入，LIBERO 两个套件，独立静态训练，缓存 Oracle 特征。 |
| 4 | 主表区分简单与困难、理论乘加与实测延迟。纯跳、纯环和 joint 均可独立训练。 |
| 5 | 核心、参考仓库、仿真器和数据目录分离。实现为 action-only 策略，单次编码观测。 |
| 6 | 六个参考仓库及四个仿真相关仓库均已检出。图捕获显式管理输入输出和预热，平滑默认关闭。 |
| 7 | 按层号逐挡验证 1→12、1→5→9→12、1→3→5→7→9→11→12 以及 1→[2..11]×N→12。输出 Coda 分支不改变下一环输入。 |
| 8 | 采用该页 L2 范数，和第 2 页的平方阈值数值不通用。默认蒸馏各 0.5，外层系数 0.5 可调。可选第 2–4 环独立 rank-8 LoRA。 |
| 9 | 汇总成功率、选中深度、动作二阶差分、实测毫秒和 Hz，视频与深度图共用执行帧号。论文中的成功率、速度和工期均为待检验假设。 |

## 针对旧版审计的复查

- 主干采用 AdamW、预热余弦调度、EMA、分任务验证、可恢复优化器，所有 rank 共用每步浅挡位。Static-42 同样接收监督权重配置。2 步恢复至第 4 步的双卡短跑中，模型和 EMA 与连续训练逐张量一致。相同结果依赖相同环境、配置、全局步数计划和卡数。
- Coda 仍共享，额外加可学习 gear embedding。动作与观测分开池化，Router 保留原始归一化状态与时间。1D 仅用观测特征和状态，每个 chunk 选一次，避免动作或时间泄漏。
- 默认 ResNet18 + GroupNorm，保留较高空间分辨率，4×4 token、训练随机平移裁剪、ImageNet 归一化。可选 ImageNet 权重与冻结 BN。语言直接读取官方任务描述，词表与分词 ID 存入 checkpoint，未依赖外部 NPZ。原始 LIBERO HDF5 宏为 opengl，训练与仿真都垂直翻转，已目视对比首帧。对重定向过的第三方数据需单独核对。
- 离线和在线 Oracle 共用维度掩码、真实末维夹爪权重、夹爪变化率惩罚与可选挡位。离线另排除真实轨迹尾部填充帧。接触指标使用相邻两次观测的变化量，未读未来动作。标注沿 Gear-6 欧拉轨迹，在线沿实际选挡轨迹，存在可测的分布差异。
- 计时前预热，显式 CUDA Graph replay 后复制输出。动态 2D 每个流步仍有一次主机派发同步，计时包含这项成本。EGL 依据进程映射至物理卡，LIBERO 用 10 次张开夹爪的初始动作。监控脚本遇到失败重试，单次模式保留失败退出码。
- 统计配对校验初态哈希、任务、episode 与种子。Gate 输出缺项与失败原因，判据见 README。审计中的旧版文件和路径没有直接作为当前运行依赖。
