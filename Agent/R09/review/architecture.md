# R09 策略与可比性审计

仓库 `/home/jmguo/code/LooSkip` 的提交为 `2118c4f910db61467660294d6a869f0e228e1e58`，`third_git/LoopedWAM` 的提交为 `51aac2536c4857275a66f0229ad02a1351a5c341`。源文件绝对路径、R08 报告和脚本、环境与散列见 [source_audit.json](../checks/source_audit.json)。[manifest.json](../plans/manifest.json) 固化了策略代码、数据和初始化，设备项在八卡通过共享资源检查后锁定。

## 初始化和部署

- 只读复查 R08 最终 RETURN.md、audit_architecture.md、env.sh、reproduce_commands.sh、checks/training_config.json、日志 verify.log、plans/H8_ep30_N5.json、manifest.json 及源码。R08 已结束，日志显示终版通过自检。历史结果不进入本轮成绩。
- R08/src/model08.py 第 139–164 行分别定义官方权重训练初始化和 EMA 导出，R08/src/state08.py 第 81–106 行按里程碑保存。R09 未调用其中的 original 或 load。唯一策略来源为 R08/weights/H8_ep30_ema.pt，`797f0e87fbd7ee99c988de8484c957b1c3ff4d7384d5416e0ce164ebf4142bce`。实查格式为 loopwam-s-v1，第 65,100 步 EMA。顶层 horizon 和 transport_config.end_prefix 均为 8。模型谱系内旧的 32 步标记不参与采样、位置编码、掩码或部署。
- R08/src/inference.py 第 27–107 行使用 load_elastic，从 CPU 加载 FP32 后转设备。上游 src/loopedwam/models/elastic.py 第 271 行先调用 load_checkpoint 读 mot 和 proprio_encoder，再显式装入 student_action 与 step_condition。两条别名路径的 338 个动作张量逐项相等，且在文件中共享存储。R09/src/policy09.py 第 10–34 行按此顺序 strict 加载。部署测试直接走原生加载器，使用与 R08 逐字节相同的 src/native08.py。
- R08/src/data08.py 第 57–131 行按索引生成 8 个动作、8 维本体和独立主噪声。原生 Min-Max、原统计量、双视角与时序见[标签审计](data_audit.md)。冻结 VAE 和文本编码只通过已核验的 R08 训练缓存供给模型，部署使用在线 VAE。
- R08/src/model08.py 第 24–100 行和上游 models/loop_mot.py 定义两塔 12 个物理块及 30 个虚拟层。第 3–8 号块共享四轮，按虚拟层取视觉 KV。上游 models/elastic.py 第 62–85 行的 _block 执行注意力、交叉注意力和 FFN 的残差更新。R09/src/policy09.py 第 83–135 行显式迭代至 slot 26，在第 4 轮第 6 个块的完整残差之后取出 h4，未进入 coda，不用 hook 计数。一次训练前向共四次动作计算，主支路一次、半步目标两次、辅助一次，每个适配位置共执行 16 次。
- 仅在物理核心的 self_attn.q/k/v/o 加 24 个适配器，q/k/v 是 512→1536，o 是 1536→512。A 固定种子 42 的 Kaiming uniform，B 为零，秩和 alpha 均为 32，无 dropout。共 1,572,864 个 LoRA 参数。辅助头 mean → LayerNorm(512) → Linear(512,512) → SiLU → Linear(512,512)，共 526,336 个参数。基座冻结 584,936,647 个参数。对象 ID、张量形状及引用表在 [initial.json](../checks/initial.json)。

## 训练与门禁

R08/src/model08.py 第 103–137 行对应本轮 src/policy09.py 第 136–172 行。每个 16 样本微批由随机排列决定，前 4 个样本等概率在 N=8、5、4、2 中选取分母，d=1/N，τ 为该网格随机正时刻。用当前 LoRA 和基座依次算两个半步，取速度均值并停止目标梯度。学生速度对该目标计算掩码 MSE，仅 τ=d 时另加 0.5 倍端点 MSE 和 0.1 倍归一化夹爪 softplus。其余 12 个样本取 d=0 和均匀 τ，目标为噪声减真实动作，乘原 FM 时间权和 0.5。主损失只按有效窗口数规约。无 EMA 教师、视频生成损失或扩展分支。

视觉 prefill 每个微批只算一次，保留 R08 训练态的无视觉掩码实现，关闭冻结视觉塔的反向重算。辅助支路输入独立标准高斯，取原生 N5 首个时刻 1000、d=0.2。C 在输入头前 detach，F 保留图。未来损失采用 FP32 目标全维均方并按整个更新的全局有效标签数规约，不乘 FM 时间权。各 rank 乘 world_size/global_count，累积时不再除以微批数。为避免权重系数在 BF16 反向中逐层舍入，ScaleVJP 对辅助支路的 FP32 LoRA 叶梯度乘 λ，独立头的 FP32 梯度在规约后、裁剪前乘 λ。两组计算同一标量目标，头与策略独立 AdamW 和裁剪。校准用相同初始 F 的 16 个全局批次，双损失分别规约所有因子梯度再求范数。校准、门禁、C 和 F 各用新进程。

每轮 torch.randperm(42+epoch) 对应 R08 的 elastic_batches。三轮有效窗口不重复补齐，末批分别只有 81 个真实窗口。按原窗口和轮号生成主噪声与 u。正步长分母改由独立 CPU 随机流提前固化，保持原均匀分布。辅助高斯按全局步和原八个 16 样本微批的位置独立生成。两组快照硬链接到同一只读初始化文件，样本计划与逐微批哈希见 plans/sampler.json。每步核对实际噪声、u、分母选择、索引和辅助噪声。多卡 DDP 按原微批序号轮转分配，子集采用累积保证全局 128，正式两组使用同一拓扑。

R08/src/train08.py 的 30 轮调度和动态 EMA 未沿用。R09 的日程与断点见 src/state09.py 和 src/train09.py。每次更新分别裁剪两组全局梯度范数至 1.0，AdamW 参数为 0.9、0.999、1e−8 和 0.01，归一化与偏置不衰减。两个峰值为 5e−5、3e−4，前 200 步线性预热，余弦降至 10%。EMA 从初始 A、B 分别拷贝，以固定衰减 0.999 更新。每 500 步和每轮末完整断点保留，临时文件在同目录 fsync、重读、校验后发布，独立 JSON 为可恢复提交标志。检查点内含各 rank 随机状态、数据位置和基座映射。G4 用独立进程验证第 6 步中断后续跑，与连续 12 步逐 rank 对照。

最终权重按第 6,510 步的 EMA 在 CPU FP32 上一次性合入每个物理矩阵，重写两条别名。检查全部非目标参数、独立 FP64 收缩残差和干净进程原生逐步输出。分支与合并模式之间的实际舍入和夹爪翻转另列。正式策略不加载预测头、适配器、标签或训练缓存。


## 共享执行与速度

用户确认沿用 R08 的八卡共享方式。R08/src/pipeline08.py 第 21–27、50–60 行对实际预留峰值另加 6.5 GiB 再检查准入，R08/src/devices.py 第 135–158 行给每进程的显存分配器设置上限。R09 在单卡 B16 真实双支路前后向上测得 C 和 F 峰值分别为 7.375 和 7.396 GiB，见 [容量测试](capacity_b16_1719354.json)。按用户后续要求在有梯度的动作塔开启 use_gradient_checkpointing。先验证[每三块重算](capacity_b16_1732950.json)，两组峰值均约 4.70 GiB。按[同设备五批实测](attn_checkpoint_1739155.json)，将重算精确限制到动作 self-attention 的 K/V 拼接及混合注意力，C/F 的单卡前后向中位数分别从 1.237/1.581 秒降至 1.026/1.201 秒。该选择仅根据吞吐、显存及逐位一致性，未查看正式得分，未做优化器更新。正式版本使用这一非重入注意力重算，测得 B16 峰值约 5.6 GiB，训练准入每卡 13 GiB，G1 原生训练参考副本所在 GPU 0 额外要求 18 GiB。前五组 B4 启动门槛为 15 GiB，后续 F-43 根据此前 2,500 波实测峰值加 R08 余量取 12 GiB，见[调度审计](../plans/admission_b4.json)。分配器上限继续留出 5 GiB。[重算核对](../checks/recompute_parity.json) 在非单位反向系数下显示开关前后两组损失、目标、h4、预测及所有 LoRA 和头梯度逐位一致。C 在反向中重算 27 个自注意力，F 另重算 24 个。辅助乘数放在重算范围外，不会因反向重算丢失或叠加。以独立 CUDA 进程组执行，保留既有设备上的其他任务。独占 B1 单独检查。

加速沿用 BF16 autocast、FP32 权重、TF32、原生 SDPA、fused AdamW，额外只对有效训练参数归约梯度，使用批量张量操作做梯度裁剪和 EMA。视觉 prefill 固定，一次结果供主干、两个半步和未来支路共用。离线单帧编码和文本缓存减少数据读取。R08 的 training_config.json 锁定 Min-Max，动作和本体若改为 Z-score 会破坏同一 B0 的零步核验。变化量按通道 RMS 缩放，额外减去通道均值也会改变预定辅助损失。
