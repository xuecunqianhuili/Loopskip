# R04 主干恢复

## 来自 05 的训练状态

原始恢复档为 `experiments/2026-12-15/05-ten-hour/checkpoints/resume_4340.pt`。独立复制进本目录，后续只原子替换本目录内的 `checkpoints/latest.pt`。恢复档沿用训练 ID `b1e2b44825b941028bacb659a07b904e`。05 推理档的导出 ID 为 `15bd96a62c456c2cf3507b6d8d8978d2`。CPU 逐张量验证了两者的在线权重、EMA 及写入动作专家的 EMA 一致性，并核对全部 345 组 AdamW 动量、步数、配置、缓存和 4,340 行历史记录。具体证据见 `source_validation.json`、`inputs.sha256.json`、`sampler_check.json`。

原训练没有单独的学习率调度器对象。按已完成更新数调用 `lr_factor(update, 21700, 651)`。继续时第一次更新为 4,341，使用之前的 update=4,340 算出系数 0.9268405530250177，挡位为 G5，去噪 10 步。训练始终按 21 个“挡位与去噪步数”组合均衡采样。EMA 系数继续用 `min(0.999, (step-1)/(step+9))`。

原恢复档未存 Python、NumPy、Torch CPU 和 CUDA 的全局随机状态快照，无法按字节恢复这些全局状态。实际影响训练的随机过程均由专用生成器及显式位置决定，已按原代码恢复。

- 每轮样本顺序取 `torch.randperm(277713, generator=Generator(seed+epoch))`，epoch 从零计。恢复点为 epoch=2，next_micro=0。
- 各窗口的动作噪声、锚点噪声与时间均取自同一 CPU 生成器，种子为 `42 + 1000003*epoch + 97*(max(index,0)+1)`。
- 挡位与去噪步数在本地 `random.Random` 中用原始固定字符串种子重建，再用 update 定位。训练态无启用的 Dropout，原始 SDPA 无 dropout，首帧视觉使用已有缓存，训练时不重新抽取 VAE 潜变量。
- R04 新档附有各进程的四类全局快照、采样位置和学习率元数据。若跨 8 卡和 4 卡续训，按每 32 窗口的原组对应全局快照。显式采样流不依赖该映射。

## 并行与数值边界

原 4 卡每卡 32 个窗口。8 卡时每个原组分成连续的左右各 16 个，两半继续以原组首样本的锚点时间决定 G0–G3 是否使用 12 层视觉。CPU 对剩余 17,360 批、2,221,704 个有效窗口以及各组首样本索引进行了全检。每轮第 0、1、1751、2169 批另核对噪声张量与视觉选择。抽查共 4,096 行和 256 个拆分组，逐位相同。所有有效窗口恰好每轮出现一次。

全局批仍为 128，梯度累积为 1。末批有效数 81，47 行填充。每进程先对有效项求和，再乘 `world_size/count`，DDP 求平均后仍得到所有有效窗口的均值。保留原四项权重 `local + 0.5*end + 0.1*grip + 0.5*anchor` 和裁剪上限 1。批量形状、BF16 舍入和归约顺序可能引入数值差异，不保证与四卡运行逐位相同。日志的 `video_mode` 是 rank 0 的路径，分量和梯度为跨进程归约后的值。

采用原训练环境 `loopskip`，原配置加速路径包括 SDPA、可用时 FlashAttention、教师块编译和冻结教师 CUDA Graph、视觉 K/V 预转换、已有首帧缓存、CPU 预取锁页传输、梯度桶视图、融合 AdamW 以及自适应激活重算。未改变模型前向、目标、损失与 EMA 代码。每卡 PyTorch 分配器上限设为总显存 40%，不包含驱动与 NCCL 等分配。实际编译算子由 `compiled_sdpa.jsonl` 记录，带掩码的文本注意力与无掩码的自注意力可采用不同后端。构建支持 Flash 不代表每个注意力都用它。

## 启动、恢复和核验

从项目根目录运行整体控制器 `bash Agent/R04/reproduce.sh resume`。控制器按预检通过的物理卡 UUID 设置可见设备，训练命令为 `bash Agent/R04/training/resume.sh`。训练只允许 8 卡或 4 卡，每个进程均须 CUDA 可用，禁止以 CPU 接管训练。完整顺序、锁、监控间隔及退出码由主控制器负责。

`resume.sh` 启动时先做 CPU 核验。以下命令仅读取原版训练数据，在本目录刷新 CPU 核验记录。

```bash
cd /home/jmguo/code/LooSkip/Agent/R04/training
export PATH=/home/jmguo/miniconda3/envs/loopskip/bin:$PATH
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --check SHA256SUMS
python audit.py --verify-source
python audit.py --verify-sampler
```

`checkpoints/metrics.jsonl` 的前 4,340 行来自原训练，R04 从 4,341 开始。每 250 步、恢复后的第 21 步及每轮末尾写入 `latest.pt`，上次原子存档为 `previous.pt`。整轮的可恢复档以 `resume_<更新数>.pt` 留存。每轮独立推理档为 `epoch_03.pt` 至 `epoch_10.pt`，`final.pt` 和第 10 轮推理档是同一文件。若保存中断，使用最新完整档恢复时会补导出缺失的当轮推理档，旧日志超前部分由原训练日志工具备份。训练结束后自动运行 `audit.py --finish`，核查 EMA、更新序列、有限损失和配置，输出 `checkpoint_index.json` 与 `loss_stats.csv`。日志的每步 seconds 不等于总墙钟时间，报告耗时看主控制器的启动和结束时间。

`stage1.patch` 相对 05 的 `source/wam` 给出训练代码差异。启动参数、审计脚本、训练配置和关键依赖散列见 `SHA256SUMS`。
