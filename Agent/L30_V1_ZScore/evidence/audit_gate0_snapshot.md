## 归一化字段预注册

单位为四个 LeRobot v3.0 train 分片中每个原始有效帧，每帧计一次。统计总体标准差（ddof=0），FP64 累积，eps=1e-6。先确定字段再统计。动作尾部重复末帧夹爪、物理位姿增量填零，action_is_pad=True 排除。DDP 哨兵行也排除。连续值正反变换均无限幅。仅环境执行时施加物理约束。

|字段|从 0 起列号|含义|原变换|L30-V1|
|---|---:|---|---|---|
|action|0|x 增量|Min-Max|Z-score|
|action|1|y 增量|Min-Max|Z-score|
|action|2|z 增量|Min-Max|Z-score|
|action|3|roll 增量|Min-Max|Z-score|
|action|4|pitch 增量|Min-Max|Z-score|
|action|5|yaw 增量|Min-Max|Z-score|
|action|6|二值夹爪命令|0/1 → −1/+1|保留 2g−1，末端逆变换还原 0/1 坐标，R05 环境转换 sign(1−2g)，0.5 映射为 0|
|observation.state|0|x|Min-Max|Z-score|
|observation.state|1|y|Min-Max|Z-score|
|observation.state|2|z|Min-Max|Z-score|
|observation.state|3|roll，部署为轴角第一分量|Min-Max|Z-score|
|observation.state|4|pitch，部署为轴角第二分量|Min-Max|Z-score|
|observation.state|5|yaw，部署为轴角第三分量|Min-Max|Z-score|
|observation.state|6|夹爪关节位置 0|Min-Max|Z-score|
|observation.state|7|夹爪关节位置 1|Min-Max|Z-score|

图像、VAE 潜码、文本、有效性掩码、时间和标准高斯噪声均保留各自原坐标。任何速度张量均不使用位置正反变换。

# L30-V1 架构审计与阻断记录

**2026-12-17 UTC，Gate 0 未通过。** 本节记录本次执行会话的只读检查。启动时无可确认的完整 30 块 Wan2.1-T2V-1.3B DiT。13:01:58 复核时另一个会话的文件仍在传输。本次没有下载、运行 R06、构建训练模型、开训或评测。上表是字段方案，未在本次运行固化为模型统计量。下列设计与参数选择均未经过 Gate 1。

## 1. 工作区及资源

- 根目录 `/home/jmguo/code/LooSkip`，起始 HEAD 为 `90abcd412fb41598a4292b3224ef90a0bcf3a873`。开始时已有 16 个受跟踪文件修改及多个未跟踪目录，清单见 `evidence/host.txt`。本次未还原工作区，未修改原模型、R04、R05 或共享评测仓库。上游 `third_git/LoopedWAM` 在 `51aac2536c4857275a66f0229ad02a1351a5c341`，下文模型源码路径相对于其 `src/loopedwam/models/`。
- 12:45:59 的 `/home` 可用 17 TiB，根分区可用 364 GiB。本账号 tmux 无默认服务，screen 无会话。未发现运行中的旧 R06、Z-score 训练或 L30 断点。R04 已有 21,700 步的旧档，不用于本轮初始化。发现其他用户训练主进程 21561，物理卡 0–6 均有其子进程，不能依据瞬时利用率 0% 判为空闲。本轮未发信号、未修改现有作业。
- 以下为物理设备的只读结果。逐卡查询显存及计算 PID，核对驱动 PCI、UUID 和 R05 的 `egl_uuid.py` 设备枚举。两次查询均有占用，未创建 CUDA 或 EGL 渲染上下文，未做 BF16 运算，**通过空闲及健康检查的卡数为 0**。无证据判定任一忙卡故障。GPU 7 不在候选集。证据见 `evidence/host.txt`、`egl_map_0_6.json`、`second_device_check.txt`。

|物理卡|PCI|UUID|EGL|占用 MiB / 81920|训练 PID|
|---:|---|---|---:|---:|---:|
|0|0000:3d:00.0|GPU-cc79857a-b9e4-9e4b-35ea-0dede4482b7c|0|41165|21934|
|1|0000:42:00.0|GPU-b52291c1-4c9f-6409-5d80-880108141b1e|1|41151|21935|
|2|0000:61:00.0|GPU-e846c8a6-3b0e-d274-498f-784b1717edce|2|41169|21936|
|3|0000:67:00.0|GPU-07690882-4a11-05d3-1d37-985ed2ea27a8|3|41163|21937|
|4|0000:ad:00.0|GPU-4d2d1cdb-a9d9-d437-1711-670c48251819|4|41187|21938|
|5|0000:b1:00.0|GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2|5|41131|21939|
|6|0000:d0:00.0|GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a|6|41125|21940|

## 2. 初始化来源与阻断证据

`configs/libero/stage1.yaml` 和上游 README 指向 Wan-AI/Wan2.1-T2V-1.3B。`donors.py:61–79,96–120` 读原生配置及全部 `diffusion_pytorch_model*.safetensors`，校验 T2V、30 层、宽 1536、FFN 8960、12 头、频率宽 256、输入输出各 16、eps 1e-6，再比对键和形状。调用 `read_native_wan` 在项目根下的 `checkpoints/Wan2.1-T2V-1.3B/config.json` 报 FileNotFoundError，完整张量文件为 0，**本机合格 DiT SHA256 为空**。该目录仅有来自 VPP2 的 Wan2.1-I2V-14B-480P 辅助文件链接。

|本地文件|实测 SHA256|用途或排除依据|
|---|---|---|
|Wan2.1_VAE.pth|`38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`|图像编码|
|models_t5_umt5-xxl-enc-bf16.pth|`7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d`|文本编码|
|checkpoints/LoopedWAM/libero/LoopedWAM/policy.pt|`d6ff6e142c674165008b82ab665b277d274811014cdf0ae49cbbef50cacf37ab`|视觉、动作各 12 个物理块|
|同目录 LoopedWAM-E/policy.pt|`1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8`|视觉、动作和学生动作各 12 块|
|Agent/R04/training/checkpoints/epoch_10.pt|`e61cacd7ad90f188fdf98ea9d2353d0bbf5d1f62a1a2f83680cd01fe5c1cc473`|同为 12 块，旧配方 EMA|

目录与模型检索覆盖 `/home/jmguo`（含缓存）、`/home/shared`、`/mnt`、`/srv`、`/media` 可读部分。共享区两个无权限目录为 `wzh/Data/ceval` 与 `wzh/Data/cluewsc`。另查两份本账号备份的成员列表，未发现目标。证据见 `evidence/name_search*.txt`、`large_candidates.txt`、`archive_check.txt` 与 `auxiliary_sha256.txt`。未搜索其他用户私有目录。用 PyTorch 的 weights_only、mmap、meta 读取 6 个候选张量元数据。共享 EasyWAM-MoT-Joint-Wan22、FastWAM libero_uncond_2cam224 和 step_040000 虽各 30 层，视觉 FFN 权重为 [14336,3072]，动作 FFN 为 [4096,1024]。VPP2 的本地 manifest 对应 14B I2V 和 40 层动作。均不符合本轮初始化。

**并行会话。** 12:59 后同目录新增 `src/fetch_wan.sh`、`checks/hf_api.json` 和 `weights/`，由另一进程树写入。本次仅读取。其本地元数据标注修订 `37ec512624d61f7aa208f7ea8140a131f93afc9a`，预期 SHA256 为 `96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f`。这只是待核对值。13:01:58 的 `.safetensors.part` 为 487,546,880 / 5,676,070,424 字节，头部声明 0–29 层，最后一层 Q 的字节区间未到达。该目录也没有完整 safetensors。见 `evidence/concurrent_transfer.json`、`second_path.json`。恢复须核实来源、整文件大小和 SHA256、原生键和形状、独立参数存储，再重审 Gate 0。不得仅凭头部认定通过。

## 3. 可复用路径与必须更改的部分

- `donors.py` 中 `expert_configs(7, num_layers=30)` 能描述完整结构，但 `wan_donor_states` 最后调用 `_select_layers`，只保留 0–2、9–14、27–29。原 `LoopMoT` 以 3+6×4+3 计算 30 个虚拟槽。恢复后应逐层按原索引适配全部 0–29，使用独立模块。按原仓库视频 FFN 从 8960 等距配对选到 6144，动作从**剪裁前**的对应张量逐轴线性插值并按 fan-in 比例平方根缩放。动作宽 512、FFN 2048、12×128 注意力投影。7→512 编码器、512→7 头、8→4096 本体编码器沿用 `fresh_interfaces` 的种子 42。两模型须逐键比较共同初态，实际权重未构建。
- 原生 `loopedwam.py` 联合优化视觉和动作，VAE 冻结且文本嵌入预计算。R04 的 `model.py` 冻结整个父模型，`prefill` 有 no_grad。L30 的拟定方案是两模型均用首帧、联合微调能影响动作 FM 的视觉参数，不复用旧 no_grad，不加视频损失。拟训练动作全部参数、本体编码器、视觉 patch/text/time 嵌入与时间投影、视觉 1–29 层及第 30 层的 K、V、K 归一化和调制参数。视觉输出头和最后一层生成 KV 之后的路径对动作损失无依赖，最后一层 Q、Q 归一化及其余无梯度参数须冻结或移出优化器，防止 DDP 等待无梯度参数。视觉 30 层仍执行。M1 另有带缩放的 RMSNorm、无偏置 A/B、e₂ 和 b₂，不注册 e₁。无实测 trainable 清单。
- `mot.py:190–199,474–574` 中动作使用 Joint Attention，K/V 沿序列拼为 [视觉,动作]，视觉只看当前视觉。文本和本体另走 Cross-Attention。K 已经线性投影、RMSNorm、RoPE，V 已投影，无 RoPE。按层保存张量引用，第二轮不应重复视觉投影。通用 MoT 的张量预填使用列表 append，动作使用 cat，残差以新张量相加。原 R04 的批量路由有 index_copy_，不接入本轮。两条梯度路径、原地写保护及视觉计数仍需新模型实测。
- `action_dit.py:108–109,321–327` 取 freqs[:32]，两轮须共用相同位置 0–31 及噪声时间。按投影前时间嵌入定义 D_c=512，D=512，投影后为 [B,6,512]。e₂ 加在投影前且仅用于第二轮索引 10–19，两后段 20–29 恢复原条件。锚点 h₁₀ 与首轮 h₂₀ 均不覆写、不截断梯度。若低秩宽 128、RMSNorm 带缩放，新增参数理论数 2×512×128+3×512=132,608，未实例化。B、e₂、b₂ 计划全零，初始 β₂=0.5，A 标准差 0.02。
- `scheduler.py`、`loopedwam.py:106–151` 与 `data/plans.py` 的动作 shift=1，τ 服从 [0,1) 均匀分布，模型时间为 1000τ。训练从数据指向噪声，xτ=(1−τ)a_z+τε，v*=ε−a_z。ε 在目标坐标内直接采样标准高斯。原生动作损失按有效动作、维度求 MSE，再以调度器的归一化时间权重聚合。M1 同一 xτ、τ、v* 监督两分支，权重 0.4/0.6。推理从 τ=1 到 0，Euler 增量 −v/N，仅终点逆变换一次。速度和噪声均不做位置标准化。

## 4. 数据及字段证据

`data/libero/lerobot_v30/*_no_noops_lerobot` 四套件只有 train，20 Hz。实读原始 Parquet 对照 R04 缓存，动作、状态、时间戳、指令编号、轨迹起点与长度均逐项相等。40 个指令、1,712 条轨迹、277,713 帧。首帧缓存为 [16,1,28,56]。没有独立验证集，未来固定观测探针应标 IN_DIST_PROBE，不从训练集中划走样本。

|套件|训练轨迹|有效帧|
|---|---:|---:|
|Spatial|434|53,229|
|Object|457|67,309|
|Goal|433|52,895|
|Long / libero_10|388|104,280|

`windows.npz` SHA256 为 `ee5a97904a6986b2fa6e408987e805e0274a657489bde7743d81e31f1edc3e19`。`data/windows.py` 以每帧为锚，action_is_pad 表示当前索引加偏移达到或超过轨迹结束位置。掩码外加 R04 的 sample_valid 排除整行占位。原始动作前六维区间见 `evidence/verified.json`。命令 0 有 131,565 帧，1 有 146,148 帧，两列夹爪状态分别有 253,240 与 252,277 个不同取值。原 `normalizer.py` 对全部维走 Min-Max，通用 forward 另有 [−5,5] 截断，内置 z-score 分母为 std+1e−8。直接换模式不满足本轮要求。连续列应使用 max(σ,1e−6) 且无中间裁剪，离散列保留上表规则。本次审计未执行统计量固化或 checkpoint 绑定。并行会话后来写入的 stats_zscore.json 未由本会话验收。

## 5. R04 实际超参与 5.0 补充规范

核对 `Agent/R04/training/{resume.sh,stage1_4.yaml,stage1_8.yaml,trainwork/loopskip/wam/train.py}` 和上游 `utils.py`。下表右列是恢复后的统一方案，尚无本次实测值。原生 Wan 主干 stage1 的 1e−4、5% 预热与 R04 不同。

|项目|R04 实际|L30 两模型拟统一|
|---|---|---|
|数据与步数|全局 128，2,170 步/轮，10 轮，21,700 次更新|相同，H=32，E=10，末批 81 有效、47 占位|
|随机性|种子 42，各轮以 42+epoch 打乱|相同顺序，窗口噪声和时间独立于 rank 及新增参数初始化|
|优化器|fused AdamW，β=(0.9,0.95)，eps=1e−8，梯度裁剪 1|相同|
|峰值学习率|动作 3e−5、衰减 0.01，旧条件模块 1e−3、无衰减|拟将共同可训练参数和循环参数均用 3e−5、衰减 0.01，不继承旧选挡模块专用组|
|调度|651 步线性预热，余弦降至峰值 1%|相同|
|EMA|min(0.999,(step−1)/(step+9))|覆盖本轮全部可训练参数，主评测固定最终 EMA|
|监督|冻结父模型蒸馏|仅示范动作 FM，禁用教师、门控、路由、动态跳层与跨块衔接|

使用 R04 的 torchrun DDP 框架，旧 resume.sh 强制 4 或 8 卡且依赖教师图，禁止原样执行。应固定全部 0–6 中通过实时体检且空闲的卡，先 M0 后 M1，同一 world size、分片和累积。当前无卡分配。若 4 卡充裕可用 32×1×4=128，若 7 卡则 128 不能整除 7，可分 19、19、18、18、18、18、18 个有效窗口，等形状时补 5 个无效位。DDP 用每卡有效损失和乘 world_size/全局有效数，末批另计。不得把 133 当作有效 batch。

训练须用 BF16 autocast、SDPA/可用的 FlashAttention-2、fused AdamW、TF32、find_unused_parameters=False、gradient_as_bucket_view=True。激活重算默认关闭，任一真实百步试跑 OOM 或余量低于 4 GiB 才两边同时启用并复测。多进程 DataLoader 按可用 CPU 配置，锁页内存、持久 worker、prefetch_factor≥2，记录等待占比，目标 <10%。M1 视觉只预填一次，后段候选以 2B 拼接并与串行核对数值和速度。两模型训练完成、独立延迟测完再全卡评测。正式作业须持久化且每 1,200 秒监控，本次无此类作业。

## 6. 评测和历史配对接口

`/home/shared/RoboSIM/vla-evaluation-harness` HEAD 为 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`，src 受跟踪文件与该提交一致。用 easywam 的 CPU 进程成功导入共享 vla_eval 0.8.1.dev3+ga7d3f9d7f 和 R05 的 WAMServer、WAMBenchmark。适配器保留双视角 224×448、指令、8 维本体、32×7 有限动作、每次提交 10 步及会话隔离。稳定 30 步、步限 400/400/400/700 覆盖 harness 默认。R05 的 batched.py 依赖旧选挡与父模型，新策略需要独立批推理入口，按 (K,去噪步) 合批，每卡一服务四环境、上限 4、等候 15 ms，不启用单样本图。未声称新模型端到端兼容。

R05 每次规划重新建立种子 42 的 CPU 生成器，抽一次 FP32 [1,32,7] 高斯再按 batch 扩展。本次重算字节 SHA256 为 `dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5`，与 R05 的 check_C 一致。稳定后取 float64 模拟状态字节 SHA256 的字段为 `initial_state_sha256`，仅用于离线配对。R05 C 在 `Agent/R05/recordings/C` 与 `Agent/R05/results/C` 各有 40 任务。逐局核对初态 0–49、成败、步数和哈希，共 2,000 条一致，每任务 50 个不同哈希。合计 1,927 成功，Long 454。将来只可作跨代参考。
