# L30-V1 架构和运行审计

**COMPLETE** · Gate 0 PASS · Gate 1 PASS。当前状态和失败原因见同目录 RETURN.md。时间均为 UTC。

## 现场与隔离

起点为 `/home/jmguo/code/LooSkip` 提交 `90abcd412fb41598a4292b3224ef90a0bcf3a873`，上游 LoopedWAM 提交 `51aac2536c4857275a66f0229ad02a1351a5c341`。原工作树已有改动，清单见 checks/baseline_git.txt。本轮变更仅在指定实验目录和 Agent 报告、备份。checks/before.log 记录开工时 /home 约 17 TiB 可用、56 个可见 CPU 核、本用户无 tmux 或 screen 作业、无 R06 训练或 L30 断点。同期另一会话在本目录写入只读核查材料，旧报告已保留。开工时另一用户有训练任务，GPU 0–6 每卡约 41 GiB 占用。没有停止或清理其他作业。用户后续明确授权共用已有作业的显卡，并将卡池扩展为物理 0–7。最初只等待空闲卡的调度器在未开训时替换，原进程未被修改。

新训练器从第 0 步开始，不读取任何旧版模型、EMA、优化器或断点。没有教师、蒸馏项、视频门、路由、训练期选挡、跨规划融合或部署跳层。历史模型只使用结果文件作对照。数据及首帧、文本缓存按 R04 输入清单重算 SHA256，见 checks/cache_hashes.json。所有检查、训练、评测在独立目录内输出。

## GPU 与进程

以下为 2026-12-18T20:18:07.910151+00:00 的检查。初始及后续占用见 logs/occupancy.jsonl，训练后每 30 分钟以 logs/watch.jsonl 记录进程占用、显存及趋势。按 R05 UUID 白名单、/proc 物理 minor、PCI 和 EGL 二进制 UUID 一一对应。按 UUID 查询 nvidia-smi，若失败则回退逐卡 NVML。训练启动筛选采用 32 GiB。B0_N5 结束后，2、3 号卡约有 25 GiB 可用，原训练门槛导致评测等待。后续评测按驱动报告的空闲量筛选，要求至少 20 GiB 且超过实测最大预留显存加 10 GiB。本机 batch=1/4 最大值 8.686 GiB。每进程仍扣除 5 GiB 再设置 PyTorch 分配上限。B0_N5 调度切换前的代码差异保留于 logs/baseline/code_diff.patch，全部推理和评测语义保持一致。复查通过才允许在单 UUID 下核实 CUDA PCI、BF16 矩阵乘及真实 EGL 渲染 UUID。空闲集合为 []，实际训练分配为 [0, 1, 2, 3, 4, 5, 6, 7]。

|卡|UUID|PCI|EGL|已用 MiB|计算 PID|本轮 CUDA/BF16/GL|
|---:|---|---|---:|---:|---|---|
|0|GPU-cc79857a-b9e4-9e4b-35ea-0dede4482b7c|0000:3d:00.0|0|49469|[69310, 1158583]|通过|
|1|GPU-b52291c1-4c9f-6409-5d80-880108141b1e|0000:42:00.0|1|40122|[69311]|通过|
|2|GPU-e846c8a6-3b0e-d274-498f-784b1717edce|0000:61:00.0|2|55487|[69312, 1831328]|通过|
|3|GPU-07690882-4a11-05d3-1d37-985ed2ea27a8|0000:67:00.0|3|55487|[3243580, 69313]|通过|
|4|GPU-4d2d1cdb-a9d9-d437-1711-670c48251819|0000:ad:00.0|4|45971|[3215559, 69314]|通过|
|5|GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2|0000:b1:00.0|5|40122|[69315]|通过|
|6|GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a|0000:d0:00.0|6|43697|[3215561, 69316]|通过|
|7|GPU-e2e9722b-7c3f-aabb-ea4c-8ef77f1ad405|0000:d3:00.0|7|40122|[69317]|通过|

## 预训练来源、完整性和参数

本地原目录只提供 VAE、UMT5 与分词器。用户授权补齐官方权重。锁定 [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) 版本，元数据见 checks/hf_api.json。加载前核验配置、SHA256、全部名称、形状、FP32 有限性、每层 Q 权重指纹和独立存储。

|文件|SHA256|
|---|---|
|/home/jmguo/code/LooSkip/Agent/L30_V1_ZScore/weights/diffusion_pytorch_model.safetensors|96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f（已验证）|
|/home/jmguo/code/LooSkip/Agent/L30_V1_ZScore/weights/config.json|ab37994c43740513f94b3ba6233a784035a67b43c8cde83c8f31aa90468c67ce|
|/home/jmguo/code/LooSkip/checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth|38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981|
|/home/jmguo/code/LooSkip/checkpoints/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth|7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d|
|/home/jmguo/code/LooSkip/Agent/L30_V1_ZScore/weights/initial.pt|b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed|

模型采用原生 Wan 的 30 层视觉专家，宽度 1536、FFN 8960、12 头 × 128。保留头部和所有独立层，不调用上游 donors.py 的 12 层筛选或视觉 FFN 裁剪。动作专家 30 层，宽度 512、FFN 2048，注意力投影同为 12 × 128。逐层使用 donors.resize_action_tensor 的顺序线性插值和 fan-in 缩放，源为同编号原生张量。动作输入 7→512、输出 512→7、本体 8→4096 由 fresh_interfaces(seed=42) 初始化，两模型加载同一份只含初始参数的 initial.pt。无权重跨层或跨专家别名。

视觉与动作通过真实示范动作 FM 联合微调。R04 使用已有策略冻结视觉，本轮沿用上游直训可微视觉路径，首帧 VAE 和 UMT5 固定。视觉 1–29 层及视觉输入、时间、文本投影可训，视觉第 30 层仅 modulation、K、V、norm_k 在动作损失的计算图内。该层仍前向完整执行，末层不连至动作损失的 Q、norm_q、输出投影、交叉注意力、norm3、FFN 和视频生成头冻结，避免 DDP 无梯度参数。动作专家、本体投影、M1 的全部新参数可训。逐张量明细由初始化输出至 checks/M0_parameters.json、checks/M1_parameters.json。

经严格核验共 825 个原生张量。M0 总计 1,675,721,287，可训 1,633,911,559。M1 总计 1,675,856,455，可训 1,634,046,727。

## 注意力、循环和时间

上游 mot.py 和本轮 src/model30.py 均为 Joint Attention。首帧 16×1×28×56 潜码经 1×2×2 patch 得到 392 个视觉 token。视觉只看自身，动作在序列维拼接 [视觉 KV, 动作 KV]。另有文本与本体 token 的 Cross-Attention。视觉每层 K 已经过线性投影、QK-Norm 的 K 分支与三维 RoPE，V 仅线性投影。每次规划只预填一次。训练没有对 KV、h10、h20 或两轮的梯度路径做 detach、原地覆写或 no_grad。只有用于日志的差值副本脱离计算图。动作两个轮次复用相同的 0–31 RoPE 表、t 和第 11–20 层同编号视觉缓存。

动作 D=512。时间嵌入 256→512→512，经 time_projection 得到 AdaLN 条件 [B,6,512]，按实际传入块的向量取 D_c=3072。M1 新增 135,168 个参数，由 RMSNorm(512)、无偏 A(128×512，正态标准差 0.02)、无偏 B(512×128，零)、e2(3072，零)、b2(512，零) 组成。省略 e1，初始 sigmoid(b2)=0.5。前段 0–9，循环 10–19，后段 20–29。第二轮入口为 h10+B A RMSNorm(h20)，仅第二轮中段加 e2。出口为 h20+sigmoid(b2)⊙(第二轮输出−h20)。两个后段使用原始条件。训练共享前段，部署只算指定路径的后段。仅离线只读探针允许丢弃第二轮中的单层。

动作 shift=1，u 均匀采样于 [0,1)，t=1000u，在 z 空间构造 x=(1−u)a_z+uε、v*=ε−a_z。按原生 WanContinuousFlowMatchScheduler.training_weight 的中心时间加权，先对有效动作步及 7 维求均方，再对有效窗口平均。M0 使用单路 FM，M1 为 0.4 和 0.6 加权，完整反传。推理从 u=1 到 0 使用 N 次负步长 Euler，仅最终输出执行一次逆变换。推理前无归一化截断。R05 保留有限性校验和 LIBERO 控制器的物理限幅。

## 数据

原始数据位于 `/home/jmguo/code/LooSkip/data/libero/lerobot_v30`，训练缓存位于 `/home/jmguo/code/LooSkip/data/prepared/libero`。四个 v3.0 分片均只有 train，共 1,712 条示范、277,713 帧、40 条指令。Spatial、Object、Goal、Long 分别为 434/53,229、457/67,309、433/52,895、388/104,280 条示范/帧。重新从 Parquet 读取的原始值、任务、帧时间、轨迹边界与缓存一致。windows.npz 的 SHA256 为 ee5a97904a6986b2fa6e408987e805e0274a657489bde7743d81e31f1edc3e19。夹爪命令 0 共 131,565 次，1 共 146,148 次。两个本体夹爪字段的不同值数为 [253240, 252277]。无独立验证集，探针固定为 checks/probe_ids.json 中每条指令两个窗口，保留在训练中，标注 IN_DIST_PROBE。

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

统计规范化 JSON 摘要为 `d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920`，文件字节摘要为 `1f385bc207c21b20c4e9390a9cbe47efc5454839a7a67ace276de2dd10583718`。每份训练与部署权重同时绑定完整统计量和两个摘要，加载缺失或不一致即退出。触发 floor 的动作列 []，本体列 []。

## 配方

依据 Agent/R04/training/stage1_4.yaml、stage1_8.yaml、resume.sh 以及 trainwork/loopskip/wam/train.py、model.py、上游 data/plans.py 和 utils.lr_factor 核对。未调用旧启动脚本。

|项目|R04 实际生效|本轮 M1|
|---|---|---|
|样本与更新|全局 128，10 轮，每轮 2,170 步|一致，共 21,700 步，末批 81 个有效窗口|
|随机性|seed 42，42+epoch 排列|相同，按样本和 epoch 派生高斯与时间|
|优化器|fused AdamW，β=(0.9,0.95)，ε=1e−8|相同，clip_norm=1|
|学习率|专家 3e−5，权重衰减 0.01。旧条件模块 1e−3，无衰减|全体可训参数均 3e−5、衰减 0.01，不继承旧选挡条件组|
|调度|前 651 步线性 warmup，余弦降到 1%|相同|
|EMA|衰减 min(0.999,(step−1)/(step+9))|相同，主评测只用末步 EMA，同时保留 raw|
|主损失|蒸馏与其它项|仅真实动作 FM，无视频预测损失|
|DDP|4×32 或 8×16|实际每卡各累积片大小 [[8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8]]，总和固定为 128|
|执行|首帧缓存，混合精度|torchrun、BF16 AMP、SDPA、TF32、fused AdamW、gradient_as_bucket_view=True、find_unused_parameters=False|

最新计划中仅 M1 正式训练。此前 M0 仅有初始化、FP32 单测和 100 步试跑，保留作资源对照。八卡各取 16 个窗口。DDP 保留完整梯度，裁剪后将 FP32 fused AdamW 两个矩与 EMA 按参数元素等分，更新后以 NCCL 汇集全量参数。每个检查点重组完整参数和状态。8 卡微型模型 5 步逐元素对照见 checks/adam_equivalence.json。每个全局批次先按 rank 切分再按累积片切分。各卡损失和乘 world_size/有效全局数，最后一片统一同步。DataLoader 多进程，pin_memory、persistent_workers、prefetch_factor=3，进程数每卡 2。当前重算开关 True，初次试跑禁用重算时已在相同视觉前向触及进程显存上限，保留 4 GiB 以上余量后启用。M1 的 2B 后段合批 True，需 FP32 等价且 BF16 更快。

## 独立评测框架

共享 `/home/shared/RoboSIM/vla-evaluation-harness`，提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。检查过 src 相对 HEAD 无变更。解释器 `/home/jmguo/miniconda3/envs/easywam/bin/python` 只提供 Python 运行环境，实际 vla_eval 来自 `/home/shared/RoboSIM/vla-evaluation-harness/src/vla_eval/__init__.py`，未导入 EasyWAM 模型。src/adapter 从 R05 固定观测、环境和会话队列中剥离出策略接口，原始文件散列见 checks/adapter_source.json。新策略接收两幅 224×224 拼接图像、8 维状态和指令，输出有限的 32×7 动作，交由原转换逻辑逐次执行前 10 步。每次规划重新以 CPU seed 42 抽一个 [1,32,7] FP32 高斯，按请求复制，初噪声字节散列 dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5。每轮固定单一权重和 (K,N)，每卡一服务四环境，最多 4 个请求等待 15 ms，禁用 CUDA 图。四套件 40 个整任务，每任务官方初态 0–49，30 步稳定，步限 400/400/400/700。仅未完成或基础设施出错的局可补齐。R05 C 的 40 份 SQLite 与任务 JSON 已逐局核对 2,000 个初态、状态哈希、成败及步数。initial_state_sha256 为稳定后的状态 SHA256，仅用于配对。

## 最新单模型协议

只在 M1 执行 21,700 次实际更新。M0 的已有初始化、测试和临时试跑不作为外部基线，未出现正式优化器步骤。此前的 Dense 调度已撤下。B0_N5 加载本地 `checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`，按其自身 4 轮共享核心和相邻 `dataset_stats.json` 使用 Min-Max。该模型仅作外部推理。官方配套统计与 M1 Z-score 隔离。归一化与检查点散列见 checks/official_contract.json 及 summary_metrics.json。N=2 复用既有 1,922 局成功，N=5 做新 2,000 局闭环。

正式训练后先在同一张卡比较 7 个固定设置，batch=1 和 batch=4 各预热 25 次、计时 100 次。M1 以 K1 N5、K2 N5、K1 N7、K2 N4 分别作为 E1a、E1b、E1d、E1c。按 batch=1 规划总延迟均值决定 E1d_N6，当 N=6 距 E1b 严格近于 N=7 时才加评，N=7 始终保留。每个配置独立完成录制、逐局核对和全量配对。

## 实测门禁

下列值直接来自本轮检查记录，null 表示未测。耗卡试跑和正式训练日志分开归档。

```json
{
  "status": "PASS",
  "data": {
    "device": "CPU",
    "dtype": "float32",
    "stats_sha256": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
    "file_sha256": "1f385bc207c21b20c4e9390a9cbe47efc5454839a7a67ace276de2dd10583718",
    "action": {
      "max_abs_error": 1.1920928955078125e-07,
      "max_abs_z": 9.058024406433105,
      "abs_gt_1": 424957,
      "abs_gt_5": 1059,
      "near_zero": []
    },
    "state": {
      "max_abs_error": 2.384185791015625e-07,
      "max_abs_z": 5.684329986572266,
      "abs_gt_1": 584440,
      "abs_gt_5": 178,
      "near_zero": []
    },
    "max_physical_abs": 0.9375,
    "gripper": "0/0.5/1 -> +1/0/-1",
    "synthetic_near_zero_and_mask": {
      "fields": [
        "a",
        "b"
      ],
      "count": 2,
      "mean": [
        1.0,
        5e-11
      ],
      "std": [
        0.0,
        5e-11
      ],
      "min": [
        1.0,
        0.0
      ],
      "max": [
        1.0,
        1e-10
      ],
      "near_zero": [
        true,
        true
      ],
      "floored_indices": [
        0,
        1
      ],
      "transform": [
        "zscore",
        "zscore"
      ],
      "center": [
        1.0,
        5e-11
      ],
      "scale": [
        1e-06,
        1e-06
      ]
    },
    "loss_from_injected_padding": 0.0,
    "fm_inversion_error": 2.384185791015625e-07,
    "checkpoint_rejected": [
      "stats_sha256",
      "stats_file_sha256",
      "stats",
      "missing"
    ],
    "valid_rows": 277713,
    "status": "PASS"
  },
  "fp32_model": {
    "device": "cpu",
    "dtype": "FP32",
    "window": 147239,
    "time_1000": [
      286.864990234375
    ],
    "shared_parameters_identical": true,
    "beta2_initial": 0.5,
    "A_std": 0.020052848383784294,
    "k1_max_abs": 0.0,
    "k2_max_abs": 0.0,
    "observed_action_1based": [
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30
    ],
    "visual_key_projections": [
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1
    ],
    "same_cache_and_rope_and_time": true,
    "cache_versions_unchanged": true,
    "tail_uses_original_time": true,
    "packed_max_abs": 1.6540288925170898e-06,
    "step0_delta2": 0.0,
    "visual_k_v_grad_norm_layer_15_by_branch": [
      [
        0.0019585108384490013,
        0.003925609402358532
      ],
      [
        0.0019585289992392063,
        0.00392561499029398
      ]
    ],
    "backward_1": {
      "loss": 2.6286702156066895,
      "grads": {
        "e2": 0.5150322914123535,
        "b2": 0.0,
        "norm.weight": 0.0,
        "A_re.weight": 0.0,
        "B_re.weight": 0.46877071261405945,
        "visual_layer_1_k": 0.20337814092636108,
        "visual_layer_30_v": 0.6926023960113525
      },
      "grad_norm": 19.379268646240234,
      "unused": []
    },
    "backward_2": {
      "loss": 2.6183671951293945,
      "grads": {
        "e2": 0.5142489671707153,
        "b2": 1.3516847729988513e-07,
        "norm.weight": 4.264410051746381e-07,
        "A_re.weight": 1.186292229249375e-05,
        "B_re.weight": 0.4671417772769928,
        "visual_layer_1_k": 0.20334617793560028,
        "visual_layer_30_v": 0.6886579990386963
      },
      "grad_norm": 19.323408126831055,
      "unused": []
    },
    "status": "PASS",
    "duration_s": 43.360607951999555,
    "packed_eligible": true,
    "optimizer_step_discarded": true
  },
  "cpu_flow": {
    "purpose": "CPU_STEP_ZERO_ONLY",
    "device": "cpu",
    "image_shape": [
      1,
      3,
      224,
      448
    ],
    "latents_shape": [
      1,
      16,
      1,
      28,
      56
    ],
    "visual_blocks": 30,
    "action_blocks_N5": {
      "1": 150,
      "2": 200
    },
    "vae_fp32_vs_cached_bf16_cosine": 0.9999024868011475,
    "vae_fp32_vs_cached_bf16_rmse": 0.006410839501768351,
    "output_shape": [
      32,
      7
    ],
    "max_abs_K1_K2_N5": 0.0,
    "episodes": 0,
    "status": "PASS"
  },
  "sharded_update": {
    "status": "PASS",
    "world": 8,
    "steps": 5,
    "max_parameter_error": 0,
    "ema_error": 0,
    "moment_error": 0
  },
  "performance": {
    "utc": "2026-12-17T13:55:52.951161+00:00",
    "only_training_model": "M1",
    "selected": "a1",
    "layout": [
      8,
      8
    ],
    "recompute": true,
    "pack": true,
    "slowdown": 0.06352668291335095,
    "retired_dense_dry_run": {
      "step_s": 4.56263081726316,
      "eta_h": 27.502524648502934,
      "max_alloc_gib": 28.810035705566406,
      "max_reserved_gib": 28.998046875,
      "min_free_gib": 9.10675048828125,
      "max_wait": 0.0002522232534018722
    },
    "models": {
      "M1": {
        "step_s": 4.8524796184421195,
        "eta_h": 29.249668811164998,
        "max_alloc_gib": 29.31539011001587,
        "max_reserved_gib": 29.490234375,
        "min_free_gib": 8.61456298828125,
        "max_wait": 0.000215998284663434
      }
    },
    "dry_metrics": {
      "sdpa": {
        "rank": 0,
        "step": 2,
        "micro": 0,
        "operators": {
          "aten::scaled_dot_product_attention": 140,
          "aten::_scaled_dot_product_flash_attention": 70,
          "aten::_scaled_dot_product_efficient_attention": 70
        },
        "tf32": true,
        "fused": true,
        "outside_autocast_default": "torch.float16",
        "note": "Initial probe queried the dtype outside the autocast context. See later runtime trace for actual BF16 projections."
      },
      "cuda_event_mean_ms": {
        "input": 4.648115173975627,
        "visual_and_conditioning": 422.0427541097005,
        "action_and_loss": 350.5903086344401,
        "backward_no_sync": 943.2694864908855,
        "backward_with_ddp": 2719.481160481771,
        "clip_and_stats": 41.48527997334798,
        "adam_ema_gather_and_zero": 374.1839579264323
      }
    },
    "comparison_only": "M0 dry was completed before single-model switch, no formal training or E0 evaluations.",
    "estimated_eval_hours": [
      3.3333333333333335,
      5.0
    ],
    "assumption": "5 mandatory + optional E1d_N6, budget 40-50 min/run on eight shared GPUs. R05 C 1841.63 s/7 GPUs.",
    "train_hours": 29.249668811164998,
    "train_steps": 21700,
    "train_source_sha256": "ab5625f1265c387bdd71acf25b45b2273dba7b1cc75c57d2f53bfd34e7c3f960"
  },
  "sampler": {
    "1": {
      "steps": 2170,
      "layout": [
        [
          10,
          10,
          10,
          10,
          10,
          10,
          10,
          10,
          10,
          10,
          10,
          9,
          9
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "2": {
      "steps": 2170,
      "layout": [
        [
          10,
          9,
          9,
          9,
          9,
          9,
          9
        ],
        [
          10,
          9,
          9,
          9,
          9,
          9,
          9
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "3": {
      "steps": 2170,
      "layout": [
        [
          9,
          9,
          9,
          8,
          8
        ],
        [
          9,
          9,
          9,
          8,
          8
        ],
        [
          9,
          9,
          8,
          8,
          8
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "4": {
      "steps": 2170,
      "layout": [
        [
          8,
          8,
          8,
          8
        ],
        [
          8,
          8,
          8,
          8
        ],
        [
          8,
          8,
          8,
          8
        ],
        [
          8,
          8,
          8,
          8
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "5": {
      "steps": 2170,
      "layout": [
        [
          9,
          9,
          8
        ],
        [
          9,
          9,
          8
        ],
        [
          9,
          9,
          8
        ],
        [
          9,
          8,
          8
        ],
        [
          9,
          8,
          8
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "6": {
      "steps": 2170,
      "layout": [
        [
          8,
          7,
          7
        ],
        [
          8,
          7,
          7
        ],
        [
          7,
          7,
          7
        ],
        [
          7,
          7,
          7
        ],
        [
          7,
          7,
          7
        ],
        [
          7,
          7,
          7
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "7": {
      "steps": 2170,
      "layout": [
        [
          10,
          9
        ],
        [
          10,
          9
        ],
        [
          9,
          9
        ],
        [
          9,
          9
        ],
        [
          9,
          9
        ],
        [
          9,
          9
        ],
        [
          9,
          9
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    },
    "8": {
      "steps": 2170,
      "layout": [
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ],
        [
          8,
          8
        ]
      ],
      "sha": "72792836fdefa31aeda2bdc1983f66ff04435c70eebd04d1c4f794e1301a096a",
      "last_batch_valid": 81
    }
  },
  "tail": {
    "sample_size": 8,
    "fp32_max_error": 2.9206275939941406e-06,
    "packed_ms": 76.94489669799805,
    "serial_ms": 93.94739532470703,
    "pack": true
  },
  "config": {
    "cards": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7
    ],
    "sharing": true,
    "optimizer": "DDP + sharded FP32 fused AdamW and EMA",
    "allocator_reserve_gib": 5,
    "shards": [
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ],
      [
        8,
        8
      ]
    ],
    "micro_cap": 10,
    "accum": 2,
    "workers": 2,
    "pack": true,
    "recompute": true,
    "init_sha256": "b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed",
    "stats": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
    "attempt": "a1"
  },
  "attempts": [
    {
      "config": {
        "cards": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7
        ],
        "sharing": true,
        "optimizer": "DDP + sharded FP32 fused AdamW and EMA",
        "allocator_reserve_gib": 5,
        "shards": [
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ]
        ],
        "micro_cap": 10,
        "accum": 2,
        "workers": 2,
        "pack": true,
        "recompute": false,
        "init_sha256": "b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed",
        "stats": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
        "attempt": "a0"
      },
      "results": {},
      "reason": "OOM"
    },
    {
      "config": {
        "cards": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7
        ],
        "sharing": true,
        "optimizer": "DDP + sharded FP32 fused AdamW and EMA",
        "allocator_reserve_gib": 5,
        "shards": [
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ]
        ],
        "micro_cap": 10,
        "accum": 2,
        "workers": 2,
        "pack": true,
        "recompute": true,
        "init_sha256": "b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed",
        "stats": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
        "attempt": "a1"
      },
      "results": {
        "M1": {
          "name": "M1",
          "step": 100,
          "config": {
            "cards": [
              0,
              1,
              2,
              3,
              4,
              5,
              6,
              7
            ],
            "sharing": true,
            "optimizer": "DDP + sharded FP32 fused AdamW and EMA",
            "allocator_reserve_gib": 5,
            "shards": [
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ],
              [
                8,
                8
              ]
            ],
            "micro_cap": 10,
            "accum": 2,
            "workers": 2,
            "pack": true,
            "recompute": true,
            "init_sha256": "b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed",
            "stats": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
            "attempt": "a1"
          },
          "device_metrics": [
            {
              "physical": 0,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.62432861328125,
              "wall_s": 491.56706258199847,
              "steady_s": 460.9855637520013,
              "data_wait_fraction": 0.000215998284663434
            },
            {
              "physical": 1,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.64971923828125,
              "wall_s": 491.5624892199994,
              "steady_s": 460.9794596460015,
              "data_wait_fraction": 0.00018799217667757947
            },
            {
              "physical": 2,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.63214111328125,
              "wall_s": 491.5621776620028,
              "steady_s": 460.9845379340004,
              "data_wait_fraction": 0.00017199062320638703
            },
            {
              "physical": 3,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.63800048828125,
              "wall_s": 491.56223137399866,
              "steady_s": 460.98291987500124,
              "data_wait_fraction": 0.0002033653481284319
            },
            {
              "physical": 4,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.61456298828125,
              "wall_s": 491.5617165460026,
              "steady_s": 460.98057170200263,
              "data_wait_fraction": 0.0002014437520521152
            },
            {
              "physical": 5,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.66925048828125,
              "wall_s": 491.56044094000026,
              "steady_s": 460.9836114080026,
              "data_wait_fraction": 0.00019604500199372194
            },
            {
              "physical": 6,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.67510986328125,
              "wall_s": 491.55949465899903,
              "steady_s": 460.9816300069979,
              "data_wait_fraction": 0.00019354192923594571
            },
            {
              "physical": 7,
              "peak_reserved_gib": 29.490234375,
              "peak_alloc_gib": 29.31539011001587,
              "margin_gib": 8.68292236328125,
              "wall_s": 491.5602255220001,
              "steady_s": 460.98392645700005,
              "data_wait_fraction": 0.00018376474563502516
            }
          ],
          "steady_steps_s": 0.20608020612790298,
          "peak_reserved_gib": 29.490234375,
          "min_free_gib": 8.61456298828125,
          "eta_full_seconds": 105298.80772019399,
          "max_data_wait": 0.000215998284663434,
          "total_wall_s": 491.56706258199847,
          "gpu_hours": 1.092371250182219,
          "unused": [],
          "finite": true
        }
      },
      "reason": ""
    }
  ],
  "distributed_dry_run": {
    "M1": {
      "name": "M1",
      "step": 100,
      "config": {
        "cards": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7
        ],
        "sharing": true,
        "optimizer": "DDP + sharded FP32 fused AdamW and EMA",
        "allocator_reserve_gib": 5,
        "shards": [
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ],
          [
            8,
            8
          ]
        ],
        "micro_cap": 10,
        "accum": 2,
        "workers": 2,
        "pack": true,
        "recompute": true,
        "init_sha256": "b29382988d3fcf32a5f2973ceaefde3c5f70d0ea442dfaa451f7f792ef7da6ed",
        "stats": "d00704a5c3280d4361ba0fa4abb3d73d97c8198d797557a65b71a9aaf063b920",
        "attempt": "a1"
      },
      "device_metrics": [
        {
          "physical": 0,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.62432861328125,
          "wall_s": 491.56706258199847,
          "steady_s": 460.9855637520013,
          "data_wait_fraction": 0.000215998284663434
        },
        {
          "physical": 1,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.64971923828125,
          "wall_s": 491.5624892199994,
          "steady_s": 460.9794596460015,
          "data_wait_fraction": 0.00018799217667757947
        },
        {
          "physical": 2,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.63214111328125,
          "wall_s": 491.5621776620028,
          "steady_s": 460.9845379340004,
          "data_wait_fraction": 0.00017199062320638703
        },
        {
          "physical": 3,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.63800048828125,
          "wall_s": 491.56223137399866,
          "steady_s": 460.98291987500124,
          "data_wait_fraction": 0.0002033653481284319
        },
        {
          "physical": 4,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.61456298828125,
          "wall_s": 491.5617165460026,
          "steady_s": 460.98057170200263,
          "data_wait_fraction": 0.0002014437520521152
        },
        {
          "physical": 5,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.66925048828125,
          "wall_s": 491.56044094000026,
          "steady_s": 460.9836114080026,
          "data_wait_fraction": 0.00019604500199372194
        },
        {
          "physical": 6,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.67510986328125,
          "wall_s": 491.55949465899903,
          "steady_s": 460.9816300069979,
          "data_wait_fraction": 0.00019354192923594571
        },
        {
          "physical": 7,
          "peak_reserved_gib": 29.490234375,
          "peak_alloc_gib": 29.31539011001587,
          "margin_gib": 8.68292236328125,
          "wall_s": 491.5602255220001,
          "steady_s": 460.98392645700005,
          "data_wait_fraction": 0.00018376474563502516
        }
      ],
      "steady_steps_s": 0.20608020612790298,
      "peak_reserved_gib": 29.490234375,
      "min_free_gib": 8.61456298828125,
      "eta_full_seconds": 105298.80772019399,
      "max_data_wait": 0.000215998284663434,
      "total_wall_s": 491.56706258199847,
      "gpu_hours": 1.092371250182219,
      "unused": [],
      "finite": true
    }
  }
}
```
