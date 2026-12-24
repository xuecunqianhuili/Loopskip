from common import OUT, DATA, ROOT, RAW, NATIVE, VAE, DIT, HARNESS, SHA, COMMIT, SHA_CFG, STATS, read, digest
import json

C = OUT / "checks"


def audit(summary):
    hw = read(C / "devices.json")
    init = summary["initialization"]
    data = read(STATS)
    deps = read(C / "dependencies.json")
    cfg = summary.get("run_config") or {}
    fields = (OUT / "src/fields.md").read_text()
    tests = summary["gate1"]
    lines = [
        f"""# L30-V1 架构和运行审计

**{summary["stage"]["label"]}** · Gate 0 {summary["gate0"]["status"]} · Gate 1 {tests["status"]}。当前状态和失败原因见同目录 RETURN.md。时间均为 UTC。

## 现场与隔离

起点为 `{ROOT}` 提交 `90abcd412fb41598a4292b3224ef90a0bcf3a873`，上游 LoopedWAM 提交 `51aac2536c4857275a66f0229ad02a1351a5c341`。原工作树已有改动，清单见 checks/baseline_git.txt。本轮变更仅在指定实验目录和 Agent 报告、备份。checks/before.log 记录开工时 /home 约 17 TiB 可用、56 个可见 CPU 核、本用户无 tmux 或 screen 作业、无 R06 训练或 L30 断点。同期另一会话在本目录写入只读核查材料，旧报告已保留。开工时另一用户有训练任务，GPU 0–6 每卡约 41 GiB 占用。没有停止或清理其他作业。用户后续明确授权共用已有作业的显卡，并将卡池扩展为物理 0–7。最初只等待空闲卡的调度器在未开训时替换，原进程未被修改。

新训练器从第 0 步开始，不读取任何旧版模型、EMA、优化器或断点。没有教师、蒸馏项、视频门、路由、训练期选挡、跨规划融合或部署跳层。历史模型只使用结果文件作对照。数据及首帧、文本缓存按 R04 输入清单重算 SHA256，见 checks/cache_hashes.json。所有检查、训练、评测在独立目录内输出。

## GPU 与进程

以下为 {hw["utc"]} 的检查。初始及后续占用见 logs/occupancy.jsonl，训练后每 30 分钟以 logs/watch.jsonl 记录进程占用、显存及趋势。按 R05 UUID 白名单、/proc 物理 minor、PCI 和 EGL 二进制 UUID 一一对应。按 UUID 查询 nvidia-smi，若失败则回退逐卡 NVML。训练启动筛选采用 32 GiB。B0_N5 结束后，2、3 号卡约有 25 GiB 可用，原训练门槛导致评测等待。后续评测按驱动报告的空闲量筛选，要求至少 20 GiB 且超过实测最大预留显存加 10 GiB。本机 batch=1/4 最大值 8.686 GiB。每进程仍扣除 5 GiB 再设置 PyTorch 分配上限。B0_N5 调度切换前的代码差异保留于 logs/baseline/code_diff.patch，全部推理和评测语义保持一致。复查通过才允许在单 UUID 下核实 CUDA PCI、BF16 矩阵乘及真实 EGL 渲染 UUID。空闲集合为 {hw["idle"]}，实际训练分配为 {cfg.get("cards", "未分配")}。

|卡|UUID|PCI|EGL|已用 MiB|计算 PID|本轮 CUDA/BF16/GL|
|---:|---|---|---:|---:|---|---|"""
    ]
    egl = read(C / "egl.json")
    for g in hw["devices"]:
        i = g["id"]
        assert egl[str(i)] == g["visible"]
        tested = (C / f"health_{i}.json").is_file()
        lines.append(
            f"|{i}|{g['visible']}|{g['pci']}|{g['egl']}|{g.get('used_mib', '未知')}|{g.get('pids', '未知')}|{'通过' if tested else '未执行'}|"
        )
    lines.append(f"""
## 预训练来源、完整性和参数

本地原目录只提供 VAE、UMT5 与分词器。用户授权补齐官方权重。锁定 [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) 版本，元数据见 checks/hf_api.json。加载前核验配置、SHA256、全部名称、形状、FP32 有限性、每层 Q 权重指纹和独立存储。

|文件|SHA256|
|---|---|
|{DIT}|{SHA}（{"已验证" if init else "期望值，尚未完成验证"}）|
|{NATIVE}/config.json|{SHA_CFG}|
|{VAE}|38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981|
|{VAE.parent}/models_t5_umt5-xxl-enc-bf16.pth|7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d|
|{NATIVE}/initial.pt|{init.get("init_sha256", "待生成")}|

模型采用原生 Wan 的 30 层视觉专家，宽度 1536、FFN 8960、12 头 × 128。保留头部和所有独立层，不调用上游 donors.py 的 12 层筛选或视觉 FFN 裁剪。动作专家 30 层，宽度 512、FFN 2048，注意力投影同为 12 × 128。逐层使用 donors.resize_action_tensor 的顺序线性插值和 fan-in 缩放，源为同编号原生张量。动作输入 7→512、输出 512→7、本体 8→4096 由 fresh_interfaces(seed=42) 初始化，两模型加载同一份只含初始参数的 initial.pt。无权重跨层或跨专家别名。

视觉与动作通过真实示范动作 FM 联合微调。R04 使用已有策略冻结视觉，本轮沿用上游直训可微视觉路径，首帧 VAE 和 UMT5 固定。视觉 1–29 层及视觉输入、时间、文本投影可训，视觉第 30 层仅 modulation、K、V、norm_k 在动作损失的计算图内。该层仍前向完整执行，末层不连至动作损失的 Q、norm_q、输出投影、交叉注意力、norm3、FFN 和视频生成头冻结，避免 DDP 无梯度参数。动作专家、本体投影、M1 的全部新参数可训。逐张量明细由初始化输出至 checks/M0_parameters.json、checks/M1_parameters.json。
""")
    if init:
        lines.append(
            f"经严格核验共 {init['tensors']} 个原生张量。M0 总计 {init['M0']['total']:,}，可训 {init['M0']['trainable']:,}。M1 总计 {init['M1']['total']:,}，可训 {init['M1']['trainable']:,}。"
        )
    lines.append(f"""
## 注意力、循环和时间

上游 mot.py 和本轮 src/model30.py 均为 Joint Attention。首帧 16×1×28×56 潜码经 1×2×2 patch 得到 392 个视觉 token。视觉只看自身，动作在序列维拼接 [视觉 KV, 动作 KV]。另有文本与本体 token 的 Cross-Attention。视觉每层 K 已经过线性投影、QK-Norm 的 K 分支与三维 RoPE，V 仅线性投影。每次规划只预填一次。训练没有对 KV、h10、h20 或两轮的梯度路径做 detach、原地覆写或 no_grad。只有用于日志的差值副本脱离计算图。动作两个轮次复用相同的 0–31 RoPE 表、t 和第 11–20 层同编号视觉缓存。

动作 D=512。时间嵌入 256→512→512，经 time_projection 得到 AdaLN 条件 [B,6,512]，按实际传入块的向量取 D_c=3072。M1 新增 135,168 个参数，由 RMSNorm(512)、无偏 A(128×512，正态标准差 0.02)、无偏 B(512×128，零)、e2(3072，零)、b2(512，零) 组成。省略 e1，初始 sigmoid(b2)=0.5。前段 0–9，循环 10–19，后段 20–29。第二轮入口为 h10+B A RMSNorm(h20)，仅第二轮中段加 e2。出口为 h20+sigmoid(b2)⊙(第二轮输出−h20)。两个后段使用原始条件。训练共享前段，部署只算指定路径的后段。仅离线只读探针允许丢弃第二轮中的单层。

动作 shift=1，u 均匀采样于 [0,1)，t=1000u，在 z 空间构造 x=(1−u)a_z+uε、v*=ε−a_z。按原生 WanContinuousFlowMatchScheduler.training_weight 的中心时间加权，先对有效动作步及 7 维求均方，再对有效窗口平均。M0 使用单路 FM，M1 为 0.4 和 0.6 加权，完整反传。推理从 u=1 到 0 使用 N 次负步长 Euler，仅最终输出执行一次逆变换。推理前无归一化截断。R05 保留有限性校验和 LIBERO 控制器的物理限幅。

## 数据

原始数据位于 `{RAW}`，训练缓存位于 `{DATA}`。四个 v3.0 分片均只有 train，共 1,712 条示范、277,713 帧、40 条指令。Spatial、Object、Goal、Long 分别为 434/53,229、457/67,309、433/52,895、388/104,280 条示范/帧。重新从 Parquet 读取的原始值、任务、帧时间、轨迹边界与缓存一致。windows.npz 的 SHA256 为 {data["windows_sha256"]}。夹爪命令 0 共 131,565 次，1 共 146,148 次。两个本体夹爪字段的不同值数为 {data["gripper_joint_distinct"]}。无独立验证集，探针固定为 checks/probe_ids.json 中每条指令两个窗口，保留在训练中，标注 IN_DIST_PROBE。

{fields}
统计规范化 JSON 摘要为 `{data["sha256"]}`，文件字节摘要为 `{digest(STATS)}`。每份训练与部署权重同时绑定完整统计量和两个摘要，加载缺失或不一致即退出。触发 floor 的动作列 {data["action"]["floored_indices"]}，本体列 {data["state"]["floored_indices"]}。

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
|DDP|4×32 或 8×16|实际每卡各累积片大小 {cfg.get("shards", "未分配")}，总和固定为 128|
|执行|首帧缓存，混合精度|torchrun、BF16 AMP、SDPA、TF32、fused AdamW、gradient_as_bucket_view=True、find_unused_parameters=False|

最新计划中仅 M1 正式训练。此前 M0 仅有初始化、FP32 单测和 100 步试跑，保留作资源对照。八卡各取 16 个窗口。DDP 保留完整梯度，裁剪后将 FP32 fused AdamW 两个矩与 EMA 按参数元素等分，更新后以 NCCL 汇集全量参数。每个检查点重组完整参数和状态。8 卡微型模型 5 步逐元素对照见 checks/adam_equivalence.json。每个全局批次先按 rank 切分再按累积片切分。各卡损失和乘 world_size/有效全局数，最后一片统一同步。DataLoader 多进程，pin_memory、persistent_workers、prefetch_factor=3，进程数每卡 {cfg.get("workers", "按核数确定")}。当前重算开关 {cfg.get("recompute", "默认关闭")}，初次试跑禁用重算时已在相同视觉前向触及进程显存上限，保留 4 GiB 以上余量后启用。M1 的 2B 后段合批 {cfg.get("pack", "待实测")}，需 FP32 等价且 BF16 更快。

## 独立评测框架

共享 `{HARNESS}`，提交 `{COMMIT}`。检查过 src 相对 HEAD 无变更。解释器 `{deps["interpreter"]}` 只提供 Python 运行环境，实际 vla_eval 来自 `{deps["harness"]}`，未导入 EasyWAM 模型。src/adapter 从 R05 固定观测、环境和会话队列中剥离出策略接口，原始文件散列见 checks/adapter_source.json。新策略接收两幅 224×224 拼接图像、8 维状态和指令，输出有限的 32×7 动作，交由原转换逻辑逐次执行前 10 步。每次规划重新以 CPU seed 42 抽一个 [1,32,7] FP32 高斯，按请求复制，初噪声字节散列 dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5。每轮固定单一权重和 (K,N)，每卡一服务四环境，最多 4 个请求等待 15 ms，禁用 CUDA 图。四套件 40 个整任务，每任务官方初态 0–49，30 步稳定，步限 400/400/400/700。仅未完成或基础设施出错的局可补齐。R05 C 的 40 份 SQLite 与任务 JSON 已逐局核对 2,000 个初态、状态哈希、成败及步数。initial_state_sha256 为稳定后的状态 SHA256，仅用于配对。

## 最新单模型协议

只在 M1 执行 21,700 次实际更新。M0 的已有初始化、测试和临时试跑不作为外部基线，未出现正式优化器步骤。此前的 Dense 调度已撤下。B0_N5 加载本地 `checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`，按其自身 4 轮共享核心和相邻 `dataset_stats.json` 使用 Min-Max。该模型仅作外部推理。官方配套统计与 M1 Z-score 隔离。归一化与检查点散列见 checks/official_contract.json 及 summary_metrics.json。N=2 复用既有 1,922 局成功，N=5 做新 2,000 局闭环。

正式训练后先在同一张卡比较 7 个固定设置，batch=1 和 batch=4 各预热 25 次、计时 100 次。M1 以 K1 N5、K2 N5、K1 N7、K2 N4 分别作为 E1a、E1b、E1d、E1c。按 batch=1 规划总延迟均值决定 E1d_N6，当 N=6 距 E1b 严格近于 N=7 时才加评，N=7 始终保留。每个配置独立完成录制、逐局核对和全量配对。

## 实测门禁

下列值直接来自本轮检查记录，null 表示未测。耗卡试跑和正式训练日志分开归档。

```json
{json.dumps(tests, indent=2, ensure_ascii=False)}
```
""")
    return "\n".join(lines)
