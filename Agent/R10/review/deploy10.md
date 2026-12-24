# R10 部署与 G1 核验

## 断点与层映射

R10 的 C3 指 R09 的 C 组第 6,510 步。R08 第 30 轮 EMA 只提供冻结矩阵。R10 的 C6 仅取续训终点第 13,020 步的 EMA 因子。两个端点都从完整训练断点读出在线 A、B 和对应 EMA，校验发布标记、SHA256、形状、FP32、有限性及存储相互独立。C3 另核对 R09 的归档 EMA 和训练结果。C3 的在线因子散列为 `56deec47d08778f43f61010d2a39f9ccfe19adb49f904095363a3fac951398c6`，EMA 散列为 `bbc178edd28a278f16ec88385da0fc6e68cc67f7e87ca2d99de2efe6bfd7560f`。可参见 [G1](../checks/G1.json) 和 [C3 逐层证据](../checks/deploy_C3_matrices.json)。

[部署代码](../src/deploy10.py) 第 22–121 行按 R09 的顺序在 CPU 上以 FP32 计算 W + B @ A。缩放 alpha/r 为 1。只对物理块 3–8 的 q/k/v/o 计算 24 次，写回 student_action 与 mot.mixtures.action 两条共享路径。逐项比较原有 step_condition、统计量和其他权重。上游 third_git/LoopedWAM/src/loopedwam/models/elastic.py 的 load_elastic 先读取父模型，随后严格加载 student_action 与 step_condition。检查 338 处别名的数值和底层存储，为 mot、student_action、proprio_encoder、step_condition 记录 1,021 项形状和散列。C3 两条路径共 48 个目标项，其余 973 项均与基座相同。24 个物理增量对独立 FP64 收缩的最大残差为 2.811×10⁻⁸ 以内。

C3 只在内存中重建，与 R09 原始已验收 C_ep3_merged.pt 对齐，SHA256 为 `97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d`。C6 使用 R10 的 weights/C6_ep6_merged.pt，采用同盘临时写入、同步和重读、原子改名、目录同步及 JSON 发布标记。C6 必须得到 checks/merge_C6.json 的通过记录后才能评测。

## B4 干净加载检查

部署脚本第 123–229 行在只读输入下固定动作噪声种子 42，使用原生 easywam、SDPA、BF16 autocast 和 FP32 权重。4 个样本分别来自 4 套件，另用 3 槽有效和 1 槽有效的 B4 覆盖静态占位。每次完成五轮去噪，取每步速度与欧拉更新、反归一化后动作和夹爪映射后命令共 36 项输出散列。推理时禁止访问训练标签与观测 latent 缓存。

C3 实测 GPU 2，UUID 为 `GPU-e846c8a6-3b0e-d274-498f-784b1717edce`。规范进程先验证实际装入在线张量，再在独立推理副本中装入 EMA，测量未合并前向后，按 24 处目标将矩阵折叠并移除全部适配器。另起进程用 R08 原生加载器读取已合并模型，逐层验证权重并对照 36 项输出。这两份合并实现和 R09 原始 C3 部署记录（checks/merge_C.json）逐位相同。未合并与合并计算因 BF16 运算顺序不同，物理动作最大绝对差 0.003662109375，夹爪翻转为 0。这项比较单列，未用于放宽逐位一致要求。

## 复现

从 R10 目录执行，部署脚本按 UUID 选择有余量的单卡并使用独立进程组，无需占用端口。启动时间、显存、设备、进程号、实际命令、子日志和脚本签名记录于 [部署日志](../logs/deploy10.jsonl)。

```bash
source env.sh
"$TRAIN" src/deploy10.py G1
# 第 13,020 步发布后
"$TRAIN" src/deploy10.py C6
"$TRAIN" src/deploy10.py check C6
```

若对应端点的检查记录已通过，入口会先重新核对权重、源码和断点散列再返回。重读证据保存在 checks/deploy_C3_matrices.json 与 checks/deploy_C6_matrices.json。B4 自检以真实机器人任务的仿真结果另做 G4。
