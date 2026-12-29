# R23 策略与 Router 复核入口

本页说明代码和执行顺序。阶段完成情况以同一 run_id 的 STATUS.json、原始日志及以下签名文件为准。所有参数均在 WORK 下解析，训练入口要求显式 WORK、run_id、manifest。恢复沿用相同命令及输入，不扫描权重或结果目录。

## 官方策略

官方 LoopedWAM 源码在 `deps/LoopedWAM`，提交 `51aac2536c4857275a66f0229ad02a1351a5c341`，来源 [anhdao69/LoopedWAM](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341)。官方作者策略在 `experiments/robotwin/loopedwam_policy/deploy_policy.py`，两个执行入口共用其 packed_image 和 Policy。原生直连还用作者的 reset_model 和 step 队列。模型加载时校验弹性 student_action、step_condition、本体与动作维度、冻结状态。装载实测见 `checks/policy_smoke.log`，只包含权重与 UMT5 编码核验。GPU 忙时 stream 模式在 CPU 查找 BF16 嵌入行，其余 UMT5 运算逐层使用 GPU，保留官方编码器、精度、mask 和缓存语义。

`src/policy_r23.py` 通过实际调用观察器记录每次完成的原槽、物理块、步长、预填充次数、噪声和输入摘要。每次请求的 policy.pt 包含当前图像张量、归一化本体、有效文本条件、初噪、完整归一化和反归一化动作。F60 使用作者原生 action_core。其他路径仅替换这一函数，逐个调用作者的 _block，索引取自原 virtual_schedule。规划校验表在 `checks/policy_routes_planned.json`，实际调用需在已完成的工程输入上运行下列命令并检查 validation.json。

```bash
source "$WORK/bin/active"
cd "$WORK"
python src/policy_validate.py --work "$WORK" --run-id "$RUN_ID" --plan-dir "$ENGINEERING_PLAN" --output "$WORK/checks/policy_actual"
```

## 训练与校准

`src/router_labels.py` 检查轨迹分割和原始文件摘要。按每 24 步取当前观测，窗口 32 步。仅使用有效且位于前 24 步的动作作为 Z-score 空间均方误差监督。每个训练窗评估 P42 和由 run_id、训练种子、轨迹与时刻确定的三种拆分，校准窗比较所有拆分。各路径复用同一份视觉 KV 和 CPU 42 噪声。预算阶段在已冻结的 42 档决策旁增加基于同一 U 的 39、45 标签。实际轨迹、有效 mask、参考命令、各路径动作和原槽均在分轨迹 .pt 内，路径键由 `router_labels.label_path` 计算。各轨迹有独立锁和摘要。

`src/router.py` 只接收 5646 维当前特征，分别为末层视觉 V 均值 1536、有效 UMT5 token 表示均值 4096、归一化本体 14。仅训练轨迹参与均值和方差估计。三路投影到 24、24、16 维，Selector 学习 20 种拆分对 P42 的对数误差改善，Gate 另学胜负。按预测改善最大值提案，Gate 分数为该预测值加 0.25 倍胜负 logit 的双曲正切。全局阈值在隔离校准窗最大化总对数误差改善，拒绝时 42 档执行 P42，仍保存 U。

`src/router_fit.py` 另训两路预算收益，分别比较 39 和 45 与冻结的固定规则。重放标签要求三支的输入、特征、指令、CPU 初噪和提案相同，且有已通过的前缀重放记录。按母轨迹均衡采样，有效母轨迹数量决定终局监督权重，上限 0.35。没有可用分叉时仅学习同窗示范动作误差，无法直接识别单次规划对终局成败的因果效应。控制器在 39、42、45 三个效用中取最大值，三个值分别为 g39+λ、0、g45−λ。以校准活跃请求选择令平均调用最接近 42 的单一 λ，不设置在线配额。冻结前的投影均值应与最终 Dev 实测分开报告。

```bash
common=(--work "$WORK" --run-id "$RUN_ID")
python src/router_train.py pilot "${common[@]}" --manifest "$WORK/raw/pilot.jsonl"
train=("${common[@]}" --manifest "$FULL_MANIFEST")
python src/router_train.py labels "${train[@]}"
python src/router_train.py fixed "${train[@]}"
python src/router_train.py budget_labels "${train[@]}"
python src/router_train.py adaptive "${train[@]}" "${BRANCH_ARGS[@]}"
python src/router_train.py freeze "${train[@]}" --calibration "$CAL_REQUESTS" --plan-dir "$ENGINEERING_PLAN"
python src/router_train.py verify "${train[@]}" --plan-dir "$ENGINEERING_PLAN"
```

标签两阶段可附加 `--num-shards N --shard-id I`，以轨迹估算开销分派互斥工作。BRANCH_ARGS 为 `(--branches "$FORK_JSONL")` 或空数组。校准清单每行包含 run_id、split 为 cal 和 plan_dir。监督和校准不得输入 Dev 或正式评测结果。正式评测策略加载路径为 `router/frozen/Fixed42.pt` 与 `router/frozen/Adaptive.pt`，先检查 `router/frozen/verified.json`。每个拟合阶段在 progress.json 记录该阶段独立累计更新数，在 resume.pt 写入优化器及 RNG 状态。

## 独立 B1

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python src/router_b1.py "${common[@]}" --gpu-uuid "$GPU_UUID" --plans "${ENGINEERING_PLANS[@]}" --output "$B1_OUTPUT"
```

每输入两次预热并交错 AB、BA 各五轮。测量从原生 RGB 处理到 CPU 动作包，包含 Router 与一次预填充，T5 使用已预热的指令。CUDA 同步包围计时区间，排除事后摘要与写盘。GPU UUID、外部显存预留和同期进程利用率均记录在输出内，争用或遥测缺失时保留 B1_PENDING。
