# LIBERO 实验运行清单与数据回传规范（供 Jiemin 执行）

本目录 **`results/libero/`** 受 Git 版本控制（已自动忽略 `.mp4` 大视频文件与 `outputs/` 模型权重，仅保留全部 `.json` / `.jsonl` / `.csv` / `.png` 实验数据）。跑完实验后直接将 `results/libero/` 提交推送回仓库，即可直接用于论文第 4 章图表与显著性分析。

---

## 一、五步一键执行流程

> **环境说明**：
> * 步骤 1–3（数据预处理、Stage 1 4×A800 蒸馏、Stage 2 路由器训练）与步骤 5（独占 3090 延迟测试）在主环境（PyTorch + Wan2.1 依赖）运行；
> * 步骤 4（LIBERO 四套件 40 任务闭环仿真）在安装了 `LIBERO` + `robosuite==1.4.0` 的仿真环境运行（设置 `MUJOCO_GL=egl`）。

```bash
# 1. 下载 Wan2.1 VAE/T5、官方 LoopedWAM 预训练权重与 LIBERO LeRobot 数据，预计算文本与潜变量缓存 (~42 GB)
GPUS=4 bash scripts/wam_libero/01_prepare_data_and_teacher.sh

# 2. [4x A800] Stage 1：蒸馏 7 挡跳层+循环 (4/6/9/12/18/24/30 层) + 12L/30L 快慢感知 Prefill (10 epochs)
GPUS=4 bash scripts/wam_libero/02_train_stage1_a800.sh

# 3. [单卡] Stage 2：提取接触感知离线 Oracle，训练免重训误差预测型 2D Router、1D State、Skip、Loop 与 VideoFastGate
ROUTER_GPU=0 bash scripts/wam_libero/03_train_stage2_routers.sh

# 4a. [多卡仿真 · 先跑 1.5 小时快速验喜报] 只测 Spatial + LIBERO-10 × 20 局（4 组核心对照）
TIER=quick EVAL_GPUS=0,1,2,3,4,5 bash scripts/wam_libero/04_eval_all_libero.sh

# 4b. [多卡仿真 · 确认有效后跑精简论文全套 (~8h)] 5 组四套件全量主表 + 4 组 Spatial+Long 核心消融（默认 TIER=core；若需全量 24 组设 TIER=full）
TIER=core EVAL_GPUS=0,1,2,3,4,5 bash scripts/wam_libero/04_eval_all_libero.sh

# 5. [独占单张空闲 RTX 3090] 测量 Batch=1 真实墙钟延迟及 VAE / Video Prefill / Router / Action 分项耗时
PROFILE_GPU=7 bash scripts/wam_libero/05_profile_latency_3090.sh
```

---

## 二、必须落盘并回传的数据目录清单

请确认以下子目录内均已生成对应结果文件（最后运行 `python -m loopskip.wam.collect_results results/libero` 检查 `missing_checklist` 为空数组 `[]`）：

1. **`env_and_hardware/`**
   * `eval_host_manifest.json`：Git commit、PyTorch/CUDA 版本、评测与计时 GPU 型号。
2. **`training_logs/`**
   * `stage1_skip7_metrics.jsonl` 与 `stage1_wam_skip.yaml`：Stage 1 每步的 `local` / `end` / `grip` / `anchor` 损失、梯度范数与耗时。
3. **`oracle_and_router_fit/`**
   * `joint_train.jsonl`、`state_train.jsonl`、`skip_train.jsonl`、`loop_train.jsonl`、`labels_manifest.json`：各路由器的误差回归损失、Oracle 一致率、验证集平均选中层数与 7 挡分布直方图。
4. **`baselines/`**
   * `teacher_loopedwam_n10/`（官方 30L 教师，`N=10`）
   * `loopedwam_e_ka{1,2,4}_n2/`（官方 `LoopedWAM-E` 三个固定循环预算，`N=2`）
5. **`static_gears/`**
   * `static_g{0..6}_n2/`：统一 `LoopedWAM-Skip` 权重分别锁死在单挡（`4L / 6L / 9L / 12L / 18L / 24L / 30L`）下的四套件 2000 局成绩（验证“浅挡快系统保简单任务、深挡慢系统提复杂接触任务”）。
6. **`dynamic_routing/`**
   * `joint2d_dual_{tight,balanced,fast,ultrafast}_n2/`：**单个免重训 2D Router 权重**在线调节 4 组阈值扫出的完整 Pareto 前沿（含逐局 `initial_state_sha256`、逐次规划的 `video_depth`、`action_depths`、`contact_delta`、`gripper_cmd` 与 `jerk_2nd_mse`）；
   * `joint2d_dual_balanced_n{5,10}/`：不同去噪步数 `N=5, 10` 表现；
   * `state_full30_n2/`（1D 纯状态路由）、`skip_full30_n2/`（纯跳层 `0..3`）、`loop_full30_n2/`（纯循环 `3..6`）、`oracle_n2/`（在线 Oracle 上界）。
7. **`ablations/`**
   * `ablation_action_only_full30_n2/`：只跳动作 DiT、固定 30L Video Prefill（对比双专家快慢联动的端到端加速贡献）；
   * `ablation_discrete_ce_router_n2/`：离散交叉熵分类头 vs 误差预测回归头；
   * `ablation_rolling_noise_n2/`：每次重规划随机噪声 vs 固定查询噪声对成功率与 Action Jerk 的影响。
8. **`latency_3090/`**
   * `latency_breakdown.jsonl`：独占 RTX 3090 上 `Batch=1` 的 `mean/p50/p95_total_ms`、`chunk_hz`、`mean_vae_ms`、`mean_video_prefill_ms`、`mean_router_ms`、`mean_action_denoise_ms`、`peak_vram_mb` 与挡位直方图。
9. **`paired_stats_and_plots/`**（由 `collect_results.py` 自动汇总生成）
   * `master_table.csv`：全部实验的主表（四套件分项成功率 + 40 任务宏平均 + 95% Wilson CI + 平均深度 + Jerk + 3090 实测延迟/Hz）；
   * `paired_comparisons.json`：校验 `initial_state_sha256` 后的配对 Bootstrap 95% CI 与 exact McNemar p 值；
   * `pareto_frontier.png`、`waveform_*.png`、`audit_status.json`。
