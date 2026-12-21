# LIBERO 实验运行清单与数据回传规范（供 Jiemin 执行）

框架、模块训练、各组差异和统计口径见 [LoopSkip 实验说明](../../docs/LoopSkip_LIBERO.md)。本次按下方双时域流程执行。后面的五步流程保留单组运行入口，两套流程共用部分输出路径，请勿并发重复启动。

## 预测 8 步、执行 8 步与 32/10 对照

两组都使用同一份官方 LoopedWAM 教师、示范、初始状态和噪声种子。每次重规划生成一个动作块。教师保持原生 32 步，8/8 学生仅对 8 个动作做注意力、去噪和回归。蒸馏中间步用同一时刻的教师轨迹补齐教师输入的后 24 步。8/8 没有额外的前瞻动作，路由器该部分特征置零。32/10 学生保留 22 步前瞻。两组分别训练权重、提取 Oracle 和拟合路由器，按任务留出整条示范验证。

主比较使用联合路由、自动视觉深度、2 个去噪步及阈值 0.08/0.16。两组另测 G1、G6 和 fast 阈值。每组 4 套件各 10 任务，每任务 50 个官方初态。四套件成功率等权平均达到 98.5% 需要至少 1970/2000 局成功。快速测试、未完成的套件和教师结果不计入学生达标判断。8/8 文件名或实验名以 `h8_e8_` 开头，32/10 保留原名。结果汇总在 `paired_stats_and_plots/master_table.csv`，初态不一致时跳过对应的配对检验。

本次使用首帧缓存。设置 `OBS_ONLY=1` 后，准备脚本会抽取首批样本，用上游九帧输入验证首帧编码逐元素一致。训练脚本按配置每 250 个更新保存一次恢复点。已有数据、配置和运行中作业时无需重复准备。全新工作区先执行 `bash init_workspace.sh`，确保仿真代码也已检出。

### 当前服务器的闭环评测和训练监控

官方基线和学生共用 `loopskip.wam.eval_libero` 入口。脚本在 `easywam` 中加载 `/home/shared/RoboSIM/vla-evaluation-harness/src`，使用框架的 Python API、同步执行器、动作缓冲和逐步记录。每张卡对应一个本机服务，使用随机回环端口。直接调用模块前先从项目根目录执行 `source scripts/wam_libero/harness_env.sh`。如在相同基础环境中新建工作区，可用下列命令补齐本机额外依赖。

```bash
python -m pip install --target outputs/wam_runs/harness_deps \
    'anyio==4.16.0' 'jsonargparse[signatures]==4.54.0' 'lazyregistry==0.4.0' 'rich==15.0.0'
```

每任务保留一份原有格式的 JSON。新增的 `evaluator` 给出框架版本、`eval_id` 和记录目录。原始 SQLite、逐步动作和状态 JSONL 位于 `outputs/wam_runs/harness/<实验名>/<套件>/taskNN/`。只有齐全且没有框架错误的任务才进入汇总。中断后复用已完成的任务。迁移前的教师 40 个任务及 LoopedWAM-E Kₐ=1 的 Spatial 任务 0–6 均来自上游原生评测器，保留原文件。混合来源的汇总在 `evaluator_tasks` 中分开计数。检查 3090 延迟仍使用第 5 步的独立计时脚本。

首帧训练时使用 PyTorch SDPA、教师动作块编译和按卡上可用显存调整的重计算策略。每步指标见 `outputs/wam_libero/*/metrics.jsonl`。运行 `python scripts/wam_libero/inspect_training.py` 可刷新 `outputs/wam_runs/inspection/training.json` 以及同目录中的损失和耗时图。检查 `invalid_lines` 和 `bad_block_starts` 是否为空。前者标记非有限值和更新编号等异常，后者标记未覆盖全部 21 种组合的分组。

```bash
# 训练环境
OBS_ONLY=1 CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 bash scripts/wam_libero/01_prepare_data_and_teacher.sh
study=scripts/wam_libero/06_horizon_study.sh
for h in 8 32; do
    OBS_ONLY=1 bash "$study" configure "$h"
    CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 bash "$study" train "$h"
    ROUTER_GPU=4 bash "$study" route "$h"
done
# 切换至 LIBERO 仿真环境
for h in 8 32; do
    EVAL_GPUS=4,5,7 bash "$study" paired "$h"
done
EVAL_GPUS=4,5,7 bash "$study" core 32
EVAL_GPUS=4,5,7 bash "$study" full 32
```

32/10 的 `paired` 先执行 `quick`。`core` 复用已有同配置任务结果，再补官方基线和消融。`full` 补全逐项归档要求，已有的子集会补测其余套件。之后在独占 RTX 3090 上执行第 5 步。若只需要跑全量、无需中间表，可以省去 `core`。

主实验的四套件成功率、宏平均和达标状态见 `paired_stats_and_plots/horizon_comparison.json`。每组主实验完成后自动更新。另见 `env_and_hardware/horizon_study.json` 中的运行环境和代码版本。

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

# 4a. 只测 Spatial 与 LIBERO-10，每任务 20 局，共 4 组
TIER=quick EVAL_GPUS=0,1,2,3,4,5 bash scripts/wam_libero/04_eval_all_libero.sh

# 4b. 6 组四套件主表与 4 组 Spatial + Long 子集
TIER=core EVAL_GPUS=0,1,2,3,4,5 bash scripts/wam_libero/04_eval_all_libero.sh

# 4c. 24 组四套件正式实验，含 4 个官方基线
TIER=full EVAL_GPUS=0,1,2,3,4,5 bash scripts/wam_libero/04_eval_all_libero.sh

# 5. [独占单张空闲 RTX 3090] 测量 Batch=1 真实墙钟延迟及 VAE / Video Prefill / Router / Action 分项耗时
PROFILE_GPU=7 bash scripts/wam_libero/05_profile_latency_3090.sh
```

---

## 二、必须落盘并回传的数据目录清单

最后运行 `python -m loopskip.wam.collect_results results/libero`。审查范围包含 24 组 32/10 正式实验、4 组 quick、4 组 8/8、两套训练日志和 41 项 3090 计时。检查 `audit_status.json` 中的 `missing_checklist`、`run_problems` 和 `missing_timing_tags`，三者均为空才表示归档清单齐全。只跑单组或仍有实验在进行时会显示缺项。

1. **`env_and_hardware/`**
   * `eval_host_manifest.json` 记录评测机器，`profile_host_manifest.json` 记录独占计时机器，`horizon_study.json` 记录本次配置和来源。
2. **`training_logs/`**
   * `stage1_skip7_metrics.jsonl` 与 `stage1_wam_skip.yaml`：Stage 1 每步的 `local` / `end` / `grip` / `anchor` 损失、梯度范数与耗时。
3. **`oracle_and_router_fit/`**
   * `joint_train.jsonl`、`state_train.jsonl`、`skip_train.jsonl`、`loop_train.jsonl`、`labels_manifest.json` 记录回归损失、分类准确率、Oracle 一致率、平均深度和挡位分布。两个时域均仅对 Joint 和 State 校准 12 层目标。Skip 和 Loop 的 `label_mode` 为 `fixed`，`epsilon` 为 `[0.08, 0.16]`。用 `single_gear` 排查标签或预测是否集中在同一挡位。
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
