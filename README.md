# LooSkip

**[实验迭代总览（2026-12-14 至 12-21）](docs/EXPERIMENT_HISTORY.md)** 汇总 `Agent/` 与 `experiments/` 的跳层、路由、训练、固定路径和复现性实验。可直接查看[全量评测表](results/libero/history/runs.csv)、[逐任务结果](results/libero/history/tasks.csv)与[配对统计](results/libero/history/paired.csv)。

**LIBERO-40 主实验**请先读 [LoopSkip 实验说明](docs/LoopSkip_LIBERO.md)，再按[实验清单](results/libero/README.md)运行。两种动作时域共用示范和预训练教师，学生与路由器分开训练。

一套共享 12 个物理 DiT 块的动作策略实验框架。先训练七挡主干，冻结 EMA 权重，再由离线 Oracle 监督三层 MLP。完整依据、上游源码路径、PDF 逐页对照与旧版审计复查见 [RESEARCH.md](RESEARCH.md)。

## 快速运行

本机已跑通的任务、输出样例、检查结果及限制见 [VALIDATION.md](VALIDATION.md)。

以下命令从 `LooSkip` 根目录执行。本机已有 `loopskip` 环境可跑训练、Robomimic 和计时，`easywam` 环境可跑 LIBERO 闭环。请使用 `python -m loopskip.…` 或本项目脚本，避免调用环境中其他项目注册的同名入口。

```bash
git clone https://github.com/xuecunqianhuili/Loopskip.git LooSkip
cd LooSkip
conda activate loopskip
bash init_workspace.sh
bash scripts/smoke.sh outputs/quick
```

冒烟脚本默认用 CPU 和真实低维 HDF5，训练 4 步、提取小批标签、训练 Router、在 Lift 和 Square 做短闭环，生成 `outputs/quick/roll/results.csv`、`pareto.png` 和每个任务的 `episode_000.png`。可加 `DEVICE=cuda`。这些结果只用于检查链路。

新机器可用以下步骤建立独立环境。初次初始化会检出 9 个参考仓库与 4 个仿真相关仓库，版本锁在 `references.lock`。`bash init_workspace.sh core` 仅准备低维训练运行时使用的两个参考仓库。已有非空目录不会被重置，版本冲突时会报错。

```bash
conda env create -f environment.yml
conda create -n looskip-libero --clone looskip
conda run -n looskip-libero python -m pip install --no-deps robosuite==1.4.0
conda activate looskip
bash init_workspace.sh
```

Robomimic v1.5 数据闭环使用 robosuite 1.5.1。LIBERO 环境只需用于该套件的仿真，训练和标注可在主环境运行。无头渲染用 EGL。切换环境后仍从本目录启动。

## 数据

初次初始化可设置 `ROBOMIMIC_ROOT`、`LIBERO_ROOT` 软链已有数据。也可用 Hydra 的 `data.root=...` 和第二阶段 `root=...` 覆盖目录。转换和下载脚本会向目标目录写数据，外部软链目录只读时请另选可写目录。

```bash
python scripts/prepare_robomimic.py
python scripts/fetch_libero.py
```

- Robomimic 的默认相对路径为 `simulator/datasets/robomimic_hdf5/{lift,can,square,tool_hang}/ph/low_dim_v15.hdf5`。本机四份数据通过单文件软链复用。任务以可学习词向量区分。低维输入含末端、夹爪及物体特权状态，不能用作真实视觉性能。
- RGB 使用同目录的 `image_v15.hdf5`。可运行 `python scripts/prepare_robomimic.py --rgb` 用官方 robomimic 转换器从存有模拟器状态与 XML 的低维文件重放。完整转换开销较大。小样本命令为 `python scripts/prepare_robomimic.py --rgb --sample --rgb-root outputs/rgb_sample`，训练加 `data.rgb=true data.root=outputs/rgb_sample output=outputs/rgb_sample_model`。ToolHang 用 sideview，其他任务用 agentview，均有腕部相机。
- LIBERO 取原始 `libero_spatial` 与 `libero_10`，共 20 个任务，约 20 GB。下载支持断点续传和 SHA-256 校验。训练使用双视角、八维本体和官方英语指令，按词切分后联合学习，不要求预先下载文本模型。单任务可传 `'data.tasks=[任务文件名去掉_demo.hdf5]'`。
- 数据按整条演示切分，优先采用 HDF5 的 train/valid mask，缺失时按 demo 编号保留末尾 10%。统计量仅使用训练轨迹。每个任务逐维 min/max 归一化，先处理再补齐动作维数，损失与离线标注屏蔽轨迹末尾填充。训练默认按任务等概率抽样。

## 第一步 · 静态对照与弹性训练

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
GPUS=4 bash scripts/a800_train/run_baselines.sh
GPUS=4 bash scripts/a800_train/run_stage1_elastic.sh
BENCHMARK=libero GPUS=4 bash scripts/a800_train/run_stage1_elastic.sh train.batch_size=32
```

四个独立训练目录默认为 `outputs/<benchmark>/{static2,static12,static42,elastic}`。重跑不同种子或输入时使用独立输出路径，例如 `'output=outputs/rgb_seed43/${model.regime}' seed=43 data.rgb=true`。单卡直接执行 `python -m loopskip.train`，CPU 加 `device=cpu`。恢复时保留原配置，追加 `resume=outputs/robomimic/elastic/latest.pt`。训练过程写入 `train.jsonl`，可用 `train.tensorboard=true` 开启事件日志。每个检查点含配置、词表、数据切分、归一化、原始参数、EMA 和优化器。保存完成后原子更新 `latest.pt`。

| Gear | L1 与 L12 之间实际执行的层 | 总深度 |
|---|---|---|
| 0 | 空 | 2 |
| 1 | L5、L9 | 4 |
| 2 | L3、L5、L7、L9、L11 | 7 |
| 3–6 | L2 到 L11 共享参数，重复 1–4 轮 | 12、22、32、42 |

流时间从噪声 1 积分到干净动作 0，预测噪声减干净动作。四个深挡共用一次展开，每个出口单独通过共享 Coda，额外均匀抽一个浅挡。默认 `train.weighting=final_plus_mean`、`train.skip_weight=0.5`。可设 `model.rank=8` 给第 2–4 环的注意力输出添加独立低秩增量，或 `model.xsa=false` 关闭 XSA。默认使用 PyTorch SDPA，实际内核由设备、张量形状及精度决定。默认宽度 512 的低维主干约 57.1M，视觉版额外包含 ResNet18。参数量以训练首行记录为准。

## 第二步 · 提取和复用标签

```bash
export BASE=outputs/robomimic
export CKPT=$BASE/elastic/step_0030000.pt
ROUTER_GPU=6 bash scripts/rtx3090_eval/extract_oracle_and_train_router.sh checkpoint="$CKPT"
CUDA_VISIBLE_DEVICES=6 python -m loopskip.stage2 operation=fit mode=joint target_depth=12 tag=_d12
```

将 `CKPT` 指向实际保存的版本。跨机器需要复制该文件和对应数据，保持相同目录或覆盖数据根路径。默认每次标注沿全深教师的 K=4 欧拉轨迹，在同一噪声、观测和流时间点比较七个速度场。写入 `$BASE/router/labels.pt` 及其指向的分片。后续 `operation=fit` 仅读取当前标签缓存，按训练缓存二分标定或重设阈值，无需重新执行主干。Router 与主干按 checkpoint 身份绑定，错配直接报错。

- `joint` 逐流步看 Prelude 的观测池化、动作池化、本体和 t。`state` 只用观测和本体，整块选一次。`skip` 限于 0–3，`loop` 限于 3–6。受限路由独立生成标签和训练，若没有合格挡位则回退到允许的最深挡。
- `epsilon=[0.15,0.30]` 依次对应 t=0、1，中间线性插值。速度差使用加权 L2，夹爪平方误差权重 `gripper_weight=5`，再乘 `1 + contact_weight × 相邻夹爪观测变化量`。要用纯 L2，设 `gripper_weight=1 contact_weight=0`。更改夹爪维权重需重新提取。
- 脚本前加 `EPSILONS="0.1 0.3 1.0"` 可一次提取、四类策略分别扫描，产物如 `joint_eps0.3.pt`。`target_depth` 是训练集 Oracle 目标，真实 Router 深度须单独测。不同 K 的标签缓存请指定不同 `output`。LIBERO 使用 `BENCHMARK=libero` 或 `--config-name stage2_router_libero`。

## 闭环、计时和统计

```bash
export RESULTS=outputs/rollouts
SOURCE_DIR=$BASE/elastic RESULT_DIR=$RESULTS EVAL_GPUS=0,1,2,3,4,5 ONCE=1 \
  bash scripts/rtx3090_eval/watch_and_eval_gears.sh --episodes 50
for steps in 1 2 4; do
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 torchrun --standalone --nproc_per_node=6 \
    -m loopskip.eval.parallel_rollout --checkpoint "$CKPT" --steps "$steps" \
    --modes 0 1 2 3 4 5 6 oracle --output "$RESULTS" --episodes 50
  for family in joint state skip loop; do
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
      -m loopskip.eval.parallel_rollout --checkpoint "$CKPT" --router "$BASE/router/$family.pt" \
      --modes router --steps "$steps" --episodes 50 --videos 1 --output "$RESULTS"
  done
done
```

上面的监控与指定检查点评测可独立运行。监控默认持续轮询，`ONCE=1` 扫描现有文件一轮。静态基线用对应 checkpoint，省略 `--modes` 即只跑受训路径。每个任务默认执行前 8 个动作再观测。可追加 `--backend graph` 预编译闭环、`--smooth` 对非夹爪维做 Savitzky–Golay 平滑、`--oracle-family skip` 或 `--epsilon 0.15 0.30 --gripper-weight 5 --contact-weight 50`。不同种子、平滑、Oracle 阈值请指定不同的 `--output`。每个 episode 记录成功、初态哈希、动作、逐流步挡位及时间。视频与热图按执行帧索引对齐。

```bash
PROFILE_GPU=7 bash scripts/rtx3090_eval/benchmark_real_latency.sh \
  --checkpoint "$CKPT" --router "$BASE/router/joint.pt" --output outputs/ms.jsonl
for family in state skip loop; do
  PROFILE_GPU=7 bash scripts/rtx3090_eval/benchmark_real_latency.sh \
    --checkpoint "$CKPT" --router "$BASE/router/$family.pt" --modes router --output outputs/ms.jsonl
done
python -m loopskip.utils.report "$RESULTS" --latency outputs/ms.jsonl
python -m loopskip.utils.vis_depth_trace "$RESULTS"
```

`ms.jsonl` 使用真实验证观测轮流采样任务，Batch=1，编译与预热不计时。测量从已预处理 CPU 输入到 CPU 动作块，含传输、编码、采样、路由同步和反归一化。Hz 为每秒动作块数，不含传感器、仿真和控制器。闭环 `rollout_ms` 另含观测整理。理论 GFLOPs 只计算选中 DiT 路径线性层及注意力矩阵乘，乘加按两次操作计。Oracle 实际执行所有候选，所选深度只表示潜在成本。报告排除 Oracle 的速度 Pareto 比较。正式计时请在同一型号独占 GPU 上运行，单独保存不同后端和精度的日志。

配对检验与 Gates 使用 `$RESULTS` 下的检查点身份目录名，记为 `ELASTIC_ID` 和 `STATIC12_ID`。两组需用相同种子、任务和初态。主表使用各任务成功率的宏平均。二阶差分均方按原 PDF 称 Jerk，额外保存三阶差分均方。

```bash
python -m loopskip.eval.paired_compare "$RESULTS/$ELASTIC_ID/k4/joint" "$RESULTS/$ELASTIC_ID/k4/6"
python -m loopskip.eval.gates "$RESULTS/results.csv" "$ELASTIC_ID" --static12 "$STATIC12_ID"
```

Gate 1 查浅挡达到静态 12 层简单任务成绩的 95%、深挡比单环困难任务高 5 个百分点。Gate 2 查 Oracle 与 joint 成功率落差不超过 2 个百分点、平均深度分别不超过 12 与 13。Gate 3 分 K 查 joint 对两类受限路由的成功率与实测延迟支配、简单任务 3.5 倍加速、困难任务落差和二阶差分。阈值是实验判断规则，缺失输入显示 incomplete。ManiSkill 仅作为 PDF 的备选仿真器检出。

## 基于预训练 LoopedWAM 底座的双级快慢系统（LIBERO-40 主实验）

`loopskip/wam/` 复用预训练 LoopedWAM。官方 LIBERO 权重中两个专家合计约 584.5M 个参数。视觉专家可运行 12 或 30 层，动作专家可运行 4、6、9、12、18、24 或 30 层。推理时由 `VideoFastGate` 和 `WAMDepthRouter` 选择计算深度。

- 基础配置位于 `configs/wam_libero/`，本次两组对照使用 `scripts/wam_libero/06_horizon_study.sh` 生成并归档实际配置。
- 比较 LoopedWAM 的 32 步预测、10 步执行与 8 步预测、8 步执行。正式评测覆盖四套件 40 任务，每任务 50 个官方初态。
- 全部实验日志、逐局深度轨迹、分模块 3090 墙钟延迟及配对显著性结果统一写入版本控制目录 [results/libero/](results/libero/README.md)，跑完后执行 `python -m loopskip.wam.collect_results results/libero` 自动汇总校验。
