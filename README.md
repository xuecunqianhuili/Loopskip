# LoopSkip

依据 `/home/jmguo/code/search/LoopSkip.md` 后半部分的 **7 挡位方案**实现的机器人动作流匹配实验框架。

已实现模型、两阶段训练、静态基线、Oracle、路由消融、HDF5 数据、Robomimic/LIBERO rollout 接口、编译挡位、计时与结果图表。真实 Robomimic 四任务的短训练和短闭环已验证；完整成功率实验尚未完成。当前验证记录见 [docs/VALIDATION.md](docs/VALIDATION.md)，实验口径见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 目录

```text
third_git/                    六个参考仓库，运行时不依赖它们的训练环境
simulator/                    robomimic、robosuite、LIBERO、ManiSkill 源码及 datasets/
loopskip/models/              多模态编码、AdaLN/XSA、共享循环主干、DepthRouter
loopskip/flow/                Rectified Flow、深度监督、stop-gradient 蒸馏
loopskip/data/                HDF5 轨迹切分、padding/mask、训练集归一化
loopskip/train.py             Stage 1；CPU/CUDA、BF16、DDP、断点续训
loopskip/train_router.py      Stage 2；1D/2D、纯跳层/纯循环、阈值扫描
loopskip/eval/                Oracle、并行仿真、延迟、CSV/图表、数值 gates
configs/                     训练配置；支持 Hydra/OmegaConf 点号覆盖
scripts/a800_train/           四卡 Stage 1 与独立静态基线
scripts/rtx3090_eval/          checkpoint 评测、Oracle/Router、编译计时
outputs/                     本地运行产物，不纳入版本控制
sources.lock.json             已拉取第三方源码的 URL 与 commit
```

## 当前机器直接使用

```bash
cd /home/jmguo/code/LoopSkip
source /home/jmguo/miniconda3/etc/profile.d/conda.sh
conda activate /home/jmguo/miniconda3/envs/loopskip
python -m pytest -q
# 新输出目录，避免覆盖已有实验
PYTHON=python bash scripts/smoke.sh outputs/smoke_new
```

当前使用独立 Conda 环境 `/home/jmguo/miniconda3/envs/loopskip`，Python 3.10.22 / PyTorch 2.11.0+cu128。迁移时克隆 easywam 的基础依赖，再安装 LoopSkip、robomimic 0.5.0、robosuite 1.5.1、qpsolvers、quadprog 和 egl_probe；运行不依赖原 easywam 环境。也可以用 `conda activate loopskip` 激活。无需激活时，直接使用 `/home/jmguo/miniconda3/envs/loopskip/bin/python`。

换机器时先拉取源码，再创建环境（`environment.yml` 中的 editable 安装需要 robomimic 源码存在）：

```bash
bash init_workspace.sh
conda env create --prefix /home/jmguo/miniconda3/envs/loopskip -f environment.yml
conda activate /home/jmguo/miniconda3/envs/loopskip
# 如果 PyTorch 安装没有匹配驱动，安装对应 CUDA wheel。
```

LIBERO 源码要求 robosuite 1.4.0，与 Robomimic v1.5 数据环境分开安装。LIBERO 环境也需要安装 `loopskip`、PyTorch 和数据/绘图依赖；不要混装第三方参考仓库的全部依赖。

```bash
# 在单独的 LIBERO 环境中执行
pip install -e . -e simulator/LIBERO 'robosuite==1.4.0'
python scripts/setup_libero_paths.py
export LIBERO_CONFIG_PATH="$PWD/simulator/libero_config"
export MUJOCO_GL=egl
```

## 模型约定

物理层：Prelude × 1 + Core × 10 + Coda × 1。Core 在各环共享同一组参数；Prelude/Coda 每个流步只需执行一次，深度监督时会多次执行 Coda。

| Gear | 核心物理层 | 环数 | 有效层数 |
|---|---|---:|---:|
| 0 | 无 | 0 | 2 |
| 1 | L5、L9 | 1 | 4 |
| 2 | L3、L5、L7、L9、L11 | 1 | 7 |
| 3 | L2–L11 | 1 | 12 |
| 4 | L2–L11 | 2 | 22 |
| 5 | L2–L11 | 3 | 32 |
| 6 | L2–L11 | 4 | 42 |

默认 d=512 的低维模型实际 **57,289,223 参数**，Router **212,743 参数**；参数量由实现测得，不沿用方案中约 65M 的估算。RGB ResNet18 会增加参数。

- 流方向：`x_t = (1-t) noise + t action`，预测 `action-noise`，从 t=0 到 1 做 K 次 Euler 更新。
- 深度监督：共享四环状态，每环单独通过 Coda；默认权重 `[1/3,1/3,1/3,1]`。随机一个浅挡位使用 `0.5 FM + 0.5 stop-gradient teacher MSE`。
- XSA 是对自身 value 方向的正交投影消除，见 [第三方说明](THIRD_PARTY.md)。不是任意 sigmoid 门控。
- 2D Router 输入当前 Prelude 池化、本体状态、t。1D Router 以**零动作、零 t 的固定 Prelude**取观测特征，避免从隐藏状态泄漏流时间；额外 Prelude 的计算计入实际延迟。
- 只在 Batch=1 做动态整序列路由。Python 读取预测挡位包含 GPU→CPU 同步，实测时保留这个成本。
- `compile_gears` 编译固定 Core+Coda 图，共享权重。`reduce-overhead` 请求 CUDA Graph 优化，但不保证所有硬件/版本必然捕获；编译验证和实际计时需分别检查。

## 数据准备

当前已下载四任务 PH 低维数据（约 304 MiB，800 条演示）。生成的 `configs/robomimic_state.local.yaml` 使用物体状态，自动推断最大输入维度为 **53**。固定配置也已对应此维度。

```bash
python scripts/prepare_robomimic.py --download
# 有本地数据时指定 root，不加 --download
python scripts/prepare_robomimic.py --root /path/to/robomimic_hdf5
```

RGB 需要先用 robomimic 的 `dataset_states_to_obs.py` 从 raw 数据渲染 `image_v15.hdf5`，相机为 `agentview` 与 `robot0_eye_in_hand`。随后：

```bash
python scripts/prepare_robomimic.py --root /path/to/data --image \
  --output configs/robomimic_rgb.local.yaml
```

数据读取约定：`data/demo_N/actions [T,A]`，`data/demo_N/obs/<key>`；图像支持 uint8 HWC/CHW。任务间不同状态/动作维度补零，loss 排除补齐维度与轨迹末端不足的动作。训练/验证按整条 demo 分离；统计只使用训练轨迹。官方演示的低维 `object` 只用于状态实验，RGB 实验移除该键。

LIBERO 合并 Spatial 和 Long（代码名 `libero_10`），先取得官方 HDF5 与冻结语言向量 NPZ（`task.name → 向量`，默认 384 维）：

```bash
python scripts/prepare_libero.py --root /path/to/libero/datasets \
  --embeddings /path/to/task_language_embeddings.npz
```

可以用自己已有的文本编码器生成向量。这里不把任务 one-hot 冒充语言编码；缺语言输入会报错。未提供自动下载大型文本权重的隐式流程。

## Stage 1 与静态对照

```bash
# 在已分配的 GPU 上运行。不要直接占用当前已有任务的设备。
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts/a800_train/run_baselines.sh configs/robomimic_state.local.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash scripts/a800_train/run_stage1_elastic.sh configs/robomimic_state.local.yaml

# 单进程 / 配置覆盖示例
python -m loopskip.train --config configs/stage1_elastic_libero.yaml \
  train.batch_size=32 output=outputs/libero/elastic_seed42

# 续训保留模型、优化器、每个 rank 的 RNG、epoch 与 batch offset
python -m loopskip.train --config configs/robomimic_state.local.yaml \
  --resume outputs/robomimic/elastic_seed42/latest.pt
```

默认全局 batch=4×64；实际显存/吞吐测量后再增大。三个静态基线独立初始化、独立训练，固定 Gear 0/3/6。Static-42 默认含四环深度监督。静态模型保留统一的类和 checkpoint 格式，未激活核心参数仍会占存储；不要把总分配参数量等同于活跃参数量。

## Stage 2、消融与 Oracle

```bash
# 建议传入不可变的 step_*.pt，方便绑定 backbone SHA256。
CUDA_VISIBLE_DEVICES=6 OUTPUT_ROOT=outputs/robomimic/oracle \
  bash scripts/rtx3090_eval/extract_oracle_and_train_router.sh \
  outputs/robomimic/elastic_seed42/step_0030000.pt
```

脚本提取训练/验证两份 Oracle 缓存，扫描 1D/2D 和三个 ε，另训纯跳层 `{0,1,2,3}`、纯循环 `{3,4,5,6}` 路由器。缓存保存每个挡位的误差，可重设 ε 后重训路由器，无需重复跑主干。**现有分类路由器不会因修改 ε 自动形成新的预算策略**；ε 控制离线标签，阈值扫描需要重新训练 Router。

Oracle 使用 masked mean squared velocity error，阈值线性插值 `ε(t)=(1-t)ε_start+tε_end`。误差不假设随深度单调，选择所有可用挡位中最浅的合格者。纯跳层若全部超阈值，回退最高可用挡位并记录 `matched=false`。Oracle 在仿真中实际执行全部挡位，**其 selected depth 不是实际推理成本**，不能用 Oracle 耗时宣称部署加速。

```bash
python scripts/experiment_matrix.py
# 输出 JSON 包含三个 seed 的静态/弹性/消融命令，以及 Router ε 扫描。
# 消融：no-XSA、no-loop-embedding、no-distill、no-deep-supervision、LoRA rank8、2+2 固定首尾。
```

## 闭环、轨迹、计时

```bash
export MUJOCO_GL=egl
python -m loopskip.eval.parallel_rollout \
  --checkpoint outputs/robomimic/elastic_seed42/step_0030000.pt \
  --output outputs/robomimic/static_rollouts \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 --episodes 50

# 换成 --policies oracle；或加载训练好的 router
python -m loopskip.eval.parallel_rollout \
  --checkpoint /path/to/step_0030000.pt --router /path/to/router/best.pt \
  --policies router --steps 4 --action-steps 8 --episodes 50 --max-steps 700 \
  --devices cuda:0 --output outputs/router_rollouts --video

python -m loopskip.eval.report outputs/router_rollouts --output outputs/router_report
python -m loopskip.eval.paired_compare --left outputs/router_rollouts --left-policy router \
  --right outputs/robomimic/static_rollouts --right-policy gear6 --output outputs/paired.json
python -m loopskip.utils.vis_depth_trace outputs/router_rollouts/task00_router_ep0000.json \
  --output outputs/router_report/depth.png

CUDA_VISIBLE_DEVICES=7 OUTPUT=outputs/latency.json \
  bash scripts/rtx3090_eval/benchmark_real_latency.sh /path/to/checkpoint.pt \
  --router /path/to/router/best.pt
```

环境异常独立记为 error，程序以非零状态退出；不会变成“任务失败”混入成功率。评测支持原目录续跑及 `--retry-errors`，校验 checkpoint、seed、K 等 run manifest，防止复用错实验。静态/动态用配对环境 seed 和动作噪声 seed，并记录初始仿真状态 SHA256。配对比较先校验状态，再给出 bootstrap 区间和 exact McNemar p 值。视频与逐次 replanning 的物理步、流步、gear/depth 一起保存。

延迟报告包含预热、p50/p95/mean、chunk Hz、设备/精度、峰值分配显存。只计模型编码、Prelude、路由、Core/Coda 和 Euler；**不含仿真、图像预处理、动作反归一化或硬件通信**。当前实现仅 Core+Coda 编译，不把它称为整个控制器零 CPU 开销。孤立性能报告需在独占设备上测，至少 20 次预热、100 次计时。

```bash
# 默认只评测当前已有 step checkpoint；WATCH=1 才持续监控
DEVICES='cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5' \
  bash scripts/rtx3090_eval/watch_and_eval_gears.sh /path/to/checkpoint_dir
python -m loopskip.eval.gates --baseline12 /path/to/static12/summary.json \
  --elastic /path/to/elastic/summary.json --oracle /path/to/oracle/summary.json \
  --dynamic /path/to/router/summary.json --latency outputs/latency.json \
  --output outputs/gates.json
```

缺失实验在 gates 中保留 `pending`。物理相位对齐与统计显著的 Pareto 支配需要真实 rollout、配对统计和视频证据；代码不会按预期自动生成阳性结论。
