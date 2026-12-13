# 本次交付与验证记录

日期：2026-12-13。源需求：`/home/jmguo/code/search/LoopSkip.md`。

**结论：实验框架和小规模执行链路已打通；尚未得到完整机器人成功率或部署加速结论。**

## 已完成

| 项目 | 实际验证 | 产物 |
|---|---|---|
| 核心单元/集成测试 | 19 passed；包括真实层执行次数、共享中间出口一致性、XSA 正交性、蒸馏 stop-gradient、轨迹划分/mask、无 t 泄漏的 1D、全图 Dynamo、续训逐参数一致、ResNet18/语言/LoRA/动态采样 | `outputs/pytest_final.log` |
| 合成两阶段链路 | 96 训练帧 / 48 验证帧；Stage 1 12 steps → Oracle → Router → 计时 | `outputs/smoke_v1/` |
| 静态基线 | 独立 Static-2、Static-12、Static-42 各 12 steps，合成数据 | `outputs/smoke_baselines/` |
| DDP | CPU Gloo 两进程弹性训练及带 unused core 的 Static-2 均完成；优化 unused 参数检测后再次通过 | `outputs/ddp_final.log`、`outputs/static2_ddp.log` |
| CUDA 训练 | 单卡 A800 BF16 小模型四步训练、反向传播、验证与 checkpoint 保存通过 | `outputs/smoke_cuda_train/` |
| Router 消融 | 1D、纯跳层、纯循环均完成 3 epoch 合成数据训练；分片局部 shuffle 训练也已验证 | `outputs/smoke_router_{1d,skip,loop,sharded}/` |
| 官方数据 | Lift/Can/Square/ToolHang PH，各 200 demo；v1.5 低维数据约 304 MiB；最大输入 53 维 | `simulator/datasets/robomimic_hdf5/` |
| 真实四任务训练 | d=64、horizon=8、batch=16、CPU 100 steps；0.91M 参数；143,009 训练帧 / 15,980 验证帧；损失及梯度有限 | `outputs/robomimic_state_smoke/` |
| 真实数据 Oracle/Router | 训练、验证各均匀抽 64 帧，Router 3 epoch；仅流程检查 | `outputs/robomimic_state_oracle/`、`outputs/robomimic_state_router/` |
| 真实闭环 | 四任务 Gear-0 各 1 episode、8 步，4/4 无运行错误；Router/Oracle 各四任务，8/8 无运行错误 | `outputs/robomimic_rollout_smoke/`、`outputs/robomimic_dynamic_smoke/` |
| EGL/视频 | Lift 8 步，4 个视频帧；已处理 egl_probe 缺失及 robosuite 任务构造器不接收 seed 的问题 | `outputs/robomimic_video_smoke/task00_gear0_ep0000.mp4` |
| 初始状态配对 | Gear-0 与 Gear-6 独立 reset 后仿真初始状态 SHA256 一致；配对统计入口完成 | `outputs/paired_reset_smoke/comparison.json` |
| CUDA 编译 | 共享 A800 上的 d=32 模型，7 静态挡位 + Router × K=1/2/4，共 24 组合运行完成 | `outputs/smoke_v1/latency_cuda_compiled.json` |
| 编译数值一致性 | CUDA BF16 七挡位与 eager 比较通过；最大绝对差 0.0009765625 | `outputs/compiled_equivalence.json` |
| 结果输出 | 逐 episode JSON、CSV、Wilson 区间、成功率/延迟图、物理步×流步深度图、缺证据 pending gates | 各 rollout 的 `report/`；`outputs/gates_pending.json` |
| Conda 环境迁移复核 | 19 项测试通过；两阶段 CPU 冒烟、24 组 CPU 计时、Lift 8 步 EGL 视频闭环、CUDA 张量运算通过；主要依赖版本保持一致，模块从独立 Conda prefix 加载 | `outputs/environment_migration/` |

短 rollout 的成功数为 0。这些 rollout 只有 2–8 个仿真步，且策略仅训练 100 步，因此**既不支持方法有效，也不支持方法无效**。这里验证的是可执行性和数据接口，不是任务成功率。

编译测试的模型只有约 0.23M 参数，且运行于已有任务的共享 A800；测量次数仅 3。结果只用于验证编译/调度链路，不代表独占 3090 的有效加速比。小模型上路由同步开销可能使动态策略更慢，正式实验必须保留这项成本。

## 环境与复现

- 工程根目录：`/home/jmguo/code/LoopSkip`，已初始化独立 Git 仓库，未提交。
- Python：3.10.22；PyTorch：2.11.0+cu128；Torchvision：0.26.0+cu128。
- Robomimic：源码 checkout 0.5.0；用于实际仿真的 robosuite：PyPI 1.5.1；MuJoCo：3.3.2。
- 当前运行环境已迁移到 `/home/jmguo/miniconda3/envs/loopskip`，使用独立 Conda prefix。迁移方式为克隆 easywam 的基础依赖，再安装 LoopSkip 专用包；原 easywam 的 robosuite 1.4.0 未被替换。本文最初的验证使用 `.venv`，迁移后的复核日志保存在 `outputs/environment_migration/`。
- 第三方来源/commit：`sources.lock.json`；当前环境包版本：`outputs/environment.lock.txt`；迁移前版本和 Conda 环境导出见 `outputs/environment_migration/`。
- 数据路径与任务维度审计：`configs/robomimic_state.local.audit.json`；训练配置、归一化统计和 optimizer/RNG 均随 checkpoint 保存。
- 全部实验输出留在本地 `outputs/`，Git 默认忽略模型、数据、外部源码和虚拟环境。

当前环境激活命令：

```bash
source /home/jmguo/miniconda3/etc/profile.d/conda.sh
conda activate /home/jmguo/miniconda3/envs/loopskip
```

迁移目录包含 `venv_versions.json`、`conda_versions.json`、`conda-environment.yml`、`conda-explicit.txt` 和验证日志。旧环境归档在 `outputs/environment_migration/venv_before_conda.tar.gz`，工程根目录不再使用 `.venv`。

## 尚未完成的正式实验

1. d=512 三 seed 静态基线、弹性主干的收敛训练，以及每任务 50 episode 评测。
2. Robomimic RGB 训练/评测；相机图像生成、数据与仿真视角一致性验证。
3. 完整训练集 Oracle 标注、Router ε/1D/2D/skip-only/loop-only 扫描，K=1/2/4 全量闭环。
4. LIBERO Spatial+Long 的 20 任务数据、冻结语言向量、独立 1.4.0 仿真环境及正式实验。接口已实现，**尚未在 LIBERO 实际执行**。
5. 独占 RTX 3090 的延迟报告、跨训练 seed 的统计结论、长程深度波形与物理阶段对齐证据。
6. ManiSkill 仅克隆作为备选，未实现其专用数据和环境适配。

检查时本机 8 张 A800 均已有其他进程占用显存；没有接管已有进程或启动完整 GPU 训练。正式启动入口、配置和实验矩阵均已提供，待落实可用训练 GPU 与 LIBERO 数据后继续。完整的成功率/延迟结论需运行这些实验后才能报告。
