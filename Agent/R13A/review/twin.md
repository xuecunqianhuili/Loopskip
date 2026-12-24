# RoboTwin 2.0 接入与复核

## 版本与边界

- [LoopedWAM 评测入口](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341/experiments/robotwin) 位于仓库的 `third_git/LoopedWAM/experiments/robotwin/`。对照 `setup_robotwin.sh:7–15` 在 OUT 的 `vendor/twin/RoboTwin` 构建 [RoboTwin bf44be51cf5717a5595ce59447f2cf5263d2aa95](https://github.com/RoboTwin-Platform/RoboTwin/tree/bf44be51cf5717a5595ce59447f2cf5263d2aa95)。`git diff HEAD --binary` 同 `robotwin_eval.patch` 逐字节相等，SHA256 为 `4282b1bba6bbf0256e149a6f3394e5d40106f90c3bf530b886b7435aa7ebdadd`。结果保存在 `review/twin_applied.diff`。环境与本地 FastWAM 的 `third_party/RoboTwin/envs`、`script/eval_policy.py` 核对一致。
- 共享 `/home/shared/RoboSIM/vla-evaluation-harness` 的提交为 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`，`docker/Dockerfile.robotwin` 使用 `c3ddfa8b97d5519efa828b075999bd0006778e5e`。其 `src/vla_eval/benchmarks/robotwin/benchmark.py:34,206–242,355–433` 默认 seed 0、seen，可用自带预筛种子，另有不同的指令抽样方式及可选的快速渲染、跳过规划初始化。共享模拟器也在 c3ddfa8，有额外计时和恢复补丁，详见 `review/twin_shared.diff`。仅复用已验资产、CuRobo 源码并参考单卡绑定方式。
- 共享 `/home/shared/RoboSIM/RoboTwin/simulator/assets` 内 `TianxingChen/RoboTwin2.0@3dc3b798668feb99ac61cc9086d84cbcc3d79186` 三份仿真 ZIP 均核对实物 SHA256，见 `review/twin_assets.sha256`。解包到 OUT 以容纳 SAPIEN 写缓存、避免在共享资产生成路径配置。各 ZIP 展开哈希清单见 `vendor/twin/assets-3dc*/{objects,background_texture,embodiments}.sha256`。为 OUT 内的机器人配置执行了原生 `script/update_embodiment_config_path.py`，见 `logs/twin_finalize.log`。
- 已审阅安装脚本。Python 3.10 venv 仅在 OUT 落盘，继承本地 loopskip 只读包。SAPIEN 3.0.0b1、mplib 0.2.1、scipy 1.10.1、gymnasium 0.29.1、trimesh 4.4.3、open3d 0.18.0、transforms3d 0.4.2、imageio 2.34.2 同仿真 requirements。应用 `script/_install.sh` 的 UTF-8 和 mplib planner 修订。CuRobo 使用共享 Git 库 v0.7.8 的 `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`，SM80 由本机 NVCC 12.4 编译，搭配 warp-lang 1.12.0、toppra 0.6.3。仿真使用本机 torch 2.11.0+cu128，区别于 RoboTwin 通用安装清单的 2.4.1。未安装点云 FPS 专用的 PyTorch3D、训练和外部描述生成服务，两套任务配置均禁用点云。RoboTwin 的 `envs/camera/camera.py:17–40` 会输出 `missing pytorch3d`。保留原生 RT、32 spp、深度 8、OIDN，显式绑定当前 CUDA UUID 对应的 SAPIEN 设备并复核 PCI。渲染自检见 `logs/twin_render.log`。

## 协议追踪

所有模拟器相对路径均在已应用 FastWAM 补丁的 `vendor/twin/RoboTwin` 下。模型路径相对 `third_git/LoopedWAM`。

1. `experiments/robotwin/eval_robotwin.py:24–75`、`loopedwam_policy/deploy_policy.yml` 和 `script/eval_policy.py:203–220,243–333` 取原始任务清单和 `demo_clean`、`demo_randomized`，从 4,300,000 起逐候选加 1。每次 `setup_demo` 重置 NumPy 和 torch。保留同一任务对象执行专家 `play_once`、`plan_success`、`check_success` 和二次初始化；只在全部成立后确定试次序号。接口在基础设施异常时抛出，不通过换场景规避。恢复重放已提交前缀的专家与指令生成，不重新给策略发观测。未计分的初态也用正式的 100 条候选生成参数。沿用 `description/utils/generate_episode_instructions.py:18–40,87–126,184–236` 的 Python shuffle/choice 及环境流程中的 NumPy choice。上游 `envs/_base_task.py:82–84` 未锁定 Python random，故在每个任务条件开始一次固定为 42。策略运行在独立进程。
2. `task_config/_camera_config.yml` 与 `envs/camera/camera.py:323–361` 的 D435 输出 Color×255、clip 0–255、uint8、去 alpha。按 `experiments/robotwin/loopedwam_policy/deploy_policy.py:15–27`，头部 RGB 直接 PIL bilinear 至 320×256，左、右腕各 160×128 横拼置于下方；无裁剪、通道反转。CHW 为 [3,384,320]，BF16 转换后缩放至 [-1,1]。
3. `envs/_base_task.py:507–517`、`envs/robot/robot.py:494–505,526–536` 拼左 6 个驱动目标、左夹爪、右 6 个驱动目标、右夹爪成 14 维向量，按 `deploy_policy.py:43–49` 转 float32。`src/loopedwam/data/normalizer.py:9,16–22,34–47` 按本套 E 统计量 global_mean/global_std 使用 z-score，分母加 1e-8，前向截到 [-5,5]，反向先减 offset 再除 scale。文本遵循 `src/loopedwam/data/text.py:10–11,64–76` 和 `src/loopedwam/policy.py:39–53` 的 DEFAULT_PROMPT、128 token、4096 维、padding 置零。`src/loopedwam/models/elastic.py:234–267` 每次重建 CPU generator，seed=42，FP32 [1,32,14] 噪声，原调度及 d=1/N。
4. `script/eval_policy.py:364–375` 与 `deploy_policy.py:40–49` 每次预测 32 个绝对关节位置，依次发前 24 个，期间跳过取观测，末段可提前结束。对 `take_action(command, action_type='qpos')` 实参逐步记录，保留 `envs/_base_task.py:1500–1688` 中分臂 TOPP、1/250 秒物理插值、夹爪连续插值和每物理子步成功检查。`envs/robot/robot.py:609–659` 发送目标位置与速度，夹爪 clip 到 [0,1]、使用原生 gripper_eps 逻辑和 aloha-agilex 的 [-0.01,0.045] 缩放及 mimic。仅按 `take_action_cnt` 记控制数，任一步成功退出，否则保留逐任务上限结束。步数表保存在 `review/twin_inventory.json`。省略 ffmpeg 录像，不改变渲染配置或取观测位置。

## 下一轮数据

[yuanty/robotwin2.0-fastwam](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam) 与 `third_git/LoopedWAM/README.md:166–168` 一致。共享 `/home/shared/RoboSIM/RoboTwin/robotwin2.0` 已有展开的 LeRobot v2.1；本地 HF 元数据记录 revision `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。实测 79,938,487,595 字节（du -sb），27,500 份 parquet、82,500 份 mp4，info 记录 6,075,103 帧、50 Hz。共享统计量也与 E 的 7a02c46c… 哈希一致。详见 `review/twin_inventory.json`。仅检查元数据、文件数量、容量和统计量，未下载示范或 latent。下一轮可按 `meta/episodes.jsonl` 选 episode，由 `data/chunk-*/episode_*.parquet` 对齐 14 维状态、动作和时间索引，并从对应 3 路视频按需解帧。若构造 Router 标签，按实际执行的至多 24 步区分左臂、右臂、左夹爪和右夹爪，保留短尾掩码。

## 实测初态与原始文件

在 GPU 3（UUID `GPU-07690882-4a11-05d3-1d37-985ed2ea27a8`，PCI `0000:67:00.0`）各启动了独立仿真进程，完成原生专家判定与 rollout 二次初始化。两次均在首个请求前存档，没有向被测策略发请求，没有计分。运行 `source src/twin_env.sh && python src/twin_verify_initial.py` 可重算存档的形状、范围、SHA256 和监控统计。完整记录见 `checks/twin_initial/verified.json`，逐个初态的可逆数据在 `checks/twin_initial/<task>/<condition>/<sha256>/input.npz` 与 `input.json`。

| 任务 | 条件 | 接受 seed | 相机各自范围，头、左、右 | 物理显存余量最大下降 | 采样跨度 |
|---|---|---:|---|---:|---:|
| adjust_bottle | clean | 4300001 | [14,255]、[39,255]、[41,255] | 5423 MiB | 120.886 秒 |
| beat_block_hammer | randomized | 4300000 | [0,255]、[17,213]、[15,204] | 5868 MiB | 88.353 秒 |

每路 uint8 [240,320,3]，关节向量 float64 [14]、[0,1]。clean 的 4300000 在原生稳定性检查抛出 UnStableError 后按协议顺延。原始日志为 `logs/twin_probe-adjust_bottle-clean-1797945752.log`、`logs/twin_probe-beat_block_hammer-randomized-1797945875.log` 及同名 csv。GPU 占用为整卡物理余量采样差，包含其他作业波动。冷启动时间计入了 CuRobo 初始化、原生有效性筛选、二次初始化和首帧渲染，不能换算为策略吞吐或全量完成时间。

`logs/twin_contract.log` 为 CPU 合成接口测试，覆盖拒绝候选、恢复时重建指令流、提前成功停止和 24+1 控制截断；不计入闭环确定性门禁。`logs/twin_pip_check.log` 的两个缺项来自只读父环境中的 robosuite（mink、pynput），RoboTwin 路径不加载该包。仿真初始化已实测，模型与闭环门禁以总报告为准。
