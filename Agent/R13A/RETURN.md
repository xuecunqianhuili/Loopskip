# LooSkip R13A 零训练接入验收

| 基准 | 结论 | Step-0 | B1 冷启动 | 显式 full |
|---|---|---|---|---|
| RoboCasa-GR1 | **UNSTABLE** | 两任务四路通过 | 16 局完整。策略输入与实发命令一致，20/480 对原始图像存在差异 | 拦截 |
| RoboTwin 2.0 | **READY** | clean、randomized 四路通过 | 16 局完整。8 对逐规划与终止记录一致，真实中断恢复通过 | 后续可按路径单独启动 |

交付根目录为 `/home/jmguo/code/LooSkip/Agent/R13A`。两个最终签名共 32 局工程验收，只有 `checks/` 保存自检。两端都已启动真实仿真，四个指定文件的 SHA256 全部匹配。没有训练、没有启动 R12B 或正式矩阵，没有下载训练示范或整套 latent，`results/` 为空。没有基于自检计算成功率、选择路径或推算提速。此前 GR1 漂移定位诊断另存，不并入 32 局。

- 查看 [GR1 原始图像门禁](checks/gr1/e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4/render_gate.json)、[GR1 自检摘要](review/gr1_engineering_e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4.json)、[RoboTwin 门禁](checks/twin/407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af/gate.json)、[RoboTwin 自检摘要](review/twin_engineering_407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af.json) 与 [最终核验日志](logs/final_verify.log)。
- `verify gr1` 应在原图哈希检查处退出 1，`verify twin` 应返回 0。当前 `plans/authorized.json` 只授权 RoboTwin 自检，`resume` 不会启动正式评测。正式入口、限制和下一轮数据清单见文末。
- 已生成 `plans/gr1-B1-ddd9f25a17888bbd.json` 与 `plans/twin-B1-1c04998686bf81d9.json`。固定八卡每路径分片分别为 8×150 局及 4×1,300 加 4×1,200 局。自检之外的具体有效场景、初态与指令要在首次获授权正式执行时逐局绑定。本轮未跑全量，因此没有实测八卡整轮耗时或全部任务的闭环稳定性证据。

## RoboCasa-GR1 结论为 UNSTABLE

签名 `e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4`。GPU 2 对应 `GPU-e846c8a6-3b0e-d274-498f-784b1717edce`，PCI `0000:61:00.0`，EGL 2。官方列表前两项为 PnPBottleToCabinetClose、PnPCanToDrawerClose。两者均已真实启动，环境种子 0，试次 0，H 32，执行前 12 步，五组 29 维绝对关节命令。首个 FP32 动作噪声 [1,32,29] SHA256 为 `599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba`。

| 核验 | 观测结果 |
|---|---|
| Step-0 | 两任务 C/A/S 对原版及 B 对显式槽表均逐位相等。空删除复现 A。详见 `checks/gr1/e88*/step0/{0,1}.json`。 |
| B1 完整冷启动 | 16 份签名记录、8 对、960 个规划请求、11,520 步原生控制。每对裁剪后 RGB、本体、指令、噪声、整块动作、实发命令和终止及结果一致。 |
| 原始渲染 | 480 对请求有 20 对裁剪前 RGB 哈希不一致。C 的第二任务 7 对，A 的第一任务 1 对，B 的第二任务 7 对，S 的第二任务 5 对。另有 4 个首帧与 Step-0 原图不同。裁剪、缩放、补边、最终图像各阶段均一致。 |
| 续接 | C 首局原子提交后，进程 1424958 退出，1967797 恢复。前后文件 SHA256 均为 `5dd4c88a819713cc1f5877bc7ab81c1adb6a40b77eeb4ca535a6a4df1c163704`。16 个预期键均唯一且齐全。 |

### 首处分歧与复现

首次签名 `4088fb3db4bc6fde27067b74ce91b17b40f17bef4f37c604a698f01236b41ae5` 的 C 第二任务第二次冷启动在首个策略请求前触发 `ValueError: changed signed input .../001-000.json`。保留其 3 份已完成的诊断局和第 4 局拒绝记录，单独存档，不与上表合并。实测原图 [800,1280,3] 的零基位置 [7,1162,2] 在 79 与 80 间变化。对应原图哈希前缀 `46c160ae2441` 与 `52b1a1960cec`。初始 MuJoCo 状态与裁剪后像素相同。证据见 `checks/gr1/4088*/differences/`、`review/initial_render_delta.txt`、`review/render_issue.json` 和 `logs/render_gl3.log`。

在固定 MuJoCo 场景上不执行策略或物理步，反复读回同一缓冲 45 次一致。调用原生 mjr_render 重绘 45 次出现两种哈希，分别为 36 次和 9 次。同步、关闭抖动与调整精度提示均未消除漂移。移除纹理会改变原生画面，只用于隔离诊断。重新验收把每次原图摘要单列，保留逐位门禁至全部轨迹齐备。重测中按执行顺序首个冷启动对差异为 C 第二任务的第 4 个请求，已执行 36 步。按门禁遍历顺序首先报 A 第一任务的零基请求 46，已执行 552 步。全部位置在 `review/gr1_engineering_e88*.json` 的 raw_pairs 与 `checks/gr1/e88*/render_gate.json`。

原始日志见 `logs/gr1_native_audit.log`、`logs/gr1/e88*/`。先用下列第一条命令无 GPU 复核。预期退出码为 1。若要在原设备复现重绘问题，应确保无其他自检占卡，单独运行第二条。该诊断不产生评测局。保留原生协议的修复生效后，按新签名使用第三条命令重过所有门禁。同签名自动验签已有局，不会因再次运行变成 READY。

```bash
./reproduce_commands.sh verify gr1
RUN_GL=1 bash src/gr1_diagnose.sh
./reproduce_commands.sh selftest gr1 --gpu 2
```

### 与原始客户端的差异

复用官方 PolicyClient.step 和原生 MultiStepWrapper。显式固定 reset 的旧 NumPy 随机流，避免 seed=None，保留 robosuite Generator(0) 的连续序列。对已结束局直接 reset，省去局间空动作请求。逐实发控制累计 reward>0 落实任一步成功，避免 starVLA 的默认历史仅保留块尾。Gymnasium 警告实际关节值超出声明范围，保留原生观测，不额外截断。独立 Python 3.10.22 仿真环境使用 CPU torch 2.7.1 与 EGL，OpenCV 使用官方 headless 包。pip 元数据提示见 `review/gr1_pip_check.txt`。具体相机裁剪、OpenCV 位置参数、29 维重排、零极差保护和双手展开逻辑见 [GR1 源码追踪](review/gr1.md)。

## RoboTwin 2.0 结论为 READY

两任务各 4 路、每路 2 个独立进程冷启动，16 个预期键无重复、无缺失，共 82 次规划和 1,836 条实际控制。8 对逐规划的三路原图、本体、指令、噪声、调用槽位、反归一化动作、实发命令以及步数、终止和结果逐位一致。没有待解分歧。门禁记录的完整性摘要为 `ac42402ba15f182f28e32b22932805084879d7dd81920418d679b266eb422497`。READY 限于当前签名和本次指定的工程门禁。

### RoboTwin 设备、原生协议与续接

签名 `407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af`。GPU 2 对应 `GPU-e846c8a6-3b0e-d274-498f-784b1717edce`，PCI `0000:61:00.0`，Vulkan 2。两任务均由原生专家筛选并重新初始化。FP32 噪声 [1,32,14] 首次实算 SHA256 为 `85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9`。三路相机和 14 维 joint_action 输入，H 32，最多执行 24 个 qpos，再请求下一帧。按逐任务步数限制或原生成功信号终止。保留 RT 32 spp、深度 8 和 OIDN。仿真录像序列化关闭。

| 任务 | 条件 | seed | 初态标识 | 原生 unseen 指令 |
|---|---|---:|---|---|
| adjust_bottle | clean | 4300001 | `020216b1754c66d56e47e827968a90e91daced217dfcfc57204b33eb750fc0de` | Use the left arm to grab the bottle with red screw cap head-up. |
| beat_block_hammer | randomized | 4300000 | `8b9bb1c12cdf7a9d47ed42af334e8262205bb572c6e5f59dccf4943191ec14bf` | Use the right arm to grab the hammer with black handle, beat the block. |

两套 Step-0 均通过 C/A/S 逐位对照、B 显式表和空删除回归。GPU 3 先前真实探针在 `checks/twin_initial/`，对应旧签名 `12e89d*`，只用于单独核对。原卡余量不足后，GPU 2 从真实环境重新采集两套 Step-0。两卡各自记录的指令、初始状态、观测与 proof 内容一致，冷启动全程固定 GPU 2。首次 clean 候选 4300000 在专家阶段抛出原生 UnStableError，瓶子未稳定，按协议递增。该候选未进入策略。

[部署与协议追踪](review/twin.md) 给出具体版本和源码行号。RoboTwin 为 `bf44be51cf5717a5595ce59447f2cf5263d2aa95`，git diff 与官方 FastWAM 补丁逐字节一致。SAPIEN 3.0.0b1、mplib 0.2.1、CuRobo 0.7.8 和 TOPP 均实际运行。隔离 venv 继承本地 torch 2.11.0+cu128，通用 RoboTwin 安装清单为 2.4.1。禁用点云的原生配置未安装 PyTorch3D。启动警告与父环境无关缺项见 `logs/twin_pip_check.log`。原生脚本重置 NumPy 和 torch，描述生成使用的 Python random 另在各任务条件起点固定一次为 42。续评从 4300000 重扫候选，重建专家、二次初始化和原生描述生成序列，核对已提交前缀的场景种子、指令、初态和步数上限，已提交前缀不再调策略。

真实首局中断前后控制进程从 1500983 切换至 2568308，首局 SHA256 保持 `d7eeebe100e7581c8d75d04879250a3dd88883e3bf7abe83d15997d0d7726a6c`。见 `checks/twin/407*/{interrupted,resumed}.json`。原始日志在 `logs/twin_launch.log`、`logs/twin/407*/`，逐请求记录在 `checks/twin/407*/{C,A,B,S}/`。遇到基础设施中断，用 `./reproduce_commands.sh resume`。若已授权了别的阶段，可单独用 `./reproduce_commands.sh selftest twin --gpu 2` 验签并续接工程局。

## 自检吞吐与设备占用

两套最终签名各 16 局，均在同一张 A800-SXM4-80GB 上串行完成。墙钟从首次冷启动分片开始到第 16 个文件提交，含加载、专家筛选、初始 reset、仿真和中断恢复，不含 Step-0 和更早的诊断。控制墙钟从初态交给策略起算。规划时间含请求审计。RoboTwin 的 5,237.69 秒包括 22:50:55 至 23:41:19 等待同卡显存的 3,024 秒。以下速率只反映冷启动验收。

| 基准 | 局数 | 规划数 | 实发步 | 规划秒 | 控制墙钟秒 | 整轮墙钟秒 | 自检局/小时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GR1 | 16 | 960 | 11,520 | 337.70 | 1,100.00 | 1,922.14 | 29.97 |
| RoboTwin | 16 | 82 | 1,836 | 76.62 | 337.40 | 5,237.69 | 11.00 |

| 基准 | 进程组 NVML 采样峰值 MiB | 策略 CUDA 分配器保留峰值 MiB | 整卡最低采样余量 MiB | 样本数 | 后续准入 MiB |
|---|---:|---:|---:|---:|---:|
| GR1 | 5,485 | 5,010 | 8,173 | 253 | 10,318 |
| RoboTwin | 11,374 | 5,010 | 2,184 | 307 | 14,800 |

NVML 约每 6 秒记录计算和图形进程，可能遗漏瞬时峰值。准入还考虑仿真额外占用及余量。整卡 utilization.gpu 采样持续报 0，与 pmon 不符，无法据此判断实际利用率。后补的进程级 pmon 仅覆盖 RoboTwin 最后 7 局。404 个采样中 176 个有数值，按样本加和本任务进程 SM 占用后，已报告样本的均值 23.16%，最大 98%，缺失项未当作零。见 `review/twin_sm_407*.json` 和 `logs/twin/407*/sm-*.jsonl`。无完整全程 SM 均值。逐次显存、GPU UUID、PCI 及同卡作业记录在 `logs/<基准>/<签名>/*.gpu.jsonl`。设备映射见 `checks/devices.json`，阶段与资源时间线见 `logs/status.jsonl`。

原生 C 路第一任务首条实发控制的核对样例如下。GR1 为 float64 [29]，范围约 [−2.982939, 3.006063]，SHA256 为 `eabb542e23dfbc625fb745508166a7c6104e62b1bcea2012fc9d051aee0d3411`。RoboTwin 为 float32 [14]，范围约 [−0.005495, 0.999270]，SHA256 为 `d22a415b34e01c5b963780a9e82e5160643430e151a8edce27b5845259b67681`。两端均已按实发顺序检查，未使用 LIBERO 的动作、本体或夹爪协议。

## 同卡 B1 端到端计时

下表为 GPU 2 的本机工程测量，单位毫秒。四条路径分别在同一任务的同一初始观测上计时，两个任务等量合并，每个任务每条路径预热 2 次，测 20 次。CPU 预处理前和 GPU 后处理后同步，含前缀打包，不含仿真和 IPC。使用热文本缓存，不缓存视觉。每个任务的完整原始样本和分位数在对应 `step0/*.json` 的 latency 字段。自检不计分，耗时受共享负载影响，不由此推断全量速度或完成承诺。

| 基准 | 路径 | 样本 | 均值 | p50 | p95 |
|---|---|---:|---:|---:|---:|
| GR1 | C | 40 | 338.085 | 265.525 | 576.508 |
| GR1 | A | 40 | 230.480 | 219.951 | 319.623 |
| GR1 | B | 40 | 210.448 | 203.049 | 272.973 |
| GR1 | S | 40 | 492.741 | 461.319 | 627.576 |
| RoboTwin | C | 40 | 252.453 | 253.075 | 262.929 |
| RoboTwin | A | 40 | 213.586 | 207.579 | 237.872 |
| RoboTwin | B | 40 | 194.250 | 190.937 | 222.714 |
| RoboTwin | S | 40 | 431.280 | 429.631 | 443.385 |

## 代码、模型与适用范围

- [LoopedWAM 论文第 4.1 节与表 6](https://arxiv.org/pdf/2611.25595) 用于核对评测背景。文内没有把论文分数作为本机结果，未用自检挑路径。原文存于 `review/loopedwam.pdf`。
- 本地 LooSkip 为 `2118c4f910db61467660294d6a869f0e228e1e58`。[官方 LoopedWAM](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341) 本地 `../../third_git/LoopedWAM` 与核查时上游 HEAD 均为 `51aac2536c4857275a66f0229ad02a1351a5c341`，工作树干净。共享 harness 为 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。其 RoboCasa 是 PandaOmron 或 365，RoboTwin 采用其他提交和默认指令配置。这里仅复用与官方一致的资产和依赖。版本证据见 `review/commits.txt`，安装脚本审查见 `review/setup_scripts.txt` 及两份协议审计。
- [模型卡](https://huggingface.co/anhdao69/LoopedWAM/tree/79fd79721b80dead1a38fca88183164d81d02d54) 和 [官方 SHA256SUMS](https://huggingface.co/anhdao69/LoopedWAM/blob/79fd79721b80dead1a38fca88183164d81d02d54/SHA256SUMS) 锁在 `79fd79721b80dead1a38fca88183164d81d02d54`。本地 `weights/` 下四个实际文件均匹配官方清单和指定值。完整配置、参数量、映射、键数、统计量和绝对路径见 `checks/gr1_load.json` 与 `checks/twin_load.json`。检查记录在 `logs/weight_recheck.log`、`logs/wan_check.log` 及 `logs/final_inspect.log`。

```text
4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544  robocasa_gr1/LoopedWAM-E/dataset_stats.json
1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932  robocasa_gr1/LoopedWAM-E/policy.pt
7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095  robotwin50/LoopedWAM-E/dataset_stats.json
07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e  robotwin50/LoopedWAM-E/policy.pt
```

两个基准各用自己的 E 和统计量，四路共享，严格加载。E 自带视觉专家。两端共用只读 `../../checkpoints/Wan2.1-T2V-1.3B/` 的 VAE、UMT5-XXL 与 tokenizer，见 `review/wan.sha256`。没有另取非 E 教师。模型进程使用只读 loopskip 的 Python 3.10、torch 2.11.0+cu128、NumPy 1.26.4，区别于官方 pyproject 的 torch 2.7.1 与 NumPy 2.2.6。为控制显存，冻结 T5 原生 BF16 张量以 mmap 严格加载，按层搬至同卡，保留官方文本缓存。参考与静态实现同卡、同版本、同精度和同一加载方式。等价结论限于这些条件。

## 四条静态路径

固定 B1、Kv 4，每次规划调用一次视觉前向，保留 30 个虚拟槽的 K/V。按原虚拟槽查视觉缓存，按对应物理块查条件，保留时间表与 d=1/N。动作噪声在每次规划由独立 CPU Generator 重置至 42。没有跨请求视觉缓存、动态合批、重试、候选投票、噪声修饰、额外夹爪映射或任务特判。

| 路径 | Ka | N | 单步零基虚拟槽 | 每请求动作块 |
|---|---:|---:|---|---:|
| C | 4 | 2 | 0–29 | 60 |
| A | 2 | 2 | 0–2、15–29 | 36 |
| B | 2 | 2 | 0–2、15–20、22、24、26–29 | 30 |
| S | 4 | 5 | 0–29 | 150 |

[策略源码审计](review/policy.md) 逐项列出 R11 只读对照、官方模板、相机、本体、归一化、动作打包和源码行号。`src/policy_audit.py` 对 C/A/S 调未修改的原版推理入口，B 用独立显式槽和物理块表，另测空删除等于 A。记录预处理、每个 K/V、条件、实际调用轨迹、每步速度与更新、反归一化和前缀的连续字节比对。实发时逐步核对控制器收取的命令，终止时仅消费实际执行的前缀。每个基准两任务首个真实请求的 shape、dtype、范围与 SHA256 见 `review/<基准>_engineering_<签名>.json` 中 tasks，完整轨迹见 `checks/<基准>/<签名>/step0/*.json`。所有摘要均为原始字节 SHA256，记录文件按规范化 JSON 做 SHA256 完整性校验。

## R13A 执行说明

所有命令在下列目录运行。主入口用只读 loopskip Python 启动，仿真环境由子进程独立激活。整个流程使用 B1。仿真通过继承的 Unix socket 通信，不开放网络端口。环境、下载和临时目录见 `src/base.sh`、`src/gr1_env.sh`、`src/twin_env.sh`。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13A
./reproduce_commands.sh inspect
./reproduce_commands.sh setup gr1
./reproduce_commands.sh setup twin
./reproduce_commands.sh selftest gr1 --gpu 2
./reproduce_commands.sh selftest twin --gpu 2
./reproduce_commands.sh verify gr1
./reproduce_commands.sh verify twin
./reproduce_commands.sh resume
```

- 上述是各操作的独立入口。资产齐备时无需再次安装。`selftest <基准> --step0-only` 只做到两项真实输入的等价检查与同观测延迟。完整自检按原生任务表固定第 1、2 项，RoboTwin 分别为 clean 和 randomized。四路均取第一个有效场景，独立进程两次冷启动。工程局永远不进入 results。
- `resume` 只读取 `plans/authorized.json` 最近一次 setup、selftest 或通过门禁后显式授权的单基准单路径 full，按记录的模式续接。inspect 与 verify 不改变授权。首个真实冷启动原子提交后，验收程序以 86 退出一次，外层脚本只对这个受控中断调用 resume。中断前后的 PID 和首局文件 SHA 分别在 interrupted.json、resumed.json。其余错误保留原始记录，正常失败与超时均已提交，不得重抽。显存或精测冲突释放本任务进程组并在 90 秒后检查。禁止修改已提交结果解决漂移。
- `plans/<基准>/<签名>/layout.json` 固定任务、条件、原生有效序号、上限、GPU UUID、渲染设备、worker 与槽 0。B1 按完整任务条件分片，避免拆分场景流。运行时在策略首次看到观测前记录初态、原生场景种子、指令和初始观测哈希。正式场景首次遍历时才写入同目录下 full/，后续路径按这些键拒绝漂移。这里没有预执行 11,200 个场景。自检用独立 sample.json 和 selftest/。
- `checks/<基准>/<签名>/step0/` 的每个 JSON 包含原生或显式参考与静态实现逐字节核验结果、完整轨迹张量摘要及 I/O。C、A、S 对应官方入口，B 用独立显式槽表，空删除回归 A。各路目录包含每次规划、实际控制命令、步数、终止及工程结果。gate.json 要求恰好 16 局、所有冷启动对逐规划相同、前缀验签及中断恢复成功。基准内只有一套 E 和一份统计量。若推理、仿真、依赖或设备映射变更，按新签名独立验收。
- `logs/<基准>/<签名>/` 含每次启动的日志和 GPU 余量、利用率、同卡进程采样。GPU 利用率是共享整卡指标，不能归因于单进程。步骤耗时按同步的模型请求计，整局计时从初态进入策略到原生提交，含规划、仿真和 IPC，不含加载模型、场景筛选与初始 reset。另计整轮墙钟。B1 同观测测试在每任务每路径暖机 2 次后采 20 次，从输入变换至原生前缀打包，含预处理和后处理，复用官方指令缓存，无视觉缓存，不含模拟器或 IPC。
- 仅基础设施故障可以续跑未提交的原场景。正式结果文件为 `results/<基准>/<签名>/<路径>/<任务条件序号>-<有效局序号>.json`，内含 sha256，临时文件写入后 fsync、原子替换并持久化父目录。每局都与计划双向核键。聚合前还核对路径间键集完全相等。按任务、条件记录成功率、整局时间均值、成功局耗时均值、累计规划时间均值、规划次数和实际控制步数。W 是前者成功而后者失败的局数，L 反之，净胜为 W−L，双侧精确 McNemar 使用二项分布 p=0.5 的双侧检验，无不一致对时 p=1。clean 与 randomized 分开。样本键不齐时禁止出表。
- `results/<基准>/<签名>/throughput-<路径>.json` 记录第一批可用分片实际启动到最后一次原子提交的墙钟吞吐，包含中断时间，并汇总各 UUID 的本进程组显存采样。分段时间在 `wall-*.json`。CPU 负例见 `logs/final_unit.log`、`logs/report_unit.log`、`logs/twin_contract_prefix.log`，涵盖损坏、覆盖、SIGKILL 恢复、双向核键、错误初态或种子、分条件配对、截断、拒绝候选和已提交前缀重建。没有在正式域启动仿真。未实现 B4。

## 仅供后续明确授权的正式运行

以下命令没有在本轮启动。先在 OUT 执行 verify，只有当前签名下两项 Step-0、全部 16 局 B1 冷启动及真实中断恢复通过，full 才接受该基准的一条路径。每条命令都独立启动固定八卡的 B1 分片，一次只运行一条。C 和 A 共 22,400 局，加入 B 共 33,600 局。每条 GR1 命令对应 1,200 局，每条 RoboTwin 命令对应 10,000 局。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13A
./reproduce_commands.sh full gr1 C
./reproduce_commands.sh full gr1 A
./reproduce_commands.sh full twin C
./reproduce_commands.sh full twin A
```

独立的跳层候选 B 仍需验证，未引用 R11 选择结论。S 仅标记最高计算量配置。

```bash
./reproduce_commands.sh full gr1 B
./reproduce_commands.sh full twin B
./reproduce_commands.sh full gr1 S
./reproduce_commands.sh full twin S
```

启动正式命令后，若发生基础设施中断，执行 `./reproduce_commands.sh resume` 只续最后授权的单个配置。如已切换其他授权，可再次执行原 full 命令按签名补齐缺项。不要跨签名手工拼接结果。C−A 固定 N，B−A 固定 Ka 和 N，S−C 固定 Ka。汇总的净胜按前者减后者。审阅 `src/report13.py` 和 `results/<基准>/<签名>/report-*.json`。

## 下一轮数据清单

本次只核查来源、目录和元数据，未下载训练示范或整套 latent。

- GR1 依照官方 [download_robocasa_gr1.py](https://github.com/anhdao69/LoopedWAM/blob/51aac2536c4857275a66f0229ad02a1351a5c341/scripts/download_robocasa_gr1.py) 及 `src/loopedwam/data/robocasa_gr1.py` 的 GR1_FOLDERS。来源为 [NVIDIA GR00T X-Embodiment Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f)，24 个目录合计 42,023,804,165 字节，名义每任务 1,000 条。已查本地及共享目录未见该 24 目录副本。具体清单和各目录字节数见 `review/gr1_inventory.json`。后续按 episode、frame 读取 Parquet 和对应 ego_view 视频，按 GR1_SELECT 从 44 维选取 29 维，按实际 12 步前缀分左右臂、左右手、腰部估计误差。
- [yuanty/robotwin2.0-fastwam](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam) 在 `/home/shared/RoboSIM/RoboTwin/robotwin2.0` 有本地副本，缓存 revision `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。79,938,487,595 字节，27,500 份 Parquet、82,500 个视频，统计量 SHA 与本次 E 相符。明细见 `review/twin_inventory.json`。后续按 metadata 的 chunk、episode、帧索引仅读选定窗口并对齐三路视频。按 24 步前缀，把左臂六关节、左夹爪、右臂六关节、右夹爪分组。若后续构造 Router 标签，需按各组实际执行长度处理短尾，另行确定量纲与权重，不带入 LIBERO 常数。

