# RoboTwin-Dev200 场景与复放

[协议](protocol.json)和[进度](progress.json)分别由 R19A v2 维护。开发集仅用于研发比较。每路 200 局，50 个任务各保留 clean 和 randomized 两组，每组按专家候选顺序取前两个不同的有效初态。任何受测策略开始前，必须有完整的 `dev200_v1/manifest.jsonl`、`dev200_v1/READY.json` 和协议的 READY 标记。序号标签见[200 行布局](dev200_v1/layout.json)。四路使用同一场景身份。先评各组的第一个初态，再评各组的第二个初态。

## 复用依据

[只读验签](selection19.py)仅复用修复后无需策略的[专家重放证据](../../../R13B/robotwin/recovery/checks/incident/4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786/expert_recovery.json)中的 000-000 和 000-001。两条均是 adjust_bottle clean。接受种子依次为 4300001 和 4300003，拒绝种子分别为 4300000 和 4300002。原生建场源文件、不可变工程副本、三路首帧、关节初值、实际指令、候选链及文字随机流均吻合。工程记录中超出两个序号的场景不进入开发集。

[历史指令漂移](../../../R13B/robotwin/review/instruction_drift.md)对应旧加载器。该版本没有完整的独立描述生成随机流与拒绝链，无法证明本轮实际指令和初态兼容。筛选器不读取旧 283 局的策略结果，不读取任何策略成功率，不按耗时或外部并发选择候选。已有记录只节省两个专家初态，正式成绩复用为零。

## 原生筛选

[专家进程](screen19.py)沿用 R13 的[原生加载器](../../../R13B/robotwin/recovery/eval_lease/native_twin.py)。每个任务和模式独立从 4300000 开始，使用 seed 42。按递增种子执行原生 setup、play_once、plan_success、check_success 和第二次 setup。描述生成器独享 Random(42)，使用原生 NumPy 选择 unseen 指令。R13 的原生描述生成规模保留，专家清单上限为每组两个。专家模式令 start 与 count 同为 2，仅使用已有的原生前缀检查回调，策略和计分回调均禁止。每个候选原子保存到 `dev200_v1/attempts/`。验收时保存初始物理指纹、三个相机与关节的字节摘要、随机流、拒绝序列、原文和证据路径到 `dev200_v1/screen/`。

[专家入口](expert.py)只能由 A 总控持有 UUID 租约后在 v2 目录调用，下式中的物理卡号来自租约。每次最多推进一组。启动时重新验签现有接续点。中断后重新走已提交的候选链，任何差异都须停止。逐局不可变。退出码 75 表示临时不可用，65 表示需要调查。

```bash
/home/jmguo/miniconda3/envs/loopskip/bin/python -Bu robotwin/expert.py --gpu "${physical_gpu}" --cells 1
```

## 冻结与复放

[发布器](freeze19.py)只在全部 100 组各两条通过完整验签后执行。以任务、模式和初态指纹复核唯一性，每种模式各 100 局。先发布规范化 JSONL 和签名场景索引，回读一致后写协议与 READY 标记。已发布内容不可替换。动作噪声为每次请求独立使用 seed 42 的 CPU FP32 标准高斯，形状 1×32×14。固定 H/E 为 32/24、N=2、d=0.5、B1。

[复放入口](simulator.py)提供 `protocol()`、`prepare(runtime,device)` 和 `check_scene(name,scene)`。每次按已冻结的候选链重建原生任务属性，明确限制可复放种子。专家过程生成的任务属性参与部分成功判定，不能绕过。启动时复核源文件、协议、清单和索引。首次规划前逐字节比较初态、实际指令、RGB 和关节值。已提交前缀只恢复状态，不重复推理或发送动作。动作分叉后的画面不要求相同。正式上卡前另做同卡重复、随机初始化、恢复和原生部署的逐阶段校验。

## CPU 复核

在 `Agent/R19A/v2/robotwin/` 中执行。专家运行时发布器返回 75，不干扰持锁进程。测试使用私有临时目录内的夹具，不会发布到真实场景库。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
/home/jmguo/miniconda3/envs/loopskip/bin/python -B test_dev200.py
/home/jmguo/miniconda3/envs/loopskip/bin/python -B check_scope.py
/home/jmguo/miniconda3/envs/loopskip/bin/python -B protocol.py
```

[CPU 单测](checks/cpu.log)覆盖可信场景、链条变化、越界复放、完整冻结、复验和篡改拒绝。跨卡图形进程的历史观测见[资源快照](checks/extra_graphics_001_003.json)。[显卡验证器](gpu_probe.py)对已租用的目标 GPU 验证 000-000 的首帧及物理初态，并核对监测进程观察到的全部 8 张卡的计算与图形占用。

## 图形设备隔离与复验

2026-12-26 北京时间 22:47–22:54，生成 001–003 组的三个专家进程均观测到额外占用物理 0 的 G 上下文，每进程 6 MiB。实际 SAPIEN 设备、主 C+G 上下文与租用设备一致。记录见[逐 PID 快照](checks/extra_graphics_001_003.json)。这些是无模型的候选筛选，未计分。仅指定 CUDA UUID 与核对主渲染 PCI 不能排除图形栈另开上下文。已确认附加占用发生在图形环境初始化期间，具体库的内部调用未经单独归因。

限制 NVIDIA EGL 厂商的[首次诊断](checks/gpu-5-mesa-1798296924032144101/report.json)未能通过 SAPIEN 的 can_render 检查，已停用该方案。保留原有 NVIDIA 驱动、Vulkan ICD、SAPIEN 与渲染设置。在隔离的仿真子进程中用 [Linux Landlock](device_scope.py) 减少文件设备访问权限。按 UUID、PCI 和设备次编号校对后，仅允许目标编号的 NVIDIA 设备文件和对应 DRM 节点。父进程与共享环境保持原状。

北京时间 23:01–23:04，物理 4 上[独立重放 000-000](checks/gpu-4-isolated-1798297302584898082/report.json)。原生先拒绝 4300000，再接受 4300001。原指令、三相机、关节、初态与既有记录完全一致。[365 份全卡 NVML 采样](checks/gpu-4-isolated-1798297302584898082/nvml.jsonl)仅见目标 GPU，峰值 5541 MiB，C 和 G 的同一 PID 显存不重复相加。[阶段记录](checks/gpu-4-isolated-1798297302584898082/probe.log)和[运行中句柄快照](checks/renderer_fds_3821379.json)保留了验证证据。

通过后已在专家和计分仿真入口安装进程隔离。[安装回执](binding/approved.json)包含安装前后文件摘要及探针证据。[安装后 CPU 复验](checks/activation.log)覆盖八个物理卡的元数据及错误 UUID 拒绝，检查原 8 个场景均可验签。未以此替代其他物理卡正式上卡前的真实复放。原 001–003 组仍须在新隔离环境重放，与已锁定的原始记录逐项相同才可送入策略。发现变化立即停止。

## 032 组的初态复核

2026-12-27 北京时间 00:26:28，open_microwave 的 clean 组两条候选都通过原生专家筛选。R13 的 `_fingerprint` 包含普通刚体的世界位姿和关节系统的 qpos、qvel，未覆盖关节系统根节点在桌面上的世界位姿。微波炉按任务脚本在不同位置固定，种子 4300000、4300001 因此得到相同的原生摘要。首次筛选在此中断。场景清单尚未冻结，尚无任何策略结果。

14:41:30 在物理卡 3 从原候选流起点复放，两个种子及指令采样链均与原始记录一致。两次根节点的世界坐标分别为 (−0.02200016, 0.17271651, 0.87430406) m 和 (−0.02148836, 0.19959088, 0.87430406) m，距离 0.02687924 m。机器人根节点位姿相同，三路相机首帧各自不同。14:44 已提交 032-001，接着处理原定 033 组。[签名复核](checks/pose_update/verification.json) · [旧版脚本](checks/pose_update/pre/) · [最初 65 条记录摘要](checks/pose_update/original65.sha256) · [候选记录摘要](checks/pose_update/attempts32.sha256)

前 32 个完整组保留已有物理指纹和原始首帧。自第 032 组起，[专家脚本](screen_pose19.py)在原生第二次建场后追加[根节点世界位姿](pose19.py)，包括从断点复放的 032-000。原生摘要相同时须证明根位姿实际不同，且完整初始输入不同。四元数整体变号不构成不同朝向。所有组都检查不同 seed、原始采样链、完整输入以及专家判定。清单绑定根位姿及旁证哈希，计分时在第一条规划前同时核对原生指纹、原始指令、位姿与首帧，包括恢复时的前缀。原始场景记录和候选顺序不变。
