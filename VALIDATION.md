# 本机验证记录

本次使用真实演示文件与仿真器做短跑，目的为验证程序、张量与数据接口。未完整训练，也未跑每任务 50 次的正式评估。所有短跑初始策略均未在截断的执行窗口内完成任务。以下数字不能用于成功率、速度收益或物理阶段相关性结论。

## 训练和复现

- 在 `loopskip` 环境完成 CPU 冒烟、双进程训练、三组静态基线、四卡 A800 BF16 训练和 4 类 Router 拟合。LIBERO 仿真在带 robosuite 1.4.0 的 `easywam` 环境完成。本机将转换器额外使用的 diffusers 0.30.3 安装在 `simulator/conversion_packages`，只给重放子进程加载。未在空白机器上重建环境。
- 对实际模块注册前向钩子，确认七个路径层号及层数。随机非零调制时，融合多出口与独立各挡输出在 PyTorch 数值容差内吻合。浅挡 1 的训练共执行 48 次块调用，含一次 Prelude 和五次共享 Coda。蒸馏项对教师无梯度。检查了 XSA 正交性、补齐维度、受限 Oracle、K=1/2/4 状态路由每块只调用一次。
- `outputs/smoke/elastic` 与 `outputs/smoke/resumed` 为双卡、宽 32、rank-8、4 步训练。恢复第 2 步再跑到第 4 步，原始模型和 EMA 的逐张量最大绝对差均为 0。
- `outputs/smoke/width512` 为 57,097,735 参数的低维主干，四卡各 32 条样本，训练 8 步。`outputs/smoke/timing512.jsonl` 含七个静态挡和 joint 的 K=1/2/4 计时，使用 A800、BF16、完整编译尾部及显式 CUDA Graph，每项预热 5 次计时 12 次。显卡存在其他负载，未测试独占 3090。
- `outputs/smoke/quick` 为 `bash scripts/smoke.sh outputs/smoke/quick` 的实际结果。`outputs/smoke/roll` 另外验证了多卡监控、七挡、受限路由、初始状态配对、报告与 Gates。短轨迹成绩均为零，三道 Gate 均未通过。

## 数据和仿真

- Robomimic 低维 4 个 PH 任务各 200 条演示。用上游重放程序从每个任务选 3 条转换，RGB 样本单独保存在 `outputs/smoke/rgb`。Lift、Can、Square 使用 84×84，ToolHang 使用 240×240。完成 RGB 训练和双卡 EGL 短闭环，视频在 `outputs/smoke/rgb_roll`。
- 官方 LIBERO-Spatial 与 LIBERO-10 共 20 个 HDF5，19,967,659,668 字节，下载时逐文件校验 SHA-256。共 1,000 条轨迹，200,340 帧。目视核对过一个 Spatial 任务的训练图像与仿真首帧。20 个任务均通过数据加载和短闭环。
- `outputs/smoke/libero20` 是 68,565,063 参数的视觉主干，四卡各 8 条样本，训练 3 步。`outputs/smoke/router20` 缓存抽样 64 个训练窗口和 64 个验证窗口，各 4 个流步。joint Router 有 194,393 个参数。
- 第一次 Router 只有两次优化更新，K=2 每任务各跑 1 条 6 帧短轨迹，全部选择 Gear 4。接着复用相同缓存，设 `router_batch=16 epochs=10 tag=_batch16 target_depth=12`，以验证交叉熵选中第 9 轮。K=4 在两个任务各跑 32 帧，每 4 帧重新规划，观测到 Gear 0、3、4。此处同时改变了训练轮数、批量、评测范围及 K，不能单独归因。正式实验应关注路由直方图、每任务表现与实际深度。
- 汇总见 `outputs/smoke/roll20/results.csv`。两个带视频的例子在 `outputs/smoke/roll20/44d668ff0d0548d898500b7ed36c1896/k4/joint_batch16`，每个任务的 MP4、JSONL 和深度图同目录。
