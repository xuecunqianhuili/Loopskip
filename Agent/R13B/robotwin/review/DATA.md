# RoboTwin 2.0 训练数据与时序复核

数据门禁见 `checks/g0_data.json`、`checks/g0_coordinates.json`。只使用发布的训练示范。未取评测局作样本，未计算成功率。模式推断证据见 `checks/strata.json`，训练入口不使用像素分类器。

## 来源和范围

本机只读目录 `/home/shared/RoboSIM/RoboTwin/robotwin2.0` 共 79,938,487,595 字节，含目录项。来源是 [Fast-WAM 处理的 LeRobot v2.1 发行版](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam/tree/aac262c35d02cc71b2f6ef670bd65fd9f2bb2547)。本地 HF 下载记录中的八个归档分片、说明、统计表和 .gitattributes 都指向同一提交 `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。README、统计表及 .gitattributes 的 Git blob 标识与下载记录一致。已解包副本可直接读取，未重新下载。原归档已不在同一目录，无法据此宣称复核了全部原归档的 SHA256。

数据卡标注 MIT，并列出 Fast-WAM 与 RoboTwin 2.0 引用要求。另核对本地三个代码仓库的 LICENSE 均标注 MIT。具体代码对应 [LoopedWAM](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341)、[FastWAM](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4)、[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/bf44be51cf5717a5595ce59447f2cf5263d2aa95)。仿真代码引用 R13A 已应用官方补丁的只读副本 `Agent/R13A/vendor/twin/RoboTwin`。下文模型源码相对 `third_git/LoopedWAM`，仿真源码相对该补丁副本。实际代码和统计表 SHA256 见 `checks/g0_coordinates.json`。

| 训练层 | 轨迹 | 每帧一个窗口 | 真实 t+24 | 完整 H32 |
|---|---:|---:|---:|---:|
| clean | 2,500 | 549,787 | 489,787 | 472,287 |
| randomized | 25,000 | 5,525,316 | 4,925,316 | 4,750,316 |
| 总计 | 27,500 | 6,075,103 | 5,415,103 | 5,222,603 |

- `meta/info.json` 的 train 区间覆盖所有 27,500 条，长度从 74 到 1,084。每任务 550 条，50 个任务。发布数据未逐条写入 clean/randomized 字段。按 `scripts/prepare_data.py:99–130` 的任务规模、按升序的 episode 和任务名排序，每组偏移 0–49 标 clean，50–549 标 randomized。
- 全部 994,239 个不同的“任务及模式层、指令”组合均能匹配对应任务 `description/task_instruction/*.json` 的 seen 模板。每任务后 500 条的头部视频每帧平均字节数，最小也达到同任务前 50 条的 1.35 倍。另在每层首、中、末轨迹解码头部首帧，取 RGB 像素块 `[20:40,20:100]`。两个模式各 150 张，clean 跨样本各通道标准差为 4.36、6.17、6.79，randomized 为 29.84、27.84、30.58。与 `task_config/demo_{clean,randomized}.yml` 的背景、杂物和灯光设置一致。这些检查用于佐证固定分段，未按图像属性重标或剔除轨迹。
- 按 Parquet 的逐帧 `task_index` 查 `meta/tasks.jsonl`。全部 6,075,103 行对应文字均属于该条 `episodes.jsonl` 的 tasks 列表。全部 921,032 个索引都被用到。保留了原始 ID，以 `src/loopedwam/data/text.py:10` 的 DEFAULT_PROMPT 格式化。官方准备器会按字符串重新编号，这里直接保存源 ID 和同一提示字符串，由上层计划只编码用到的文本。不可把同轨迹所有帧都替换成第一条指令。

## 时钟与真实观测

1. `src/twin_rows.py` 逐个读取 27,500 个 Parquet 文件，核验全局 index、episode_index、连续 frame_index、float32 时间戳等于 t/50、动作和状态为有限的 14 维 float32。每 500 条保存文件摘要和输出切片校验。汇总见 `checks/rows.json`。
2. `src/twin_video.py` 检查 82,500 个 MP4 的格式、时基、样本表、帧数、偏移和码流长度，视频合计 78,906,108,146 字节。18,225,309 个采样项每项 256 PTS，时基 1/12800，三路均为 AV1 的 640×480。汇总 `checks/videos.json` 包含头部与 moov 的组合摘要。这部分只检查文件结构，没有宣称解码并哈希了全部像素。
3. `src/twin_g0.py` 在 100 个层各取首、中、尾三条轨迹，检查 900 条视频的所有包时间戳。每轨迹取 t 为 0、floor(L/2)、L−25、L−24、L−1，共 1,500 个窗口。分别重查状态、当前和未来三路图像各自区域、指令、动作及尾部填充。900 个窗口有未来帧，600 个无未来帧。记录见 `checks/g0_cells/*.json`。三份原始例见 `checks/g0_clean.npz`（e=0，t=0）、`checks/g0_randomized.npz`（e=50，t=70）、`checks/g0_tail.npz`（e=50，t=140，无未来项）。
4. 时刻 t 的输入是该行图像、关节状态和指令。H32 动作为 t 至 t+31，越界动作沿用末行并提供无效掩码。未来标签严格取 t+24 的单帧，前提是 t+24 小于该轨迹长度。窗口末尾 660,000 个无未来样本返回 `None`，不复用尾图、不越轨迹。训练发布时钟上相距 6,144 PTS，即 480 毫秒。原版 `src/loopedwam/data/windows.py:23–25,62–79` 的 VIDEO_OFFSETS 是 0、4、…、32，因此 t+24 对应零基第 6 个偏移。R13B 单帧从源视频直接读，未对 24 再乘 stride。
5. 上述 480 毫秒描述发布数据时间戳。仿真 `envs/_base_task.py:245–246,1429–1497,1501–1688` 的物理步默认 1/250 秒，示范采集配置 save_freq 为 15，动作段边界还有额外采样，评测命令内部会插补。不据此推算 24 个控制命令的物理执行时长。

## 动作与相机

发布数据与 R13A 评测用 E 统计量的实际 SHA256 均为 `7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095`。数据读取器输出原始坐标，归一化由上层且仅执行一次。

- `meta/info.json` 与 `envs/_base_task.py:507–517,1501–1564`、`envs/robot/robot.py:494–505,609–659` 一致。索引 0–5 为左臂六个驱动目标，6 为左夹爪，7–12 为右臂六个驱动目标，13 为右夹爪。每臂顺序为 waist、shoulder、elbow、forearm_roll、wrist_angle、wrist_rotate。夹爪值连续且范围为 [0,1]，左右严格落在开区间内的动作分别有 545,947、532,650 条。未二值化或取反。
- 对全部 6,047,603 个有下一行的时刻，action[t] 与 state[t+1] 逐元素精确相等，差异为 0。示范 t+24 的状态对应动作块零基第 23 行，验证了无一帧偏移。`experiments/robotwin/loopedwam_policy/deploy_policy.py:40–49` 按 qpos 顺序执行绝对位置，预测 32 行，通常执行前 24 行再规划，提前终止时允许更短。
- 官方 `src/loopedwam/data/normalizer.py:10–47` 和 `src/loopedwam/policy.py:36–55` 的 z-score 按维设置 scale=1/(std+1e−8)，offset=−mean/(std+1e−8)，归一后限制到 [−5,5]，反变换为 (x−offset)/scale。全表动作有 62,792 个标量发生截断，状态有 87,982 个。排除实际截断项的 float32 往返最大绝对误差为 4.7684e−7。没有忽略截断项训练。`src/twin_coordinates.py` 在 1,500 个窗口调用官方 Windows.fields，文本嵌入查找处仅返回原提示以核对字符串。归一动作、状态、动作填充掩码和 t+24 填充掩码均逐值一致。
- 三视图取 `cam_high`、`cam_left_wrist`、`cam_right_wrist`，解码为 RGB24。部署 `experiments/robotwin/loopedwam_policy/deploy_policy.py:16–27` 使用 PIL 双线性直接缩放。上方为 320×256 头部，下方左右各 160×128，输出 HWC uint8 [384,320,3]。后续按部署转换为 CHW bf16，再乘 2/255 减 1。示范源图为 640×480，R13A 仿真实测输入为 320×240，二者按相同目标布局打包。
- 原版训练 `scripts/precompute_latents.py:71–76` 先按 float32 除 255、抗锯齿缩放到 320×240，再按目标布局二次缩放，最后映射至 [−1,1] 后转 bf16。本次按部署方式读入。以下是相同源图在 CPU 上对实际原训练函数与直接 PIL 部署公式的对照。原始哈希保存在 `checks/g0_data.json` 的 examples。每张图共 368,640 个标量。

| 示例 | 不同标量数 | 平均绝对差 | 最大绝对差 |
|---|---:|---:|---:|
| clean | 84,346 | 0.00128942 | 0.0937500 |
| randomized | 303,719 | 0.00798815 | 0.1286774 |
| 无未来 | 322,753 | 0.00962062 | 0.0888672 |

## CPU 读取与断点

环境为只读 loopskip Python 3.10.22、PyAV 16.0.1、Pillow 12.0.0、NumPy 1.26.4、PyArrow 23.0.0、Torch 2.11.0、TorchVision 0.26.0。以下命令都在 RoboTwin 输出目录执行，默认只做数据准备和校验，`inspect` 需要上层已生成固定计划。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robotwin
./src/prepare.sh
./src/prepare.sh inspect
```

`src/domain_data.py` 中 Dataset.read 与 read_many 是基准实现。批读输入为 (episode,t) 序列，返回保持请求顺序的字典列表，包括 image、future、state、action、prompt_id。状态、动作与 ID 分别映射 `data/state.npy`、`data/action.npy`、`plans/prompt_id.npy`。可直接使用 `domain_cache.read_many(ds,items)` 在同一批中读取缓存帧和按需解码的未命中帧。

固定计划含 1,388,800 个窗口，其中 1,238,230 有未来。当前帧和未来帧合并去重后共 2,345,086 个三视图，仅缓存计划用到的 RGB，净载荷 864,492,503,040 字节，约 805.1 GiB。按轨迹第一次出现在计划中的先后顺序构建，每轨迹只取需要的时刻，校验 AV1 关键帧及包时间戳。各条轨迹独立顺序写入，先同步图像数据再原子提交包含逐帧 SHA256 的索引。复跑时逐帧验签并跳过已有完整轨迹，读取时也按帧验签。工作线程拥有各自的视频容器和缓冲。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robotwin
./src/start_frames.sh
cat run/frame_cache.pid
tail -n 3 logs/frame_build.log
cat cache/frames/*/progress.json
```

启动脚本使用进程锁、独立会话、两工作线程、nice 6、禁 GPU，可断开终端。首次在兼容 CPU 部署且无构建进程时可用 `./src/prepare.sh probe` 编译并核对 SIMD 实现。未通过门禁或显式设置 `R13B_TWIN_SIMD=0` 时，读取走 PIL。签名覆盖计划、G0、代码和解码库版本，签名变化进入新目录。

- `src/twin_bilinear.cpp` 只处理上述固定分辨率，水平核用等价整数权重，垂直采用 22 位定点权重，两次取整。67 个测试图案和 969 个真实计划帧的原生 PIL 比较通过。合并真实帧摘要为 `1c3e2e6acbe48ec1f1feaf297a1b24d6007c288026cc149aea2979297ebafa92`。51 个零散请求及双线程 6 批各 13 个混合请求逐字段一致，见 `checks/frame_probe.json`、`checks/frame_simd_*.json`、`checks/frame_thread_test.json`。
- 限两条轨迹的中断续接小测提交 182 帧，重启后新增 0 帧，混读通过，见 `logs/frame_build_test.log`。独立普通优先级的 969 帧 CPU 小测含写盘和校验为 56.70 帧/秒。在线零散请求独立小测 SIMD 20.29 窗/秒、原生 PIL 16.43 窗/秒。实际持久进程为 nice 6，机器竞争会改变墙钟时间。以上数据不表示模型吞吐，也不用于承诺训练完成时间。
