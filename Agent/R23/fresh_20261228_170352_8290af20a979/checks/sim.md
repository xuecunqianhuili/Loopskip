# RoboTwin 建场和示范校验

本记录对应 `R23_20261228_170352_8290af20a979`，以下相对路径均以本轮 WORK 为根。

## 来源及执行

- 从 [RoboTwin 官方提交](https://github.com/RoboTwin-Platform/RoboTwin/tree/bf44be51cf5717a5595ce59447f2cf5263d2aa95) 直接提取 `deps/RoboTwin`。应用 [LoopedWAM 的 FastWAM 补丁](https://github.com/anhdao69/LoopedWAM/blob/51aac2536c4857275a66f0229ad02a1351a5c341/experiments/robotwin/robotwin_eval.patch)，在本轮副本中通过反向应用可行性检查。版本、修改后的摘要及策略链接在 `plans/sim.json`。
- [官方原始数据与资产](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186) 的三个仿真压缩包均已和官方 LFS SHA-256 比对。完整清单在 `plans/assets.expected`，解压及本地路径替换记录在 `logs/sim_assets.log`。使用本轮目录内的资产副本。
- 运行环境支持原生 SAPIEN 的 `rt` 着色器、32 次采样、8 层光路、OIDN 去噪。测试记录在 `logs/sim_render_2.log`。每局另从原生 render_system 获取 PCI 地址和 CUDA ordinal，对照 NVIDIA 设备 UUID。
- `src/sim.py` 根据作者配置构造双臂 Aloha，每候选先调用 `setup_demo / play_once / close_env`，确认 `plan_success` 和任务自身 `check_success()`，再同种子建场。仅原生不稳定异常和专家失败被登记为拒绝，其他异常保留原键等待修复。通过真实 `get_instruction()` 读取二次建场后生成的 `unseen` 指令。RoboTwin 对 NumPy 和 Torch 设种，另在调用原生指令生成器前给 Python random 设当前场景种子，避免进程复制或并发改变指令。每候选恢复原版 Python 可变的杂物边界默认值，消除上局桌面偏移残留。
- 成功判据及每一步控制都由原始的 `take_action(qpos)` 执行。作者 LoopedWAM 的部署配置将 `skip_get_obs_within_replan` 设为 true。每次规划时调用一次 `get_obs`，保留 `take_action` 内部的渲染、物理步进及成功检查。关闭 FFmpeg 写出，三视图原始规划输入在 `plans/NNNN/obs.npz`，逐步本体与物理关节记录在每局的 `sim_steps.jsonl`。
- clean 与 randomized 工程场景 `engineering.click_bell.clean.23000000` 和 `engineering.click_bell.randomized.23010000` 分别已核对两端 `sim_obs.jsonl` 的 3 次请求和 `sim_steps.jsonl` 的 55 个控制。排除时间字段后每行均一致。

## 原始示范

`src/demos.py` 对每个任务、设置单独按本轮 run_id 及轨迹索引产生确定性排列。每五条中排序第二条为隔离校准，其余归训练，轨迹绝不跨组。每条只从原始示范的 seen 描述中固定抽取一个，场景闭环继续使用实际 unseen。每个观测仅有 head、left、right、state、instruction。所用训练示范条目的 `source`、完整 revision、压缩成员偏移、CRC32 和成员 SHA-256 可从 JSONL 行复核。大 ZIP 用 HTTPS 206 按范围读取目录及原始成员，登记的是整包官方 LFS 摘要，未下载整包自行复算。每个提取成员的本地 CRC 均与中央目录比对，复读检查 SHA-256。

RoboTwin 原始 `envs/utils/pkl2hdf5.py` 用 OpenCV 直接对 RGB 数组作 JPEG 编码，配对使用 `cv2.imdecode(..., IMREAD_COLOR)` 恢复原通道顺序。锁定版本 `policy/pi0/scripts/process_data.py` 与 `policy/DP/process_data.py` 都把图像和联合状态第 t 帧与第 t+1 帧的绝对关节命令配对。LoopedWAM 的 `src/loopedwam/data/windows.py` 对齐转换后的 action 第 t 到 t+31 行，填充沿用尾行并在损失中排除。Router 监督只取 `valid[:24]` 的有效步。每条真实示范直接检查 vector 与左六关节、左连续夹爪、右六关节、右连续夹爪的拼接相等。

对 `raw/pilot.jsonl` 的四条原始轨迹，校验 309 个逐帧窗口、每个窗口第一条动作时刻、晚于有效终点的全部填充及官方 Z-score 正反变换。没有截断样本，最大往返误差约为 2.38e-7。证据在 `checks/demo_pilot.json`。这项数据检查没有训练更新，也不参与闭环计数。

在 WORK 中复核已取回的小样本可使用以下命令。

```bash
source bin/active
CUDA_VISIBLE_DEVICES='' python src/demos.py --work "$WORK" --run-id "$RUN_ID" --manifest "$WORK/raw/pilot.jsonl" --read-only --audit "$WORK/checks/demo_pilot.json"
```

## 场景流和训练重放入口

`src/scenes.py` 的 `--split` 只接受 training、calibration 和 dev。候选按 `plans/protocol.json` 确定区间、任务序及设置序，一个任务设置的所有候选由同一 shard 管理。启动每个 shard 时传完整 WORK、run_id、任务与设置选择、每格数量、shard 总数和编号。恢复时额外传 `--resume`，每份检查点均核对身份、源文件、配置、已提交尝试以及未完成预约。合并用相同参数将 `--shard-id N` 换成 `--merge`。生成的每份 `manifest.sha256` 可由 `sha256sum -c` 复查。完整提交记录在 `attempts.jsonl`。

`src/replay.py` 限定训练场景。每个模型请求都经 harness。先录 Fixed42 母轨迹，再在新进程仅重放已记录的控制前缀作一致性诊断。诊断没有模型推断、得分或监督标签。确认状态和 RNG 完全重合后，独立 harness 轨迹按 42、39、45 顺序分别只覆盖一个规划，后续恢复 Fixed42。42 还必须复现整条母轨迹。任一差异导致整个批次停止且不产生标签，基础设施错误另记。实际执行状态以总控记录为准。
