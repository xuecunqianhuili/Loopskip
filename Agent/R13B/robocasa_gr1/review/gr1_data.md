# GR1 训练集与时序核验

## 来源与范围

来源为 NVIDIA 的 [PhysicalAI-Robotics-GR00T-X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f)，版本锁定 `ea7ac0b68f87da62f1e726771bba0fe74300802f`。原始数据卡保存在 `review/dataset_card.md`，第 2 行为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，第 14 行说明用于 post-training，第 60–87 行列出本次使用的 24 个下采样目录。这里的衍生处理包括投影到 29 个关节、解码 RGB、建立窗口索引和时序校验，保留来源与变更说明。

LoopedWAM 代码在 `third_git/LoopedWAM`，提交 `51aac2536c4857275a66f0229ad02a1351a5c341`。训练集选择跟随 `scripts/download_robocasa_gr1.py` 和 `src/loopedwam/data/robocasa_gr1.py` 的固定目录列表。服务器既有 RoboSIM、EasyWAM、FastWAM 与用户代码及 HF 缓存未检出本版 24 任务副本。每任务 1,000 局。LeRobot v2.0 的部分 `info.json` 中有 `splits.train="0:100"`，官方 LoopedWAM 加载程序按 `episodes.jsonl` 的完整 1,000 局读取，本次遵循它。只取卡中 `gr1_unified.*_GR1ArmsAndWaistFourierHands_1000` 的 24 个目录。

逐目录清单位于 `cache/<revision>/manifest.json`。48,000 个大文件按 LFS oid 核对实际 SHA256，120 个 metadata 文件核对 Git blob SHA1，同时核验尺寸，总计 42,023,804,165 字节。匿名下载并发上限为 16，服务端限流后自动回退。下载顺序为各任务第 0、500、999 局，然后 RMS、固定标定批、训练首次使用顺序。下载优先级对采样计划和分片均无影响。启动时只对完整验签文件跳过下载，提交采用同目录原子改名。

## 窗口语义

- `scripts/prepare_data.py:134–178` 按官方任务顺序、局号、帧号排列。6,020,058 帧，20 Hz。每帧 `task_index` 须与 `annotation.human.coarse_action`、任务内文本表、`episodes.jsonl` 文本及 `plans/prompt_id.npy` 一致，保留 `unlocked_waist: `，使用 `src/loopedwam/data/text.py` 的 DEFAULT_PROMPT，共 186 条完整提示词。
- `observation.state` 与 `action` 原始维度均为 44。按左臂 0:7、右臂 22:29、左手 7:13、右手 29:35、腰部 41:44 排列成 29 维，先读 float64，取得关节后转 float32。核对时间戳与 t/20 的偏差不超过官方 2 毫秒，MP4 包的显示时间戳严格等于 t/20。校验每局长度、任务内连续行号以及仅末帧的 next.done。
- `src/loopedwam/data/windows.py::Windows.fields` 取 t 帧本体和 t 到 t+31 的动作，尾部重复本局末动作。父层独立生成掩码。当前帧与 t+12 帧分别作为独立图像，只有 t+12 严格小于本局长度时才有未来帧，共 5,732,058 个有效窗口。其余 288,000 个窗口的 future 为 None。
- `scripts/precompute_latents.py::decode_all` 用 PyAV 按呈现顺序转为 RGB24。原始 MP4 已含 256×256 视野和上下留黑。部署端对应 R13A 的 `review/gr1.md` 第 15 行。原相机截取行 310:770、列 110:1130，经 480×720、上下各 120 行黑边、256×256 得到几何有效行 43:213。360 次真实抽查的上部、中央、下部 RGB 均值约为 0.12、147.58、0.15。编码产生的黑边内微小非零值原样保留。VAE 的 32×32 特征图可取完全落在有效区的 6:26 行池化。

## 复现与证据

在 `Agent/R13B/robocasa_gr1` 下运行。

```bash
bash src/prepare.sh index
bash src/prepare.sh data
bash src/prepare.sh verify
bash src/prepare.sh frames
```

`data` 是默认模式，会复用在途下载和审计锁。若计划已生成，`frames` 可同时独立运行。该可选缓存只解码计划中使用到的 2,407,164 张不同 RGB 帧，计入逐帧 SHA256 共 473,344,728,960 字节，按版本、计划、PyAV、读取器签名隔离。缓存按局原子提交。读取时核对帧哈希，缺失时按相同 episode 和 t 读取原始视频，绝不替换样本。

`checks/g0_samples.json` 记录 24 任务各取 3 局，每局 t=0、中间、L−13、L−12、L−1 共 360 个样本与官方顺序解码及向量选择的对照。每个样本记录帧、状态、动作哈希和有效未来边界。缓存独立测试见 `checks/framecache_samples.json`，共 240 个请求，含重复查询和 24 次真实回退，逐样本逐字段字节核验。

进度可看 `run/download.json`、`run/validation.json`、`run/framecache.json` 和 `logs/gr1_*.log`。下载 MBps 字段在重启后会暂时计入既有文件的本地复核，用相邻时间点字节差估计网络速度。全量通过以 `checks/g0_data.json` 的 passed 为准，它依赖 `checks/corpus_sha.json`、`checks/alignment.json`、`checks/g0_samples.json`，包含全量 extrema 与本基准官方 E 归一化文件 float32 逐项核对结果。可选缓存的全量结束标志另见 `checks/framecache.json`。

## 全量数据结果

北京时间 2026-12-24 21:33:48 完成全量下载与清单验签，21:33:56 完成逐行核验并发布 `checks/g0_data.json`。首轮下载于 20:10:09 启动，20:15:25 为按 RMS 与标定计划排序而停掉本任务首个下载器，随后验签续接。最终共 24,000 局，6,020,058 帧，逐行任务与时间对应均通过。时间戳相对 t/20 的最大偏差为 26.7029 微秒。状态和动作的全部 29 个维度的 float32 最小值与最大值均逐项等于官方 E 统计，最大差为 0。数据门禁回执 SHA256 为 `1715ec563d43f4a7b924a17d30e981a0af1dfd6c08dd94220315bb3933bdd83e`，原始日志见 `logs/gr1_pull.log`、`logs/gr1_audit.log`、`logs/gr1_samples.log`。可用 `bash src/prepare.sh verify` 对同一清单进行独立复核并比对发布后的向量映射与 360 个真实窗口，输出 `checks/gr1_reverified.json`。

北京时间 21:38:05，独立复核重新读取并验证了 48,120 个文件，发布后的内存映射向量与 360 个窗口的状态及动作哈希全部吻合，见 `checks/gr1_reverified.json` 与 `logs/gr1_prepare.log`。这些核验不依赖尚在后台构建的按计划去重 RGB 缓存。
