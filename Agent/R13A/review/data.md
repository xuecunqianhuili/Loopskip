## 下一轮数据清单

本次只核查来源、目录和元数据，未下载训练示范或整套 latent。

- GR1 依照官方 [download_robocasa_gr1.py](https://github.com/anhdao69/LoopedWAM/blob/51aac2536c4857275a66f0229ad02a1351a5c341/scripts/download_robocasa_gr1.py) 及 `src/loopedwam/data/robocasa_gr1.py` 的 GR1_FOLDERS。来源为 [NVIDIA GR00T X-Embodiment Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f)，24 个目录合计 42,023,804,165 字节，名义每任务 1,000 条。已查本地及共享目录未见该 24 目录副本。具体清单和各目录字节数见 `review/gr1_inventory.json`。后续按 episode、frame 读取 Parquet 和对应 ego_view 视频，按 GR1_SELECT 从 44 维选取 29 维，按实际 12 步前缀分左右臂、左右手、腰部估计误差。
- [yuanty/robotwin2.0-fastwam](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam) 在 `/home/shared/RoboSIM/RoboTwin/robotwin2.0` 有本地副本，缓存 revision `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547`。79,938,487,595 字节，27,500 份 Parquet、82,500 个视频，统计量 SHA 与本次 E 相符。明细见 `review/twin_inventory.json`。后续按 metadata 的 chunk、episode、帧索引仅读选定窗口并对齐三路视频。按 24 步前缀，把左臂六关节、左夹爪、右臂六关节、右夹爪分组。若后续构造 Router 标签，需按各组实际执行长度处理短尾，另行确定量纲与权重，不带入 LIBERO 常数。
