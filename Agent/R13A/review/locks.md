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
