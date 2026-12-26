# L30-V1 ｜ Gate 0 阻断报告

**98.50%（1,970/2,000）暂无法判定。本轮训练更新 0 次，正式评测 0 局。** 截至 2026-12-17 13:06:16 UTC，本会话未找到来源与完整性均可核验的 Wan2.1-T2V-1.3B 原生 30 块 DiT。按任务书在 Gate 0 停止。Dense-30 的基线、Loop-30 的净收益及等延迟比较均无实验结果。

|本轮配置或历史参考|Spatial /500|Object /500|Goal /500|Long /500|总成功 /2,000|成功率|
|---|---:|---:|---:|---:|---:|---:|
|E0a · M0 K=1 N=5|—|—|—|—|未运行|—|
|E0b_N7 · M0 K=1 N=7|—|—|—|—|未运行|—|
|E0b_N6 · M0 K=1 N=6|—|—|—|—|未运行|—|
|E1a · M1 K=1 N=5|—|—|—|—|未运行|—|
|E1b · M1 K=2 N=5|—|—|—|—|未运行|—|
|E1c · M1 K=2 N=4|—|—|—|—|未运行|—|
|历史 LoopedWAM-E K4 N2|490|495|489|448|1,922|96.10%|
|历史 R04 E1|486|495|490|452|1,923|96.15%|
|历史 R04 E3|488|494|486|445|1,913|95.65%|
|历史 R05 B|489|494|485|449|1,917|95.85%|
|历史 R05 C|483|499|491|454|1,927|96.35%|

“—”表示无观测。历史 LoopedWAM-E 取与 R04 相同的 K=4、N=2 参考。R05 C 含动态路由和跨块平移衔接，仅作历史参照。它距门槛 43 局，不能据此推断 L30 的缺口。

- **配对和 Long**　全部新组缺逐局结果，全量和 Long 的 W、L、共胜、共败、未匹配及 McNemar p 均不可估计。没有对空样本做检验。
- **训练与延迟**　M0、M1 均未进入 100 步试跑，无训练权重、峰值显存、ETA、batch=1 视觉/动作/总延迟或整轮吞吐。N=6 的测量条件尚未判断。
- **机制与止损**　δ₂、β₂ 分布、离线误差与丢层排序均未测。A（E1b−E1a 少于 8 局或 p>0.1）、B（E0b≥E1b）、C（E1a<E0a−10）均无法判定。D（距 1,970 局的差额）未知。
- **建议**　先核验完整权重和空闲卡，再复审 Gate 0。现有证据不足以决定是否推进 K=3、动态跳层或改动循环区及视觉配方。

## 阻断原因与可选恢复路径

工作区为 /home/jmguo/code/LooSkip，起始提交 90abcd412fb41598a4292b3224ef90a0bcf3a873。仓库的 third_git/LoopedWAM/src/loopedwam/models/donors.py 从 checkpoints/Wan2.1-T2V-1.3B 读取 config.json 和 diffusion_pytorch_model*.safetensors。调用原生加载器因找不到 config.json 退出。目录内有 VAE、UMT5 和分词器链接，完整 DiT 文件数为 0，无法填写实测 DiT SHA256。

检索了本账号工作区和缓存、共享模型区、两份本地备份文件清单。另有两个非模型共享数据子目录不可读，未访问他人私有目录。在 CPU 上读取 6 个候选模型的张量元数据。LoopedWAM、LoopedWAM-E 及 R04 最终档的两个专家都只有 12 个物理块。旧代码用 3+6×4+3 次执行产生 30 个视觉槽，无法恢复缺失的 18 组独立参数。共享 EasyWAM 和两份 FastWAM 各有 30 层，但视觉/动作宽为 3072/1024，原仓库要求 1536/512。未使用旧学生、随机替代或未验证文件。

另一个会话在核查期间开始向 Agent/L30_V1_ZScore/weights/ 传输文件。13:01:58 UTC 的只读快照显示临时文件为 487,546,880 / 5,676,070,424 字节。头部能列出块号 0–29，末层张量内容尚未到达。该会话保存的元数据指向 Wan-AI/Wan2.1-T2V-1.3B 修订 37ec512624d61f7aa208f7ea8140a131f93afc9a，其**预期** SHA256 为 96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f。本次未发起、干预或重启下载，未将预期值当作实测值。此报告不代表其他会话后续进展。

1. 优先复用另一个会话传输完成的文件，核实发布来源和修订，重新计算完整文件 SHA256，并比较原生全部键及形状。若该文件不可用，可提供另一份有明确来源的同版本完整本地目录和校验清单。
2. 仅在重新通过 Gate 0 后，按同层初始化 30 个独立视觉块和 30 个独立动作块，避免上游默认的 12 层筛选。共用首帧视觉 KV，动作只在索引 10–19 重入。上游张量路径支持视觉与动作联合注意力，K 在投影、归一化及 RoPE 后缓存，V 在投影后缓存。R04 的冻结预填与旧推理分档路径不可直接用于本轮。动作单损失下要排除最后视觉块中无梯度的输出路径。
3. 两次只读查询中，物理 GPU 0–6 都由已有训练进程占用，每卡约 41,100 MiB。未执行 CUDA/BF16 和渲染负载测试，也未使用 GPU 7。本次未启动持久训练、评测或监控。恢复时应重新核对 UUID、PCI、空闲状态、CUDA、BF16、EGL，固定全部通过的卡。按补充规范 5.0 先 M0 后 M1，DDP 分片、梯度累积、种子及全局 batch 128 一致，各 21,700 步，最终 EMA 同口径。先独立测速，再用全部空闲健康卡评测。

## 可直接复核的证据

- 数据位于 data/libero/lerobot_v30。四套件均为仅训练划分的 LeRobot v3.0，1,712 条轨迹、277,713 个有效时间点和 40 条指令。原始字段与 R04 的 windows.npz 一致。夹爪命令 0 和 1 分别出现 131,565 和 146,148 次。动作 0–5、状态 0–7 应走 Z-score，命令保留 2g−1 及还原后 sign(1−2g)。噪声和速度不做位置变换。训练用 xτ=(1−τ)a_z+τε、目标 ε−a_z，推理从 1 积至 0 后逆变换一次。
- easywam CPU 导入指向 /home/shared/RoboSIM/vla-evaluation-harness，提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8。复核 R05 每次规划以 CPU 种子 42 重建初噪声。适配器保持稳定 30 步、400/400/400/700 步限、H=32 和 E=10。新模型尚未做接口联调。
- 历史 LoopedWAM-E 来自 results/libero/baselines/loopedwam_e_ka4_n2 的 40 份任务 JSON 与汇总。R04 E1/E3 和 R05 B/C 各复核 40 份 SQLite、40 份任务 JSON 及汇总。R05 C 的 2,000 个初态编号、稳定后状态 SHA256、成败、步数均一致，Long 为 454/500。字段 initial_state_sha256 在稳定空动作之后计算，可供后续跨代配对。

## 交付范围

附属目录为 /home/jmguo/code/LooSkip/Agent/L30_V1_ZScore/。写入前未发现原有同名报告，无需备份。主报告与子目录副本按字节核对。本次审计快照另存于 evidence/，便于区分同目录中其他进程的后续写入。

|任务书项|本次状态|
|---|---|
|1 · RETURN.md|主报告及同内容副本|
|2 · summary_metrics.json|含阻断状态、已核历史数据和本轮空值|
|3 · audit_architecture.md|字段、权重、注意力、数据、R04 及 5.0 执行条件，区分源码结论与待测项|
|4 · code_diff.patch|仅本次会话新增的 Gate 0 审计和复核脚本，不含原有工作区改动、其他会话代码或权重|
|5 · stats_zscore.json、zscore_check.json|另一会话已写入统计文件，本次未验收或绑定，Gate 1 未运行|
|6 · train_metrics.csv|未训练|
|7 · latency_benchmark.json|未测速|
|8 · per_task_results.csv、per_episode_pairing.csv|无新评测或配对|
|9 · probes_loop_diagnostics.json|无训练后探针|
|10 · failure_analysis_long.md|无本轮 Long 失败样本|
|11 · reproduce_commands.sh|仅复现已执行的只读审计。未生成可开训或评测的命令|

审计明细见 evidence/verified.json、concurrent_transfer.json、host.txt、source_lock.txt 与 auxiliary_sha256.txt。可在项目根运行 `bash Agent/L30_V1_ZScore/reproduce_commands.sh audit`。若另一路径完整到位，可用 `bash Agent/L30_V1_ZScore/reproduce_commands.sh native "$PWD/Agent/L30_V1_ZScore/weights"` 只读检查。形状检查不替代来源验证。未通过门槛前不启动任何后续耗卡步骤。
