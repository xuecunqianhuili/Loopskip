# LooSkip R13A 零训练接入验收

| 基准 | 结论 | Step-0 | B1 冷启动 | 显式 full |
|---|---|---|---|---|
| RoboCasa-GR1 | **UNSTABLE** | 两任务四路通过 | 16 局完整。策略输入与实发命令一致，20/480 对原始图像存在差异 | 拦截 |
| RoboTwin 2.0 | **READY** | clean、randomized 四路通过 | 16 局完整。8 对逐规划与终止记录一致，真实中断恢复通过 | 后续可按路径单独启动 |

交付根目录为 `/home/jmguo/code/LooSkip/Agent/R13A`。两个最终签名共 32 局工程验收，只有 `checks/` 保存自检。两端都已启动真实仿真，四个指定文件的 SHA256 全部匹配。没有训练、没有启动 R12B 或正式矩阵，没有下载训练示范或整套 latent，`results/` 为空。没有基于自检计算成功率、选择路径或推算提速。此前 GR1 漂移定位诊断另存，不并入 32 局。

- 查看 [GR1 原始图像门禁](checks/gr1/e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4/render_gate.json)、[GR1 自检摘要](review/gr1_engineering_e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4.json)、[RoboTwin 门禁](checks/twin/407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af/gate.json)、[RoboTwin 自检摘要](review/twin_engineering_407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af.json) 与 [最终核验日志](logs/final_verify.log)。
- `verify gr1` 应在原图哈希检查处退出 1，`verify twin` 应返回 0。当前 `plans/authorized.json` 只授权 RoboTwin 自检，`resume` 不会启动正式评测。正式入口、限制和下一轮数据清单见文末。
- 已生成 `plans/gr1-B1-ddd9f25a17888bbd.json` 与 `plans/twin-B1-1c04998686bf81d9.json`。固定八卡每路径分片分别为 8×150 局及 4×1,300 加 4×1,200 局。自检之外的具体有效场景、初态与指令要在首次获授权正式执行时逐局绑定。本轮未跑全量，因此没有实测八卡整轮耗时或全部任务的闭环稳定性证据。
