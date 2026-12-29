# RoboTwin 2.0 已暂停

北京时间 2026-12-27 15:14，在第 14,599 个有效更新后原子保存并读回通过。累计 1,868,672 个有效样本。训练、主辅 VAE、文本编码和数据解码均已退出。没有后台派发、重试或自动恢复。

- 完整在线断点为 `checkpoints/update_014599.pt`，包含 48 个 LoRA 因子、预测头、两组 AdamW 和 EMA、调度器、四份随机流、分层游标。独立 EMA 在 `checkpoints/ema_014599.pt`。
- 配方见 `config.json`、`plans/schedule.json` 和 `checks/contract.json`。完整验签和退出凭证见 `../control/robotwin.pause_verified.json`。暂停前的回执和滚动归档见 `pause_backup/`。
- 如用户将来明确要求恢复，须先由负责人将本域重新纳入当时的单一总控并解除暂停标记。恢复入口为在 v2 目录下使用 `bash reproduce_commands.sh start`，由该总控运行本域 `src/audit19.py repair`、恢复同一断点，并在正式更新前验证梯度、游标及 LR。下一有效更新为 14,600，不重新升温。当前入口仅运行 GR1。
