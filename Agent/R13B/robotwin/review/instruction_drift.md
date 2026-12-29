# RoboTwin 终点 F 训练量与指令漂移

训练日志与部署模型已经交叉复核。共 10,850 个有效更新，每步 128 个主窗口。27,500 条训练示范合计 6,075,103 个起点。本轮抽到 1,388,800 个不同起点，即 0.2286051776 个等效 epoch。每条示范至少抽到一次，有 1,238,230 个样本具备同轨的未来监督。分母含仍有动作监督但不足以构造未来图像的尾部。详细记录见 [复核结果](../checks/coverage_10850_audit.json)。训练步数指官方 E 之后的 LoRA 后训练。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
source shared/env.sh robotwin
"$PY" "$D/checks/verify_coverage.py"
```

北京时间 2026-12-26 20:20:22，[原监督器](../run/eval.json) 检出首处差异，状态 UNSTABLE。停机时已有 283 份正式逐局记录，尚无完整分数。该事件与 GR1 的 EGL 渲染无关。检查保留了 [漂移证据](../checks/eval/e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422/drift.json)，没有修改已绑定场景或重启同签名计分。

显存退让后，同一物理卡恢复 adjust_bottle 的 clean 条件，通过前 4 个有效场景的校验。第 5 个场景 000-004 的种子仍为 4300007，初始物理指纹仍为 af25fb5f278cea61e52318d89d0012270a8f0bf11331f1e354813a07281f9686。两次生成的 unseen 指令不同。

- [原始日志](../logs/eval/e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422/gpu3-full-0-None-1798283975186479826.log) 记录 “Pick up the bottle with red screw cap using the correct arm”
- [续评日志](../logs/eval/e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422/gpu3-full-0-None-1798287319453087284.log) 记录 “Use the right arm to grab the bottle with red screw cap head-up.”

R13A/src/twin_sim.py 第 99 行在任务开始一次性设置 Python 随机种子，第 112 至 119 行重建已提交的场景时会跳过已执行动作，第 163 至 170 行拒绝不一致的指令。官方 description/utils/generate_episode_instructions.py 第 25、73、114 和 118 行使用 Python 全局随机流。现存记录没有保留各场景生成前后的 Python 随机状态，具体随机消耗差异仍未证实。单局完全提交后的跳过检查未覆盖这类非空前缀的接续。后续修复需要在新环境中同时记录完整运行和中断重建的候选、拒绝、初态与随机流，逐条复核原生指令和完整场景，不可禁用验签或直接替换指令。
