# R20 复查和接续

R20 只使用 RoboCasa-GR1 tabletop。工作目录为 `/home/jmguo/code/LooSkip/Agent/R20`。使用服务器现有的 loopskip 环境。下列命令均在本目录执行。日志中的 +08:00 是北京时间，数字时间戳以 Unix 秒计。环境变量和运行时缓存位置见 [env.sh](env.sh)。

## 只读核验

```bash
cd /home/jmguo/code/LooSkip/Agent/R20
source ./env.sh
./launch.sh status
./launch.sh audit
"$PY" -B src/review20.py
"$PY" -B src/gatecheck20.py
```

总体验收在正式汇总落盘后检查冻结模型、清单、分叉、模型校准、正式逐局与逐请求表和统计。原始表重新聚合需要数分钟。独立脚本 review20 从导出 CSV 复算 20,000 次任务内成对重抽及精确检验。只复查局部时，可选择以下命令。

```bash
./reproduce_commands.sh demo
./reproduce_commands.sh training
./reproduce_commands.sh simulation
./reproduce_commands.sh evaluation
"$PY" -B src/simcheck20.py
"$PY" -B src/simarchive20.py
"$PY" -B src/ledger20.py verify
```

## 断点接续与独占计时

```bash
./launch.sh
./reproduce_commands.sh status
./reproduce_commands.sh timing
```

两个启动入口共用 guardian 和 control 文件锁，识别已有进程的 PID 与进程出生时间。不要删除签名文件、分片或已提交结果。若是异签名，先检查输入和代码的来源。补测入口只接管同一批实验。总控按 GPU UUID 检查封版、工程复放、设备上下文、显存和负载。GPU 2 只用于合适的非仿真工作。受控计时同卡运行文本服务，按每路 20 次预热和 120 个配对输入测量，另有模块回放。独占条件破坏则放弃该次计时。计时成功后总控重写并复查 RETURN.md，最终生成 state/done.json。检查状态见 state/b1.json、state/report.json、checks/closed_loop.json 与 logs/latency_availability.jsonl。

## 训练与评测的可复现入口

以下为本次使用的阶段命令和依赖顺序，供追溯同一实验。常规续跑使用上方总控，以免在现有档案旁另起作业。前置模型、路由权重和示范统计均以本轮签名为准。训练网络见 src/router20.py，完整优化器、损失、折划分和实现摘要见 plans/router_recipe.json、plans/folds.json。R15 的单头训练未运行。

```bash
source ./env.sh
"$PY" -B src/common20.py
"$PY" -B src/demo.py freeze
"$PY" -B src/demo.py verify
"$PY" -B src/demo_audit.py
"$PY" -B src/demo_verify.py --all
"$PY" -B src/simroots20.py
"$PY" -B src/simcheck20.py
./launch.sh
```

总控在 GPU 上分派 text20、offline20 和 fleet20，详见 [事件记录](logs/events.jsonl) 和 [分片记录](logs/dispatch.jsonl)。实际执行时准备、抽样、打标和母轨迹生成有重叠。下列是总控调用的 CPU 阶段入口。只在对应上游数据已齐、没有同阶段作业时才可直接使用写入命令。静态检查与只读验证优先使用第一节。

```bash
"$PY" -B src/offline20.py merge train
"$PY" -B src/offline20.py merge dev
"$PY" -B src/router_fit.py propose
"$PY" -B src/router_fit.py final
# 锁定折外提案后，由 offline20 fill 仅补缺失标签
"$PY" -B src/offline20.py merge fill
"$PY" -B src/router_fit.py gate
"$PY" -B src/bundle20.py audit_demo
# 母轨迹、空干预、提案和固定对照全部提交后
"$PY" -B src/bundle20.py pack
"$PY" -B src/bundle20.py archives
"$PY" -B src/bundle20.py calibrate
"$PY" -B src/bundle20.py audit
"$PY" -B src/gatecheck20.py publish
# 正式模型在多卡上通过独立工程根冷启动复放后
"$PY" -B src/bundle20.py seal
# 同一份封版模型完成 24×50 个初态后
"$PY" -B src/pairs20.py publish
"$PY" -B src/review20.py
"$PY" -B src/audit20.py close
"$PY" -B src/report20.py publish
```

用文件的 SHA256 比对内容一致性。逐次控制前缀、原生奖励及物理轨迹在 collection 下。生产抽查、分叉前缀和正式局均遵循相同的 720 步时钟。复用标记见 collection/reuse123。工程样本单独放在 collection/engineering。
