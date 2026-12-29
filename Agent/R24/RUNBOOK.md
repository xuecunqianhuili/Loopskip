# R24 · 固定路径 GR1 操作手册

本轮工作区为 /home/jmguo/code/LooSkip/Agent/R24。只管理本目录和共享增量租约接口签发的 R24 记录。保持私有目录权限。工程根和正式根分开存放。

## 启动、状态与同签名恢复

```bash
cd /home/jmguo/code/LooSkip/Agent/R24
./launch.sh start
./launch.sh status
tail -n 3 logs/control.log
tmux -S "$PWD/run/tmux.sock" list-panes -a
./launch.sh resume
```

start 与 resume 进入同一入口。运行中返回当前状态，关闭后不会再派局。守护进程只在进程身份检查和独占锁确认总控已退出后尝试恢复。控制进程每轮重新读取活动派单。旧进程退出时保留服务，接管不重发已提交键。受控热接管用 `source env.sh && "$PY" -B src/handoff24.py`，无需给任何计算工作进程发信号。异签名实验必须另建工作区和租约命名空间。不得清除终局或修改已锁定计划来启动新任务。

plans/protocol.json 的 SHA256 为 09d556accd4647c7fe75f64a0f587dc9d1bd0ea989995ef27dd3b20636ed55db。plan24.py 固定协议和 16 个任务分片。checks/runtime.json 记录已装载依赖、版本和有效环境。预检按 host24、stage24、control24 顺序持有 state/control.lock，前两阶段已完成。checks/render、checks/native.json、checks/engineering、checks/proofs、checks/admissions、checks/ready.json 记录准入。已完成工程预检的同签名恢复只需上方入口，不能重做正式终局。

## 原始记录

- R19A 的 P、B 只读。results/history.jsonl 指向历史原件，checks/history.json 给出对应验签和原始奖励复算。
- 原生 reset 的任务序列和环境 seed 0 来自正式布局。分片由 native_harness 从锁定的 vla-evaluation-harness 读取静态分片函数。每个仿真进程通过 socketpair 请求独立的 PredictModelServer 单例上下文。每次请求的文本均通过私有 Unix socket 重新在 GPU 编码。服务无 TCP 监听端口。模型驻留并按 B1 串行发起动作图，仿真与文本可以并行。
- 以 S/000-000 为例，先读 results/rows/S/000-000.json 的 data 字段。attempt 在 control/attempts 对应派单、在 state/child 对应仿真进程。token 关联 checks/admissions 和 checks/proofs。plans 逐次列出独立请求、T5 票据、CUDA 图、原槽、处理后输入与控制哈希。sim_trace 对应 results/traces 下同名 JSON，其 controls 的 reward_hex 为原奖励。正式首正奖励步为 1 起，失败留空。checks/branches 的 t 和首正奖励步沿用旧分叉的 0 起编号。
- tmp 下按派单持久保存原生 trace、header 及请求日志。先写动作请求和预期命令，再交给环境执行。原生仿真先落终局，随后核验实际命令与累计奖励，最后签署行文件。写入以同目录原子发布和排他创建保证唯一性。进程丢失时从已落的 trace 优先恢复，残缺的基础设施尝试保留并按原键续派。协议不一致会隔离该路径和任务，须先核查 logs/issues.jsonl、state/issues 及对应的原件。任何真实终止差异都不能当作基础设施中断或按成败重跑。
- 每轮复读 UUID 锁、NVML 实存以及其他有效增量。预留减去已兑现部分，另扣未覆盖波动和一份 1,536 MiB 卡级安全量。状态见 state/cards.json、state/jobs.json、state/egl.json。服务、调度、实际提交、接管分别见 logs/jobs.jsonl、dispatch.jsonl、commits.jsonl、recovery.jsonl。进度见 logs/samples.jsonl、logs/inspections.jsonl 和 control/reports。正式首局、扩容及每 20 分钟留档，20 分钟速率只数通过校验的新键。GPU 2 仅作文本推理。
- 落盘后发布用本轮 verify.sh。原始结果不随重新统计改变。checks/dispatch_closed.json 记录结束后的服务与租约状态。

## 只读复算

```bash
cd /home/jmguo/code/LooSkip/Agent/R24
source env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY" -B src/branch24.py --verify
"$PY" -B src/history24.py --workers 4
"$PY" -B src/audit24.py --workers 4 --complete
"$PY" -B src/checkgraphs24.py --complete
"$PY" -B src/stats24.py
"$PY" -B src/report24.py --verify
```

全量核验也可执行 `./verify.sh`。运行中移除 --complete 可验证已有配对快照及当前已提交的图。audit24 默认比对已发布的 1,200 行快照，只用 --write 才更新配对表和复算证书。stats24 同样仅 --write 才发布统计表。独立校验从历史签名、局记录、逐控制步奖励、真实请求和执行图重建，分叉材料不参与正式配对。
