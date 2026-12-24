# R09 运行与恢复

同一台服务器，在 `/home/jmguo/code/LooSkip/Agent/R09` 执行。环境变量由 `env.sh` 限定到本目录，CPU 命令默认隐藏 CUDA。正式控制器按 UUID 重新授权，按用户追加指令固定八卡共享，沿用 R08 的显存保护。B1 单请求延迟单独等待独占卡。当前资源快照与进程映射见 STATUS.json、logs/admission.jsonl 和 plans/shared.json。

## 检查与重启

```bash
cd /home/jmguo/code/LooSkip/Agent/R09
bash reproduce_commands.sh inspect
bash reproduce_commands.sh audit
```

若独立守护进程已结束，在原目录执行以下命令。守护进程持有 run.lock，控制器和执行作业持有 runtime/execution.lock，重复启动不会拉起新的训练。

```bash
nohup bash reproduce_commands.sh resume </dev/null >>logs/launch.log 2>&1 &
```

守护进程仍存活且控制器因故障退出时，先读 logs/stage.json 和对应日志，修复原因并保留原始记录。只在训练签名仍一致时执行 `bash reproduce_commands.sh rearm`。启动前核实 plans/manifest.json、训练脚本和上游源码、两组 init、采样计划、B0 和 Min-Max 散列。训练进度只从最新有发布标记的完整 step_*.pt 恢复。正式波次从已提交的四槽记录继续。禁止删除正常失败重跑。最后执行 `bash reproduce_commands.sh verify` 复核断点、训练记录、权重和逐局统计。

## 准备阶段的实际调用

仓库核验使用 git rev-parse HEAD 和 git --git-dir=/home/shared/RoboSIM/vla-evaluation-harness/.git rev-parse HEAD。另用 nvidia-smi、lslocks、ps、df、free、lscpu 和 /proc/pressure 检查设备、预约与系统负载。训练相关脚本使用 loopskip，在线部署使用 easywam。下面列出准备阶段的主要调用，含可整合复现独立检查的命令。原始抽查和迭代排错结果见 logs、checks 和 review。调用过的轻量级测试不作为 GPU 门禁通过凭据。

```bash
source env.sh
"$EASY" src/devices.py map
"$TRAIN" src/asset09.py
"$TRAIN" src/history09.py
"$TRAIN" src/future09.py prepare
"$TRAIN" review/recount_targets.py
"$TRAIN" src/policy09.py
"$TRAIN" src/sampling09.py
"$TRAIN" src/deploy09.py inputs
"$TRAIN" src/smoke09.py
"$TRAIN" src/test_cpu09.py
"$TRAIN" src/test_cpu09.py --reuse-reference
"$TRAIN" review/test_merge_cpu09.py
"$TRAIN" review/test_gloo_cpu09.py
"$TRAIN" src/test_stats09.py
(
  unset CUBLAS_WORKSPACE_CONFIG
  "$EASY" review/native_load09.py
  "$EASY" src/test_eval09.py
  "$EASY" review/eval_faults09.py
  "$EASY" review/eval_cpu_resident.py
  "$EASY" review/test_step0_cpu09.py
)
"$TRAIN" src/lock09.py
"$TRAIN" src/activate09.py
```

`fresh` 只用于在原路径恢复成干净的源文件目录后重新准备。已有实验应走上面的恢复入口。训练与评测的每次调度将记录于 logs/commands.jsonl，耗时和退出码将记录于 logs/execution.jsonl。各卡实际子进程另见 logs/eval。控制器调用顺序在 src/control09.py 中固定，独立 DDP 端口和 NCCL 端口在各次启动时分配。

## 共享执行补充调用

共享授权下，先执行单卡 B16 容量测量、原始模型逐步对齐和隔离复核，均不更新参数。正式标定由控制器在固定八卡上完成。G0 已有可复用的 GPU 证据时控制器会核验其签名。提前执行的 B0_42 自检波按固定八卡清单原位提交，待全部 8 个预选波次在两个进程中均完成才统一比较。自检与正式计分目录分开。

```bash
source env.sh
"$TRAIN" review/benchmark_b16.py
"$TRAIN" review/check_shared_gpu09.py
(
  unset CUBLAS_WORKSPACE_CONFIG
  "$EASY" src/eval09.py plan --gpus 0,1,2,3,4,5,6,7
  setsid --wait "$EASY" review/early_repeat09.py
)
```

开启梯度检查点后，重跑 GPU 对齐与 CPU 数值检查，另执行以下非更新验证。双卡 NCCL 验证使用两个 16 样本局部批次，也实测了一个无有效窗口的 rank。未以此标定 λ。

```bash
source env.sh
"$TRAIN" review/recompute09.py
"$TRAIN" review/ddp_alloc09.py
```
