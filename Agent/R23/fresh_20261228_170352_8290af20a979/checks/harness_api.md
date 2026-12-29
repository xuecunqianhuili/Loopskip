# R23 使用的 vla-evaluation-harness 接口

本记录归属 `R23_20261228_170352_8290af20a979`。证据和实际性能见同一个工作区的 `checks/harness.md`，本文件只说明实现。

## 上游与本地入口

用户指定的源码目录为 `/home/shared/RoboSIM/vla-evaluation-harness`。本地 `HEAD` 与 `origin/main` 都是 [allenai/vla-evaluation-harness a7d3f9d](https://github.com/allenai/vla-evaluation-harness/tree/a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8)，`git describe` 返回 `v0.8.0-3-ga7d3f9d`。核查时跟踪文件无改动。只使用该提交导出的源码，逐文件核对 Git blob，SHA-256 在 `plans/harness.json`。使用归档时由本轮提供通常由 hatch-vcs 生成的 `_version.py` 版本标识。归档中随框架附带的 `expert_seeds` 数据目录在导入前已移出并清除，未打开、筛选或采用其中的任何记录。共享目录保持只读。

该提交的 `benchmarks/robotwin/benchmark.py` 默认 `seed=0`、`instruction_type="seen"`、`use_bundled_expert_seeds=True`。其 `_instructions` 使用单独的 NumPy default_rng，和锁定的作者补丁不完全一致。相关上游改动包括 [随附局集](https://github.com/allenai/vla-evaluation-harness/commit/334f9c2)、[环境复用](https://github.com/allenai/vla-evaluation-harness/commit/7b6f438) 和 [渲染间隔](https://github.com/allenai/vla-evaluation-harness/commit/5be4f01)。因此 `src/hbridge.py` 只换用本轮的 `R23Benchmark(StepBenchmark)`，由 `src/sim.py` 构建作者环境和读取实际 unseen 指令。跨进程观测五项为头、左腕、右腕 RGB，原生关节向量与未套模板的实际指令。框架的 `set_image_format("raw")` 保留数组形状、字节及 dtype。

## 调用关系与计算口径

* `hbridge.serve` 调用 `vla_eval.serve_background(R23Server(...), host="127.0.0.1", port=0)`，由框架绑定本机随机空闲端口。子类继承 `PredictModelServer.on_observation` 的 B1 串行锁与单线程推理。模型服务不排动作队列，关闭连续推理。未使用框架默认的动作浮点转换，模型原包应原样抵达客户端。请求耗时的 `queue_ms` 从解码后到取得执行权，`predict_ms` 包含模型诊断存盘，两者均不可作为独立 B1 延迟。
* `hbridge.run` 对每个进程使用同一份固定次序的输入清单和框架 `Orchestrator(config,eval_id=...,shard_id=...,num_shards=...)`。每一行代表一个场景，`episodes_per_task=1`。打开录制后原生 `RecordingStore.seed_queue / claim / finish` 通过 SQLite 事务动态分发互斥局键。各分片独占自己的进程锁。复用相同 eval ID 时复核输入、分片数及源码摘要。框架对推理与环境异常也会写一行，必须查 `status` 和 `failure_reason`，禁止把 error 算成已完成局。
* `SyncEpisodeRunner` 的一个 turn 对应一次规划。基准适配器明确返回 `max_steps=None`，从而使用框架无固定上限的计数器。终止取自原任务的成功和步数上限。新观测只在执行下一包之前产生。作者 `deploy_policy.yml` 明确 `skip_get_obs_within_replan=true`。本轮不改仿真内部渲染与逐步成功判定。
* `recording-<eval_id>.sqlite` 中 `episode_results.steps` 是预测次数，实际控制数在 `metrics.steps` 和 `step_rows`。前者的 `eval_id` 附加 `-RoboTwinR23`。通过 `sid,eid` 联结这两张表，通过 `context.task_idx=work_queue.item` 联结领取分片号。`episodes/<eid>/` 下有环境事件、模型输入、动作包、逐步命令、客户端与服务端独立请求记录。仅 `status=success|fail`、成功或原生到上限、命令完整、服务与环境计数吻合的记录可算有效。
* 直接对照由 `hbridge_native.native` 调用作者原生 `deploy_policy.eval → RoboTwinPolicy.step`，使用其独立 deque 逐步执行。记录作者 packed_image 与原生 state 的摘要，并与同次模型调用的输入逐一核对。harness 客户端由 `_Episode.apply` 执行每包最多 24 个绝对 qpos 命令，每条调用后读取环境终止状态。两端只在完整执行 24 步且仍未终止时重新观测。每局独立新建 `_Episode`，服务端按框架记录的 eid 重建会话上下文。
