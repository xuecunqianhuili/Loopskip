# R13B 固定单请求推理与分片

本目录按共享 `vla-evaluation-harness` 提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8` 验签。使用 R13B 的共享 Python 3.10.22，导入前按既有流程加载 `shared/env.sh`。原生环境、场景种子、指令、时限和控制器均由现有评测入口管理。

## 用法

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("/home/jmguo/code/LooSkip/Agent/R13B/shared/accel/harness")))
from native_harness import NativeB1, provenance, shard

service = NativeB1(endpoint.predict)
owned = shard(range(num_cells), 8, shard_id)
signature = provenance()["signature"]
episode = service.session(session_id, episode_id)
command, meta = episode.predict("C", obs, text)
```

也可以直接传 `service.predict("C", obs, text, timed=False, session_id=sid, episode_id=eid)`。每次调用的 `obs` 字典和 `text` 字符串按原对象传递，`(command, meta)` 同样按原对象返回。调用方在每个 episode 开头为每个环境创建独立句柄。每次调用只产生一次预测，成功返回后该会话步计数加一。异常直接传回调用者。一个服务实例中的多环境请求由一把锁串行进入同一个预测函数。独立工作进程各自创建服务实例。

- `model_servers/predict.py:185–202` 的同步 `PredictModelServer.predict` 通过单元素委托进入本地回调。没有后台收集、排队等待、跨请求视觉缓存或分块动作缓冲。不会进入 WebSocket 路径、异步执行器或会改写 dtype 的通用序列化。环境获得完整 GR1 分组字典或 RoboTwin 关节数组。会话上下文继承自上游 `SessionContext`。
- `orchestrator.py` 的 `_shard_work_items` 与 `_SHARD_SHUFFLE_SEED` 通过源码和 AST 双重核验后原样执行。共享 Python 缺少完整编排器依赖 Pydantic，因此仅编译分片定义，保留 Apache 2.0 许可。先通过同一函数取一次固定置换并作逆排列，随后使用该函数切片分派并断言原序号 `i % num_shards == shard_id`。输入应始终是完整的规范任务及条件清单，分片后再跳过已提交的项。仿真种子流、试次顺序和局内时序由原生入口保持。
- `harness.lock.json` 记录共享仓库和源码 SHA256，含生成的版本文件。启动时核对文件、提交、依赖 wheel 和导入路径。`make_lock.py` 会核对受版本控制的文件与提交对象逐字节一致，并校验本地锁。AnyIO 4.10.0 与 sniffio 1.3.1 使用当前目录下两个原始纯 Python wheel，保留各自许可，无需安装到共享环境。`provenance()` 另含本地接口源码 SHA256、依赖版本及稳定签名。

## 验收

在 `Agent/R13B` 下运行。

```bash
bash shared/accel/harness/test.sh
```

五项 CPU 测试覆盖两个基准的真实输入、B1 独立会话与异常、无网络、命令及元数据原对象透传、固定八路分片和跨进程签名。GR1 使用官方示范第 0 局第 0 帧与 R13A 实测控制切片，RoboTwin 使用 R13A 留存的 clean 场景原始请求。测试采用缩小的未训练 LoopedWAM-E、CPU 图像和文本替身、原生 C 调度、原始归一化统计及控制器打包代码。日志在 `logs/native_cpu.log`，部署签名在 `checks/provenance.json`。这些结果只证明接口兼容，未测试真实 GPU 权重的速度或任务成绩。

`tests/dispatch_cost.py` 在 CPU 上单独测量返回固定值的 Python 回调，预热后交错运行 11 个块，每块 10,000 次。原始结果在 `checks/dispatch_cost.json`，独立会话每批平均单次调用耗时的中位数约 2.23 微秒，按键寻址会话约 2.64 微秒。此测量只包含 Python 调度，未包含模型推理与仿真。
