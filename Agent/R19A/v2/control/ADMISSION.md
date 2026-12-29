# GR1 共享显存准入

共同目录为项目根目录下的 `Agent/R19A/control/gpu_locks/`。A 的适配入口是 `Agent/R19A/v2/src/admission19.py`。对接依据是 2026-12-27 北京时间 15:19 起观察到的 `Agent/R19B/v2/src/share19.py` 和该目录下的 `B.json`。训练和编码始终由 B 调度。

## 锁与写入顺序

1. A 监督进程在拿到本方任务锁后进入 `with admission19.transaction():`。它对共同的 `admission.lock` 取非阻塞独占 flock。冲突抛出 `BlockingIOError`，让本次准入延后。B 私有的 `Agent/R19B/v2/control/admission.lock` 不参与此步骤。
2. 短锁内按 UUID 排序取设备锁，拿齐后重新收集物理编号、UUID、进程、空闲显存和在场作业。保留现有的共享检查和任务归属核验。A 正式 B1 计时必须独占、无其他作业及待发预约。
3. 短锁内记录即将启动的监督进程，并以当前全部在场记录调用 `publish(live, devices=完整设备快照)`。新记录没有 `worker_pid` 时仍按全额预算预约。调用方应在锁内重新读取在场清单，避免用旧清单覆盖别的进程的新预约。
4. 短锁只覆盖准入、预约和启动的必要步骤。A 设备锁用外层 `ExitStack` 管理，覆盖作业及其子进程整个寿命。不得将短锁文件描述符传给工作进程。启动失败或作业退出后应更新在场清单，再持短锁发布余额，最后一个任务退出时也发布空清单。
5. A 的总控在状态变化时更新心跳，正常间隔需小于 180 秒。发布只写 `A.json`，同目录临时文件落盘后原子替换并同步目录。B 独自写 `B.json`。两侧不删除锁文件。B 的当前实现也按短锁、UUID 共享锁的顺序启动，写入本方 `.active` 后释放这两种锁。

## 显存口径

`publish` 接受 `jobs19.running()` 的记录及一份已采集的设备快照。函数自身不调用 GPU。按监督进程和其后代归属每个显存上下文，同一 UUID 上同一 PID 只计一次，计算与图形重叠时取较大值。省略快照时采用每项记录的 `used_mib`，缺失按 0 计。投产宜传完整快照，防止重复预留已占用显存。

每项 A 预算取 `pairlease19.budget`、实测峰值和当前占用中的最大值。每项待增长量为预算减去当前占用，再按 UUID 求和。A 的 `pressure19.required` 已含 3000 MiB 余量，`pairlease19.budget` 扣掉这份余量，避免对既有作业重复计入。B 公开的共用余量是 2100 MiB。两侧按各自实际作业的峰值和当前使用量计算。

| 字段 | 用途 |
| --- | --- |
| `owner`、`domain`、`policy` | A 发布 `A`、`robocasa_gr1` 和 `memory_shared_v1` |
| `share_ready`、`peer_share_ready` | 本方支持共同协议，对方最近有效心跳表明支持共同协议 |
| `heartbeat`、`unix`、`expires` | 带时区时间、Unix 秒和过期时间，当前有效期 180 秒 |
| `jobs`、`active`、`launching` | 全部作业、已有工作 PID 的作业、尚待创建工作进程的作业 |
| `supervisor`、`birth`、`pid` | 监督 PID、监督进程启动 tick、工作 PID |
| `budget_mib`、`used_mib`、`extra_mib` | 作业预算、当前占用、待增长量 |
| `gpus[uuid]`、`uncommitted_mib[uuid]` | 卡级汇总与该卡待增长量，B 复核 A 的运行记录后同公开额度取较大值 |
| `exclusive` | A 的正式 B1 计时标志，实际排他由 UUID 写锁保证 |

## B 的待发预约

已有的 `sharing19.peer_headroom(dev)` 负责 B 的 `.active` 和新鲜 `STATUS.json` 中的 `allocation.launching`。在所有准入分支中另外计入一次 `admission19.pending_extra(dev)`。后者只处理 B 共同文件比原账本先发布的预约，按物理编号、UUID、监督 PID 核对，去掉已计项和已退出监督进程。对新增项复查监督命令、设备和参数，再使用原有 `sharing19._budget` 计算，兼容首版清单没有 `jobs` 以及新版逐项额外预留量。单卡同一监督进程最多计一次。

缺失或过期的 `B.json` 返回零新增量，继续逐项核验原有活跃作业。畸形记录、身份冲突或不明预算应使当次准入失败。B 的 `pressure`、`requests` 表达后续训练拓扑所需的空间，供总控在可靠边界调度。B 的 `uncommitted_mib` 包含在场和计划中的各项，不能再与两个准入函数的结果相加。

## CPU 合成测试

在 `Agent/R19A/v2/` 运行以下命令。测试使用独立临时目录、模拟监督进程与显存记录，覆盖短锁竞争、失败回滚、重复 PID、计时排他、旧协议和待发去重。不会打开共同目录中的生产锁。

```bash
CUDA_VISIBLE_DEVICES='' python3 -B src/test_admission19.py
```
