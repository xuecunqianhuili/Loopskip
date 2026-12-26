# R13B 终点部署与验收

训练调度器完成合并后自动进入本入口。两个加速组件和实测门禁均为必需条件，详见[加速接入与验证](../accel/README.md)。每次命令在独立 shell 中运行。运行目录由 `shared/env.sh` 切换至相应域。生产入口只使用固定 B1、槽 0、Kv=Ka=4、N=2、H=32、推理噪声 seed 42。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
(source shared/env.sh robotwin && "$PY" "$OUT/shared/eval/run.py" eval)
(source shared/env.sh robocasa_gr1 && "$PY" "$OUT/shared/eval/run.py" eval)
```

两域可由上层独立并行调度。相同命令按验签结果续评。`--services 4` 可限制最多四个独立服务并行，`--gpus 0,1,3,5` 可指定候选物理卡。每域有 16 个逻辑分片，按最多 8 张物理卡、每卡至多 2 个独立 B1 服务调度。跨域共享同一把物理卡锁。只在已有完整记录上复核和生成统计时使用下列命令。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
(source shared/env.sh robotwin && "$PY" "$OUT/shared/eval/run.py" verify)
(source shared/env.sh robocasa_gr1 && "$PY" "$OUT/shared/eval/run.py" verify)
```

原版 E 全量基线也要求加速验收通过，只能另行显式启动。以下命令仅保留用于后续授权。单独基线进度写入本域 `run/baseline.json`，保留 F 的进度文件。基线完成后 `verify --verify-baseline` 可独立核验，普通 `verify` 会将同协议基线与 F 重新配对。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
(source shared/env.sh robotwin && "$PY" "$OUT/shared/eval/run.py" baseline)
(source shared/env.sh robocasa_gr1 && "$PY" "$OUT/shared/eval/run.py" baseline)
```

## 权重与仿真

- F 入口要求本域 `checks/{G4,merge}.json` 均为 PASS，末步为 10850，`weights/F10850_merged.pt` 的实际 SHA256 等于合并回执，并且统计量与对应原版 E 的 SHA256 相同。模型按 R13A 官方 Policy 严格加载，T5 权重逐层同卡执行，使用官方提示词缓存。每次规划生成独立视觉缓存和固定初始噪声。
- `check_runtime.py` 在只读原仿真环境内复核 RoboTwin 提交、FastWAM patch、库与部署摘要，或 GR1 两个仓库、robosuite blob 树和版本锁。R13A 的 `worker.records`、`bridge`、`twin_sim`、`gr1_sim` 直接只读导入。每个服务在本域 `tmp/` 下建立私有工作树，RoboTwin 脚本、描述、配置单独复制，已验资产及仿真环境保持只读链接。仿真子进程单独重定向 HOME、缓存、临时目录、GR1 材质目录，并审计 Python 文件写入。
- `plans/eval/<签名>/` 固化模型、协议、源码哈希、任务、条件、官方序号、逻辑 worker 和槽。E、F 同协议共享只写一次的场景记录，原生筛选和指令抽取在查询策略前完成。恢复时 RoboTwin 重跑已提交前缀的原生筛选并对照场景，GR1 按原 reset 流推进。初态、指令、原始输入或实发命令不一致即停止。

## 门禁、续评及资源

- 首张卡对固定两个任务做真实 Step-0。只读帧插桩记录原版与部署 C 的预处理、视觉 K/V、时间表、每步速度、更新、完整反归一化动作与命令，逐位验证。每个任务独立冷启两遍，RoboTwin 覆盖 clean 和 randomized。第一局原子提交后测试进程退出 86，另起进程走实际验签跳过分支，核对文件 SHA 和不同 PID。工程局在 `checks/eval/<签名>/<UUID>/`，不进入正式统计。
- 新 UUID 必须各重跑两个 Step-0 和一遍对应完整冷启，对照主卡逐项一致后才能接管正式局。GR1 对每个规划点检查原生裁剪前 RGB 与后处理各阶段。在相同运行时下排除 R13A 的 `review/render_issue.json` 已记录的漂移设备。新漂移保存首处差异至 `checks/eval/<签名>/drift.json`，同签名禁止继续计分。首项诊断可按 `render`、`raw_sha256`、`plans`、`commands` 顺序定位渲染、观测、本体或策略。
- 当前服务、累计提交数、本次正式启动后的墙钟吞吐和 ETA 在本域 `run/eval.json`，完整日志在 `logs/eval/<签名>/`。共享 `shared/run/gpu<物理号>.lock`，避开 R14C 预留，任一域的 `run/training_wait` 触发退让。资源压力结束后自行恢复。SIGTERM 或本域 `run/stop`、`run/stop_eval` 触发安全退出 75。清除停机标记后原命令续接。漂移退出 65，其他异常退出 1，完整验签后退出 0。
- 主卡门禁通过后 `checks/eval_gate.json` 为 PASS，列出新通过的卡及延时摘要。若后续发现漂移，改为 UNSTABLE。正式局存放在 `results/<签名>/C/`，控制回执原子提交后才确认给模拟器。保留正常失败、步数上限与原生终止。完整提交才生成 `results/<签名>/report.json`，RoboTwin 共 10,000 局并按条件分开，GR1 共 1,200 局。

## 统计约定

同观测、同卡 B1 交替执行原版 E、合并 F 的官方入口和候选模型的加速入口，每个验收任务每个入口热身 20 次、计时 100 次。主卡对两个任务合计 200 对数据比较同权重 p50，加速入口必须更快才放行。首尾 CUDA 同步，含图像预处理、状态、文本缓存命中、VAE、视觉、动作、反归一化和原生前缀打包。独立插桩回放分别测文本缓存命中和重新编码，记录 14 个阶段并校验命令字节。各次原始时间、均值和分位数在 `checks/eval/<签名>/timing.json`。分段同步会引入额外开销，整轮闭环另含仿真与 IPC。

`per_condition` 包含每模式、每任务的总局数、成功数、成功率、全体与成功子集的平均整局秒数、累计规划秒数、规划次数和真实控制步数。整局计时从首个有效观测进入策略到原生终止，剔除模型加载、初始 reset 和候选筛选。报告按固定顺序检索 R13A 与本域签名合格的完整 C 基线，逐局键和原始场景摘要双向一致才配对。W 与 L 以 F 为准，净胜 W−L，双侧精确 McNemar 检验在不一致局上计算。95% 区间为每任务内部对整对结果重采样 20,000 次的成功率差百分位区间，固定 seed 42。无合格基线时保留绝对分数及 `missing_baseline=true`。

## 本地 CPU 工程检查

`tests/` 只做离线结构检查、缩宽模型合成数据验证与模拟进程调度。R13A 的真实 C 记录仅用于检验旧格式兼容性及漂移拦截。它们不构成任一域的新仿真、性能或计分证据。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
for domain in robotwin robocasa_gr1; do
  (
    source shared/env.sh "$domain"
    export CUDA_VISIBLE_DEVICES=""
    for check in evalcpu evalprobe native_schema schedulecpu; do
      "$PY" "$OUT/shared/eval/tests/$check.py"
    done
  )
done
```
