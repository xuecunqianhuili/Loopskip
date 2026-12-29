# R23 启动、同轮恢复与复算

仅适用于本工作区及下列 run_id。执行前核对 STATUS、日志和本轮 tmux，不重启活动进程或重跑已完成的正常终局。工程和训练的首次命令只用于说明来源。logs/commands.jsonl、logs/stages.jsonl 按 id 记录实际命令、PID、UUID、阶段签名、返回码与日志。显存、占用与退让证据在 logs/gpu.log、logs/telemetry.jsonl、logs/admission.jsonl、router/control 下的 events.jsonl 及建场保护日志。工作区 bin/env、bin/active、env 内 .pth 确定导入路径。逐局 modules.json、sim_modules.json 和服务加载记录给出模块绝对路径。

```bash
export WORK=/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979
export RUN_ID=R23_20261228_170352_8290af20a979
cd "$WORK"
source bin/active
common=(--work "$WORK" --run-id "$RUN_ID")
tmux -L "$RUN_ID" list-windows -t r23
cat STATUS.json
sha256sum -c plans/policy.sha256
sha256sum -c plans/wan.sha256
```

初次空工作区的工程命令为 `bash bin/control "$WORK" "$RUN_ID"`。仅工程未结束且锁已释放时可用 `bash bin/resume "$WORK" "$RUN_ID"`，会核验 runtime/state.json 的来源和输出摘要。两组工程已经完成，后续阶段各自显式恢复。首次本机握手失效与修复已保留在 logs/commands.jsonl 和 logs/repairs.jsonl。

## 恢复监控

监控约 12 秒更新 STATUS、RETURN 和 logs/progress.jsonl，每 19 分钟写一次 logs/intervals.jsonl。下列命令仅在对应守护进程消失时执行，不派发评测。

```bash
tmux -L "$RUN_ID" has-session -t r23 2>/dev/null ||
  tmux -f /dev/null -L "$RUN_ID" new-session -d -s r23 -n monitor "bash $WORK/bin/watch $WORK $RUN_ID"
tmux -L "$RUN_ID" new-window -dn telemetry "cd $WORK && source bin/active && python -u bin/telemetry.py >>logs/telemetry_v2.log 2>&1"
tmux -L "$RUN_ID" new-window -dn pulse "cd $WORK && source bin/active && python -u bin/pulse.py $WORK $RUN_ID >>logs/pulse_v2.log 2>&1"
```

## 工程重算

```bash
CUDA_VISIBLE_DEVICES= python - <<'PY'
import json,subprocess,sys
s=json.load(open('STATUS.json'))
for name in ('clean','randomized'):
    n,h=(s['results'][mode+'_'+name][0]+'/result.json' for mode in ('native','harness'))
    subprocess.run([sys.executable,'checks/recheck.py','--native',n,'--harness',h,'--out','checks/recomputed_'+name+'.json'],check=True)
PY
CUDA_VISIBLE_DEVICES= python checks/throughput.py --single "${RUN_ID}_eng_single" --parallel "${RUN_ID}_eng_parallel" --pair "$WORK/checks/clean_pair.json" --pair "$WORK/checks/randomized_pair.json"
```

## 示范、训练与仿真筛种

src/demos.py、src/demo_expand.py 读取原始示范。先用 raw/pilot.jsonl 中四条轨迹审核时间顺序、动作、归一化、尾窗和一次更新，再扩展到 raw/expanded.jsonl，核验每条 HDF5 和指令成员。raw/expanded.parts/plan.json 记录输入。训练可从本轮逐轨迹签名或优化器断点恢复。下列两阶段依次执行，先核对 Fixed42 再启动 budget_labels。参数详见 checks/policy_router.md。

```bash
training=("${common[@]}" --manifest "$WORK/raw/expanded.jsonl")
gpus=(GPU-e846c8a6-3b0e-d274-498f-784b1717edce GPU-07690882-4a11-05d3-1d37-985ed2ea27a8 GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2 GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a)
bash bin/train_phase "$WORK" "$RUN_ID" labels --manifest "$WORK/raw/expanded.jsonl" --gpu-uuids "${gpus[@]}"
bash bin/train_phase "$WORK" "$RUN_ID" budget_labels --manifest "$WORK/raw/expanded.jsonl" --gpu-uuids "${gpus[@]}"
```

各场景按 plans/protocol.json 的任务序和设置序固定候选。训练起点 33000000，校准 43000000，开发 53000000，单元间隔 10000。按原生规则检查专家与重新建场，拒绝后递增候选，基础设施异常只恢复原键。各分片的 state.json 包含候选顺序和尝试摘要。下例中 GPU_UUID 为当前可用渲染卡，I 限于 0 至 3。首次启动省略 --resume，全部分片完成才合并。训练与校准的实际命令在 logs/stages.jsonl 的 scene_training_0 和 scene_calibration_0。

```bash
dev=("${common[@]}" --split dev --tasks all --settings clean randomized --per-cell 2 --num-shards 4)
nice -n 12 bash bin/submit "$WORK" "$RUN_ID" --tag "scene_dev_$I" --gpu "$GPU_UUID" --role scene -- python src/scenes.py "${dev[@]}" --shard-id "$I" --resume
bash bin/submit "$WORK" "$RUN_ID" --tag scene_dev_seal --gpu cpu --role scene -- python src/scenes.py "${dev[@]}" --merge
sha256sum -c scenes/dev/manifest.sha256
```

分叉先运行母轨迹，再独立核对相同状态、前 24 步控制、RNG 和下一次观测。只有通过诊断才在第 2 次规划改变一次预算，各支随后恢复 Fixed42 直到终局。签名文件为 runtime/replay_pilot01.ready.launch.json。首次命令如下。基础设施异常使用新尝试名，在同一清单与相同固定权重下重试，保留旧错误，不能覆盖终局或重复计数。

```bash
python -u bin/branch.py "$WORK" "$RUN_ID" --name pilot01 --manifest "$WORK/scenes/training/manifest.json" --allowed GPU-cc79857a-b9e4-9e4b-35ea-0dede4482b7c GPU-b52291c1-4c9f-6409-5d80-880108141b1e
```

## 预算拟合、校准、封存和开发评测

bin/post.py 仅接受具体阶段与签名输入。prepare 读取本轮完整分叉报告及经验证监督，运行预算头训练与整局校准，索引每次真实请求，重估单个全局价格。新进程验证参数和动作后写入 runtime/final_seal.json。dev 只读取此签名和封存的 dev/manifest.json，先 Fixed42 后 Adaptive。恢复原命令时追加 --resume，环境数与副本数不变，允许重新挑选有余量的卡。bin/deploy.py 逐项校验工作区、权重、清单和数据库。src/hbridge_recovery.py 在独占锁下协调终局与框架队列，原键保留错误和重试。每个阶段的实际参数以 runtime/post_prepare.json、runtime/post_dev.json 和各组 spec.json 为准。

```bash
python -u bin/post.py "$WORK" "$RUN_ID" prepare --shards "$CAL_SHARDS" --replicas "$CAL_REPLICAS" --replay "${REPLAY_IDS[@]}"
python -u bin/post.py "$WORK" "$RUN_ID" dev --shards "$N" --replicas "$M"
CUDA_VISIBLE_DEVICES= python checks/paired.py --manifest "$WORK/scenes/dev/manifest.json" --fixed "${RUN_ID}_dev_Fixed42" --adaptive "${RUN_ID}_dev_Adaptive" --signature "$WORK/router/frozen/verified.json" --out "$WORK/checks/dev200_recomputed.json" "${B1_ARGS[@]}"
```

B1_ARGS 为空数组，或由 --b1 和合格的同卡交错测量文件组成。加 --partial 时只看已提交覆盖数。实际调用按原槽累计，服务时间、仿真吞吐和独立策略延迟分别处理。本轮开发确认不对任务、设置或成功状态做选择。

## 正式评测配置，仅供以后另行派发

本轮没有执行下列命令。plans/formal.json 固定作者种子 42，对每个任务和设置从 4300000 开始，按原生筛选接受 100 局。bin/formal.py 仅支持额外显式授权。未来单独执行时，准备阶段对每个分片 I 分别指定空闲渲染卡。合并后指定单个冻结策略、N 个环境和不超过 N 个常驻服务。正式评测独立使用 formal 清单、eval ID、队列和录制目录。

```bash
formal=("${common[@]}" --num-shards "$N" --authorize-official)
CUDA_VISIBLE_DEVICES="$GPU_UUID" python bin/formal.py "${formal[@]}" --mode prepare --shard-id "$I"
CUDA_VISIBLE_DEVICES= python bin/formal.py "${formal[@]}" --mode merge
python bin/formal.py "${formal[@]}" --mode run --policy "$POLICY" --env-uuids "${ENV_UUIDS[@]}" --server-uuids "${SERVICE_UUIDS[@]}"
```

## 同轮恢复记录

首次标注高压退让与 pmon 超时的控制器副本在 checks/policy_control_5831740528.py.txt、checks/policy_control_e8c6d5deda.py.txt。标签签名、模型与样本未变。控制器只复核同一 manifest 对应的逐轨迹封存结果。第二次在 205 条轨迹、1896 窗后恢复。logs/branch_pilot01.log 的首个 KeyboardInterrupt 来自等待 Fixed42 时重载了 GPU 采样超时处理，当时没有分叉进程或训练策略输出。

Dev 候选 dev.lift_pot.randomized.53210000 在官方专家 play_once 中抛出空姿态断言，第一次保守归为基础设施异常并停止分片。依作者脚本的专家异常处置规则，新建仅识别特定抓取几何失败的签名入口。同键重放返回 expert planning failed；同一拒绝结果，具体失败路径不同。随后候选 53210002 复现空姿态，留存堆栈并拒绝。此处只处理专家预筛，不涉及策略得分。logs/stages.jsonl 中 scene_dev_1_r1 为恢复实录。再次中断时 --replay-key 只填当前分片未完成的原键。

```bash
nice -n 12 bash bin/submit "$WORK" "$RUN_ID" --tag "scene_dev_${I}_retry" --gpu "$GPU_UUID" --role scene -- python src/scenes_expert.py --classifier-sha256 f99df9fa0f136bc83954c4626b1fc9cbddde5be41da43d3b69320087c05b6854 --replay-key "$PENDING_KEY" "${dev[@]}" --shard-id "$I" --resume
```

Fixed42 出现之前根据当时的显存预留将重放设备从 0/1 改为 5/1，实际工作命令的 --allowed 为 `GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2 GPU-b52291c1-4c9f-6409-5d80-880108141b1e`。签名和设备记录见 runtime/replay_pilot01.ready.launch.json。启动监听时的两次中断均在任何重放请求之前。budget_labels 保留分叉卡，设备表依次调整为 2、3、0、6，重启使用 router/control/budget_labels/status.json 里的 assignment。

封存初态用于评分时，src/confirmed.py 在第一次模型请求前检查指令、步数上限、场景、相机、本体和三张首帧。若不匹配，在对应录制目录保留 initial_mismatch.json 和 .npz。该键不能发模型请求，按原键记录与恢复。工程阶段 bin/group.py 的原件见 checks/group_engineering.py.txt。

## 本轮实际续跑命令

所有指令使用页首 WORK 与 RUN_ID。先查看 tmux 和 STATUS，只在阶段已停止后重启。训练阶段使用同轮的 500 个演示成员和 5 条独立仿真母轨迹。后 4 条由 plans/additional_training.json 在首条分叉得到 0 个不同成败后预先固定。常驻训练环境启动时首次在记录 reset_begin 时遇到 TypeError，首个尝试没有进行物理动作，单独的 src/warm_logging.py 将尝试 PID 与记录 PID 分开，原签名和进程检查点不变，保留 interrupted 行。实际恢复入口为下列 continue_warm，已跑完的阶段不用执行。

```bash
# 追加训练场景的原始启动行。发生中断时追加 --resume，GPU 可按余量重选
bash bin/extra_scenes "$WORK" "$RUN_ID" GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2
bash bin/continue_warm "$WORK" "$RUN_ID"
# 读取本轮显式训练清单，在追加的分叉证据齐备时衔接预算训练、校准和封存
python -u bin/after_forks.py "$WORK" "$RUN_ID"
# 校准和封版中断时使用以下恢复行。prepare 已通过，实际运行 3 分片、1 个服务、B1
bash bin/resume_post "$WORK" "$RUN_ID" prepare
# 首次 Dev 命令会等待本轮封存清单，先对 200 行原件逐字段复核，再按实时资源配置分片
tmux -L "$RUN_ID" new-window -dn dev "cd $WORK && source bin/active && python -u bin/dispatch_dev.py $WORK $RUN_ID >>logs/dev.log 2>&1"
# 只有 Dev 发生中断时执行。这一步校验 runtime/post_dev.json，再按原组规格恢复
bash bin/resume_post "$WORK" "$RUN_ID" dev
```

按训练原件、校准原件和评测原件分别独立复算。配对脚本在完整通过 200 对审核后才输出成功率和检验。下列 B1 首次尝试由 checks/policy_b1_seal.json 绑定签名，状态为 B1_PENDING。独立计时若有新的有效尝试，则最终回执中的命令指向该有效尝试。

```bash
CUDA_VISIBLE_DEVICES= python checks/forks.py "$WORK" "$RUN_ID" "$WORK/router/branches.jsonl" "$WORK/checks/recomputed_forks.json"
CUDA_VISIBLE_DEVICES= python checks/cal_audit.py "$WORK" "$RUN_ID" "$WORK/checks/recomputed_cal20.json"
CUDA_VISIBLE_DEVICES= python checks/paired.py --manifest "$WORK/scenes/dev/manifest.json" --fixed "${RUN_ID}_dev_Fixed42" --adaptive "${RUN_ID}_dev_Adaptive" --signature "$WORK/router/frozen/verified.json" --out "$WORK/checks/dev200_recomputed.json" --b1 "$WORK/checks/b1_attempt01.json"
```

开发清单预筛的扩展异常记录也见 logs/stages.jsonl。原生任务 put_bottles_dustbin 在 plan_success=False 后取空动作列表，以及 click_alarmclock 对不存在的抓取姿态切片，分别保留原键首错和复测证据。src/scenes_expert2.py 和 src/scenes_expert3.py 只识别明确的官方专家栈与无可行抓取结果；未改变环境、指令抽样、步数、目标清单或评价。正式确认阶段仍由原作者环境重新检查专家。

开发调度按监测到的单环境最大显存采样 9854 MiB、校准 8830 MiB、服务 4334 MiB 留余量。开发阶段渲染卡启动条件提高到余量 11776 MiB，服务卡至少 7900 MiB，同时检查其他进程预留、带宽、温度和 CPU 压力，其他作业优先。较早的调度脚本留在 checks/admission_calibration.py.txt。封存的策略、仿真和模型服务逻辑保持不变。

## 当前开发续跑入口和原键保护

首次开发组在 19:32 左右因其他进程预留增加而退让。已入库 12 个终局，核对没有孤立终局后恢复，5 个中断的 claim 按原分片优先领取。之后仅调度层改用 bin/pool.py。该调度器沿用签名组的 5 个逻辑分片、2 个副本、B1 和同一评测 ID。各环境在实时资源允许时依次入场。进程独立占用本轮渲染卡，服务只接受来自本组分片的请求。设备压力过大时先退让对应环境。日志与采样见 logs/pool.jsonl、logs/telemetry.jsonl、logs/dev.log。最初开发调度的版本留在 checks/admission_dev_initial.py.txt。发生中断时以下命令优先于旧的 resume_post dev 命令，只可在本轮 dev 窗口与进程都停止后执行。

```bash
tmux -L "$RUN_ID" list-windows -t r23
bash bin/continue_dev "$WORK" "$RUN_ID"
```

入口逐项核验 runtime/state.json、runtime/post_dev.json、runtime/final_seal.json、runtime/dev_admission.json、场景清单和阶段 spec。checks/checkpoint.py 清查显式评测目录中的每个本轮尝试，核对是否有未入库的原生终局，按时间写入该阶段 runtime 目录中的 census 文件。随后 src/hbridge_recovery.py 获得独占锁并核对框架队列、原生事件、已完成键和身份。保留入库终局和未完 claim，只有无原生终局的异常键可以恢复。若框架因该次包含错误以非零状态退出，在全部进程停止并核对首错后，用同一入口完成余下各键和分片的收尾。原件均保留。若两个阶段均验收，命令只复核已有结果。

在活跃组内，bin/rebuild.py 仅处理专家正常执行后不通过的原键。bin/expert_requeue.py 另外识别作者 put_bottles_dustbin.py 的已核实专家栈空动作索引异常。一次恢复要求该键全部记录都是零步 env_start，所有失败均在专家阶段且已关闭，录制中无模型请求、动作、首帧或终局，不存在额外未提交尝试。程序使用同一评测的 RecordingStore，在事务内复查所有证据和当前队列 owner，仅 release 对应 item，断言队列其他行及错误记录不变。复建仍须跑专家、二次建场、抽取指令并逐字段验证封存初态。不得释放正常超时或失败。每次先用 SQLite 只读备份测试，检查只改合格键和二次执行零变化。首版与续版的测试和提交分别见 logs/rebuild_check.jsonl 和 runtime/dev_策略名/rebuild.jsonl。以下仅用于仍有建场异常的活跃组，并在同组没有其他恢复进程时运行，K 为 Fixed42 或 Adaptive。

```bash
CUDA_VISIBLE_DEVICES= nice -n 14 python -u bin/expert_requeue.py "$WORK" "$RUN_ID" "$K" --test
# 上一步验证至少一个合格原键后，单独窗口运行至本组退出
CUDA_VISIBLE_DEVICES= nice -n 14 python -u bin/expert_requeue.py "$WORK" "$RUN_ID" "$K" --commit
```

另一个入口直接从物理块调用、原生终局和错误原件独立复算，交叉检查配对统计，生成签名 JSON 和逐局 CSV。输出名需未使用过。输入为已通过完整审核的本轮 JSON。

```bash
CUDA_VISIBLE_DEVICES= nice -n 12 python checks/recount.py "$WORK" "$RUN_ID" "$WORK/checks/dev200.json" "$WORK/checks/recount_recomputed.json"
```

### 单一剩余原键的建场恢复

Fixed42 最后剩余的 dev.place_a2b_left.randomized.53390000 只有专家异常，无任何策略请求。单独重启后仍出现相同错误。原生 Robot.reset 保留可复用的 cuRobo 规划器，相关采样器有独立内部状态，进程内任务历史和共享负载都有可能影响专家检查。不能据此判定单一原因。

bin/primed_pool.py 要求另 199 键均有终局，指定键仅有 env_start 零步异常。经正常锁与签名校验后，只在该键对应的环境进程中额外执行 bin/screen_history.py。它从本次封存的 scenes/dev/attempts.jsonl 按原 PID 和结束时间取目标前面的全部建场候选，只按原次序重新调用 sim.prepare，不读旧规划器状态或旧动作。此次重建 7 个候选，接受或拒绝 7/7 相同，接受的 3 项初态逐项相同。原件在日志指向的 construction_history 目录，单独存放且不计策略局数。随后同一进程用 runpy 执行签名的 src/confirmed.py。它正常调用 harness 领取原键，重新做专家与二次建场检查，封存初态匹配后才发出第一条策略请求。其余分片走原入口收尾。外层和内层启动信息见 logs/stages.jsonl、logs/priming.jsonl 及对应 job 同目录的 history.json。首个调度尝试在启动环境前缺少 save 导入而停止，已修复并保留原始文件。下列是当时显式调用的命令，仅适用上述中断状态。

```bash
python -u bin/primed_pool.py "$WORK" "$RUN_ID" Fixed42 dev.place_a2b_left.randomized.53390000 && python -u bin/pool.py "$WORK" "$RUN_ID" Adaptive
```

### Adaptive 的收尾与完整复算

bin/expert_requeue2.py 在前述建场恢复逻辑上识别了本轮 open_microwave 原生专家的已核实缺失抓取姿态断言，所有零请求保护和备份测试相同。

恢复前检查发现 Adaptive 的 dev.place_burger_fries.clean.53580001 已到原生终局，SQLite 仍在等待最终提交。该局服务端与环境端均完成 10 次规划，执行 9×24+4 步。第 220 步原生成功后渲染进程收到 SIGTERM，未产生 closed 事件、模块汇总或最终服务 metrics。保留空的 service_end.result 与原始 sim_events，不补写。检查脚本 checks/recover_native.py 只允许针对该唯一 eid 且原库无该键终局时执行一次，已执行，不再重复。使用先存的原生事件、全部请求及控制，逐张量核验，EpisodeRecorder 事务恢复，库副本和正式恢复后摘要一致。写入的 result.json 标记 recovery，build_s 采用原生 setup_s，end_ns 用最后控制时刻，wall_s 和数据库 elapsed_sec 只计至最后控制，原框架收尾耗时未知。checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82 下 before.sqlite 是只读原库备份，test.sqlite 为试写副本，proof.json 列出当时逐文件摘要和原始 SIGTERM 证据。

原 checks/paired.py 适用于含完整服务回执和 closed 事件的录制。针对上述一个真实终局，完整重算用下面的补充入口。399 条其余记录逐局调用原 checks/recheck.py。单独的 1 条明确要求无 closed、服务结果为空、SIGTERM 后置、原件摘要一致。checks/recording_exception.py 逐表对照恢复前后快照，其他行必须不变。原始规则和附加验证的差异见 checks/audit_extension.diff。未改变动作、结局、配对定义或统计方法。

```bash
CUDA_VISIBLE_DEVICES= nice -n 12 python checks/paired_recovered.py --manifest "$WORK/scenes/dev/manifest.json" --fixed "${RUN_ID}_dev_Fixed42" --adaptive "${RUN_ID}_dev_Adaptive" --signature "$WORK/router/frozen/verified.json" --out "$WORK/checks/repeat_dev200.json" --b1 "$WORK/checks/b1_attempt01.json"
CUDA_VISIBLE_DEVICES= nice -n 12 python checks/recount.py "$WORK" "$RUN_ID" "$WORK/checks/repeat_dev200.json" "$WORK/checks/repeat_counts.json"
```

### 资源紧张时的实际调度入口

共享卡压力增加后，调度层依次记录在 bin/pool_safe.py、bin/pool_flex.py 和 bin/pool_nvml.py。先提高服务显存余量，随后依据实际常驻显存与低优先级并行需求，以至少 6,912 MiB 启动服务，以至少 10,900 MiB 启动新的渲染环境，按计算、带宽、温度、内存和 CPU 压力动态入场。资源不足只退出本轮进程。pmon 采样超时后改由 bin/live_nvml.py、bin/resources_nvml.py 直接读取驱动指标。进度监控末段用 bin/tailpulse.py。发生退让的触发值见 logs/pool.jsonl 与 logs/admission.jsonl，各版代码摘要在日志中。最后阶段的入场阈值只用于调度，策略、路径、场景、成功判断和原生步数不变。

Adaptive 建场恢复的末版 bin/expert_requeue3.py 另核实 95 号键两个进程都在专家阶段收到 SIGTERM。两次均未观察、请求或执行，保留两份未提交原件，仅允许对该键按上述队列保护条件处理。最后一键 97 已归第 4 号分片，依次使用 bin/last.py 和 bin/last_stable.py。仅在另外 199 个键已提交时使用。最后版按近期显存低值与即时可用量选择卡。渠道保持原 5 个逻辑分片与 2 个副本。最后一个原键通过后，其他分片只有在 200 个唯一终局和所有 done 位已核实的情况下才能合并空队列。

以下为末段实际命令。前两行仅在发生对应中断并且上一组已停止时单独选择。第三行是本轮实际审计入口，用于首次写结果。已经生成结果后，按上一节使用新的输出名复算，避免覆盖原件。

```bash
python -u bin/pool_nvml.py "$WORK" "$RUN_ID" Adaptive
python -u bin/last_stable.py "$WORK" "$RUN_ID" Adaptive
bash bin/audit_last "$WORK" "$RUN_ID"
```
