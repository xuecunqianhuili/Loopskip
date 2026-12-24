## R13A 执行说明

所有命令在下列目录运行。主入口用只读 loopskip Python 启动，仿真环境由子进程独立激活。整个流程使用 B1。仿真通过继承的 Unix socket 通信，不开放网络端口。环境、下载和临时目录见 `src/base.sh`、`src/gr1_env.sh`、`src/twin_env.sh`。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13A
./reproduce_commands.sh inspect
./reproduce_commands.sh setup gr1
./reproduce_commands.sh setup twin
./reproduce_commands.sh selftest gr1 --gpu 2
./reproduce_commands.sh selftest twin --gpu 2
./reproduce_commands.sh verify gr1
./reproduce_commands.sh verify twin
./reproduce_commands.sh resume
```

- 上述是各操作的独立入口。资产齐备时无需再次安装。`selftest <基准> --step0-only` 只做到两项真实输入的等价检查与同观测延迟。完整自检按原生任务表固定第 1、2 项，RoboTwin 分别为 clean 和 randomized。四路均取第一个有效场景，独立进程两次冷启动。工程局永远不进入 results。
- `resume` 只读取 `plans/authorized.json` 最近一次 setup、selftest 或通过门禁后显式授权的单基准单路径 full，按记录的模式续接。inspect 与 verify 不改变授权。首个真实冷启动原子提交后，验收程序以 86 退出一次，外层脚本只对这个受控中断调用 resume。中断前后的 PID 和首局文件 SHA 分别在 interrupted.json、resumed.json。其余错误保留原始记录，正常失败与超时均已提交，不得重抽。显存或精测冲突释放本任务进程组并在 90 秒后检查。禁止修改已提交结果解决漂移。
- `plans/<基准>/<签名>/layout.json` 固定任务、条件、原生有效序号、上限、GPU UUID、渲染设备、worker 与槽 0。B1 按完整任务条件分片，避免拆分场景流。运行时在策略首次看到观测前记录初态、原生场景种子、指令和初始观测哈希。正式场景首次遍历时才写入同目录下 full/，后续路径按这些键拒绝漂移。这里没有预执行 11,200 个场景。自检用独立 sample.json 和 selftest/。
- `checks/<基准>/<签名>/step0/` 的每个 JSON 包含原生或显式参考与静态实现逐字节核验结果、完整轨迹张量摘要及 I/O。C、A、S 对应官方入口，B 用独立显式槽表，空删除回归 A。各路目录包含每次规划、实际控制命令、步数、终止及工程结果。gate.json 要求恰好 16 局、所有冷启动对逐规划相同、前缀验签及中断恢复成功。基准内只有一套 E 和一份统计量。若推理、仿真、依赖或设备映射变更，按新签名独立验收。
- `logs/<基准>/<签名>/` 含每次启动的日志和 GPU 余量、利用率、同卡进程采样。GPU 利用率是共享整卡指标，不能归因于单进程。步骤耗时按同步的模型请求计，整局计时从初态进入策略到原生提交，含规划、仿真和 IPC，不含加载模型、场景筛选与初始 reset。另计整轮墙钟。B1 同观测测试在每任务每路径暖机 2 次后采 20 次，从输入变换至原生前缀打包，含预处理和后处理，复用官方指令缓存，无视觉缓存，不含模拟器或 IPC。
- 仅基础设施故障可以续跑未提交的原场景。正式结果文件为 `results/<基准>/<签名>/<路径>/<任务条件序号>-<有效局序号>.json`，内含 sha256，临时文件写入后 fsync、原子替换并持久化父目录。每局都与计划双向核键。聚合前还核对路径间键集完全相等。按任务、条件记录成功率、整局时间均值、成功局耗时均值、累计规划时间均值、规划次数和实际控制步数。W 是前者成功而后者失败的局数，L 反之，净胜为 W−L，双侧精确 McNemar 使用二项分布 p=0.5 的双侧检验，无不一致对时 p=1。clean 与 randomized 分开。样本键不齐时禁止出表。
- `results/<基准>/<签名>/throughput-<路径>.json` 记录第一批可用分片实际启动到最后一次原子提交的墙钟吞吐，包含中断时间，并汇总各 UUID 的本进程组显存采样。分段时间在 `wall-*.json`。CPU 负例见 `logs/final_unit.log`、`logs/report_unit.log`、`logs/twin_contract_prefix.log`，涵盖损坏、覆盖、SIGKILL 恢复、双向核键、错误初态或种子、分条件配对、截断、拒绝候选和已提交前缀重建。没有在正式域启动仿真。未实现 B4。
