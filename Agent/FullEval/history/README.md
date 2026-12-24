# FullEval 启动前的历史证据

本目录只读核对旧作业，排除 `Agent/FullEval` 的实时结果。历史表见 `history.md`。验收顺序由 `../PLAN.md` 冻结，`eligibility.json` 逐个对齐四份新计划与已有证据的模型、路由、H/E/N、误差阈值、视觉模式。这样只能确认策略参数的出处。运行设备、后端、合批和环境调度仍须独立验证。

## 可定位的成品

|序号|配置|H/E|主干与路由 SHA-256 前 12 位|视觉、动作阈值端点|已有证据|
|---:|---|---|---|---|---|
|1|j32|32/10|c6eebce36a8f / 73c4923781d8|auto 0.12，0.08/0.16|05 的 source/iteration.py 第 308–315 行及 40 份任务 JSON|
|2|j8|8/8|617fd1a9ccd8 / ac3f4f6df6c0|auto 0.12，0.08/0.16|outputs/wam_runs/plans/eval.yI402Ou9.jsonl 第 1 项|
|3|act8|8/8|同 j8|full30，0.08/0.16|Agent/R02/raw/bench/jointfull_*/plan.json 三次触发及 work/r02_infer.py 第 80–92 行|
|4|fast8|8/8|同 j8|auto 0.12，0.14/0.28|上述原版计划第 4 项，没有历史提交|

全部为 EMA、Joint、N=2、固定噪声、种子 42。端点由实际参数给定，代码按 τ 插值。05 主干在 `experiments/2026-12-15/05-ten-hour/checkpoints/ema_4340.pt`，对应 `outputs/router/joint.pt`。8/8 主干在 `outputs/wam_libero/h8_e8_stage1_skip7/final.pt`，对应 `outputs/wam_libero/h8_e8_stage2_routers/joint.pt`。两者的主干与路由身份分别为 `15bd96a62c456c2cf3507b6d8d8978d2`、`4d34df7d10934b7dbbf1712e11602117`。同一次 8/8 训练的早期快照也有相同 identity，须另查更新步、文件散列与路由训练时的 checkpoint 路径。05 与 8/8 真实部署阈值均不同于各文件里记录的训练校准值。

## 缺项与排除范围

- `scripts/wam_libero/04_eval_all_libero.sh` 第 13–15、111–152 行有 tight 0.04/0.08、balanced、fast、ultrafast、动作单路由等模板。默认指向 32/10 的最终权重与路由，均缺失。`06_horizon_study.sh` 第 80–94 行将 8/8 限于 paired 的四项，未给 8/8 tight 或 05 临时权重的其他组合。8/8 的 state、skip、loop 路由文件存在，未发现为此时域冻结的对应评测实例。仅凭同名配置不能补写历史计划。
- 01 的 `runs/frozen/route18.npz` 和 `route24.npz` 散列与当时清单相同。旧 CPU 串行实现在 epoch 05 上仅用 18 调用版做过闭环，旧版 model.py、eval_libero.py 的散列与现主工程不同，不能直接将旧脚本接管本轮。03 的稀疏表和校正头使用固定路径。R01 的 A/C 规则离线留出 MSE 0.016026，对应 A 0.010711，原记录已撤回。R02 无新增选择器。R03 只有前期准备，未见权重、冻结清单或提交。
- `loopskip/wam/policy.py` 第 240–256 行的 oracle 模式会计算允许挡位并与 G6 的预测比较。R01/R02 离线 Oracle 使用示范真值。两个定义均无 2,000 局闭环结果。
- 04 smoke 固定 17 步 0/4，upgrade smoke 固定 11 步 0/10，另有一空库。6 次更新的独立 sanity 为 0/4，均不作正式任务失败。原版切换后 8 个 Joint SQLite 为空。05 的 40 个库和原版 harness 的 83 个库均已核对文件清单。记录中错误数只计已提交框架状态，旧进程暂停导致的退出码另见 status.json。

## 复算

在项目根目录运行。重读模型会产生较大磁盘读取量，默认命令重新计算各选定文件的散列并比对当时保存的 `file_hashes.sha256`。首次整理时先独立读取文件计算散列，再给 audit.py 使用 `--reuse-digests`，只读 SQLite 和归档元数据复算其余部分。使用 `--reuse-digests` 仅复用以前的散列，不重新检查权重字节变化。

```bash
cd /home/jmguo/code/LooSkip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=~/miniconda3/envs/easywam/bin/python
d=Agent/FullEval/history
nice -n 15 "$PY" -B "$d/audit.py"
"$PY" -B "$d/controls.py" | cmp - "$d/controls.json"
"$PY" -B "$d/eligibility.py" | cmp - "$d/eligibility.json"
```

- `audit.py` 生成独立带时间戳的目录。`archive.py` 只读 ZIP 中的元数据和指定数值数组，`inventory.py` 核查模型、原版计划、进程及文件锁，`census.py` 以只读模式核对各局、队列和逐步表，若发现非空 WAL 或 journal 即停止。动作散列按 7 个小端 float32 逐步计算。旧记录无散列时保留空项。
- `databases.csv` 列出 166 个库和 eval_id，`episodes.csv` 列出 6,453 行，含 02 的 12 个未配对尝试，不含镜像和烟测。`counts.csv` 按配置和时期分组，行内以套件、任务、初态去重。`matches_E4` 使用稳定后 SHA-256。`missing_plan` 为原局部计划的缺口，与相对正式协议的 `untested_2000` 分列。
- `weights.csv` 的空散列表示只读元数据。`status.json` 保存进程、锁、身份、原生错误及配置。`pilot/` 留存第一次整理，当时脚本在装入 05 列表之前计算未列文件数，导致该字段误报 40，随后改为核对完整路径集合。复读四份 CSV 与第一次逐字节一致，以本目录的 status.json 为准。
- `controls.py` 复算真值 Oracle、核查 01 旧依赖和 R02 条件复验。`eligibility.py` 对齐四个验收计划的参数来源。二者输出到标准输出，无仿真、无模型加载、无控制器操作。
