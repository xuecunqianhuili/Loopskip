
## 四项反方审查与处置

按 academic-research-suite 复核统计和可复现性，检查 11 类推断风险。没有做外部首创性检索。

- **新颖性**　掩码来自 03，原 Joint 已能按输入选挡。新增证据限于同预算拆因、固定 K4 上限及状态选路的反例。
- **机制**　分散同时改变物理块频率和视觉槽，两张条件表也联合切换。交互说明路径对联合换条件的敏感度不同，无法识别某一层或某张表的单独贡献。
- **证据**　训练重叠、切换富集和极值限制外推。六对比按示范重采样 10 万次并作 Bonferroni 校正，仅 B−A、交互和 D−A 的区间排除零。MSE 不代替正式成功率。
- **效率**　相同两局、不同负载及 Long 步数也能改变倍率。只保留 CPU 开发实测，GPU 配置待验证。

## 状态、追溯与恢复

**原版未完成。** 10:38:10 训练 torchrun 748091、四个 rank 1486256–59、05 控制器 3754344 在运行。05 跟踪至 4340 更、拟另测 40×5，不计正式。8/8 已外部暂停。**R01 机制与校准完成**，10:35:50 最后一组退出，剩余 0。动态候选已撤回，未启动正式评测，无可信完成时间。只有单一冻结动态学生按种子 42、30 稳定步、四套件各 10 任务 × 初态 0–49，400/400/400/700 步，无缺项或未解决异常且 ≥1970/2000 才通过。

根目录 `/home/jmguo/code/LooSkip`。原日志在 `outputs/wam_runs/`，权重在 `outputs/wam_libero/`。R01 路径 `Agent/R01/`，逐窗、选路、分任务结果见 paired_windows.csv、routing.csv、runs.csv。paired_failures.csv 按 scope 分组。源码与散列见 code.diff、rejected.diff、manifest.json 和 raw/parent.diff。原始预测在 raw/{dev,test,actual_test,epoch05_match}。raw/bench/{B1,B2,B1warm} 下有计划、SQLite、任务 JSON 和逐步 JSONL。eval_id 按序为 `9721a8afef4b48a282964222e94d7083`、`f8bcb123b2794c5eaa210792d1bb7ce5`、`e4caa1c8780549c68615239ad12e1c58`。

```bash
cd /home/jmguo/code/LooSkip
bash Agent/R01/reproduce.sh audit
bash Agent/R01/reproduce.sh resume B2   # 排除活动进程，只补缺项或异常，完成则退出
bash Agent/R01/reproduce.sh export
# 以下原版命令本轮未执行。仅供原作业负责人在暂停解除、相应旧进程及控制器退出、
# 设备重新获分配后，核对最新断点再分别使用。8/8 原入口会重做无完整 JSON 的任务。
( source ~/miniconda3/etc/profile.d/conda.sh && conda activate easywam &&
  source scripts/wam_libero/harness_env.sh && source experiments/2026-12-15/04-throughput/runs/eval_env.sh &&
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m loopskip.wam.eval_libero --plan outputs/wam_runs/plans/eval.yI402Ou9.jsonl )
( source ~/miniconda3/etc/profile.d/conda.sh && conda activate loopskip &&
  source scripts/wam_libero/accelerated_env.sh &&
  CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 WAM_REQUIRE_EXCLUSIVE=1 bash scripts/wam_libero/06_horizon_study.sh train 32 )
```

**下一轮只做一个实验。** 固定 K4、G4 调制、36 次调用，在另外整轨隔离且按自然锚点取样的开发和留出集上，用 v05/v08/v10 做同条件上限检验，另测原生 A。理由是本轮固定 K4 三表都用 G6 条件，尚未排除调制压低三表表现。冻结三表后，若留出逐窗事后最优仍未低于 A，或相对 A 的示范分组区间上界不低于零，就停止为这组三表训练选路器。
