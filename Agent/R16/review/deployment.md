# R16 部署与核验

在 /home/jmguo/code/LooSkip/Agent/R16 下使用 easywam。与 R15 共用的只读依赖包括 R10F 的 F5 EMA、第 10,850 步原生统计量、R15 特征模块和 R14C 协议。精度、提交、模型和数据签名见 plans/deployment.json，执行代码与 500 波拓扑签名见 plans/eval.json。不要将折模型、检查点或计时基线作为线上策略。

## 只加载两级头

在该目录中执行以下命令即可在 CPU 重载并核对模型。若已有 CUDA 服务进程，传入该进程的推理设备即可。
 
```bash
source ./env.sh
"$EASY" -B - <<'PY'
from model16 import load_router
head = load_router("weights/router.pt", "cpu")
print(head)
PY
```

保留 weights/router.pt、weights/router.json 和 src/model16.py。输入 head(x) 的 x 为浮点张量，形状 [B,7176]，与头在同一设备。使用未标准化的 R15 原生特征，依次为视觉槽 26 均值、槽 26 减槽 20 的对齐均值、有效文本均值和原生 Min-Max 本体。返回路径编号 0 表示 P42，1 至 20 为按字典序排列的三个块组合。Selector 始终产生非空提案，只有 Gate 严格大于零才接受。均值、标准差和组合表都随权重加载。

## 嵌入冻结 F5

src/dynamic16.py 的 Dynamic 接收权重路径，eval16.py 示范原协议的四槽调用。每次请求一次视觉前向，动作前路由一次。异步回读在固定前段后等待，只有接受的路径执行。B1 走预生成计划。B4 保持原槽位，按活跃槽并集执行，部分槽对应的状态通过独立的掩码更新。固定逻辑 42 层，物理批次最多 48 层。

## 复现

正常执行只需 bash launch.sh，已有会话会返回其 PID。脱离 tmux 依次按 Ctrl-b 和 d。已完成的运行通过 DONE 清单校验后仅返回结果路径。bash reproduce_commands.sh verify 独立重读正式标签、折、检查点、计时和历史配对。正式逐局文件保存在 recordings，冷启动记录位于 checks/repeat。所有阶段均为离线服务，不需要额外网络或用户输入。发生同一任务的临时中断后可重新运行 bash launch.sh。遇到签名不符，先查看 BLOCKED 与 logs/failures.jsonl，保留原始产物。

完整命令、时间、设备 UUID 和退出码在 logs/jobs.jsonl。各 GPU 分配读取 logs/capacity.jsonl 中的实际显存，预留余量，运行中按显存和温度动态让卡。CPU 训练固定线程。所有计时基线仅供同场 B1 回放。五组历史闭环原始记录只读核验。
