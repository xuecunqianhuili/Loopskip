# 启动资源核验
2026-12-20 08:29:50 UTC，gpu。无可见 Slurm/PBS/LSF 分配，未发现 squeue，CPU 0–55。内存可用约 3.54 TiB，/home 可用 17 TiB，IO PSI avg10 0.14%。CPU PSI avg10 73.87%，负载 108.93，后续约一秒内空闲 8/6067 ticks。无本任务端口。
nvidia-smi 报告 0–7 每卡两个进程。R08 控制进程 4002300 → launcher 4005817 → train08.py 4005892–4005899，nproc_per_node=8，抽查首尾 LOCAL_RANK 0/7，WORLD_SIZE=8，UUID 顺序对应物理索引，MASTER_PORT 45939，CPU 0–55。另有外部作业 3513465–3513472。无独立分配。未导出完整环境或跨用户访问凭据。测量只说明当时资源状态。
R08/logs/pipeline.json 为 gate1_gradient_checkpointing。R08/reproduce_commands.sh 说明训练后有六配置评测及 GPU 0 性能测量。R08/src/pipeline08.py 第109–116行依次执行矩阵、报告、复核后写入 done。必须等待终态并复核进程、后续预约与其他占用。未操作 R08。未启动 CUDA、EGL、MuJoCo 或模型，未读大资产或扫描数据。
