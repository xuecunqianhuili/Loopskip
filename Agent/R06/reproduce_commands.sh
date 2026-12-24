#!/usr/bin/env bash
# R06 归档。默认仅显示用法，verify 全程只读验算，replay 才申请 GPU。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
source ./env.sh
case "${1:-help}" in
  help)
    printf '%s\n' 'bash reproduce_commands.sh verify    离线复核完整归档' \
      'bash reproduce_commands.sh inspect   查询控制器、健康状态、最新训练与评测记录' \
      'bash reproduce_commands.sh replay    在 Agent 目录下新建独立副本，从头执行两个阶段及所有门禁' ;;
  verify)
    exec "$TRAIN" src/report.py verify ;;
  inspect)
    for f in logs/state.json logs/queue.json logs/last_health.json training/P1/live.json training/P2/live.json; do
      if test -f "$f"; then cat "$f"; fi
    done ;;
  replay)
    dest="$(mktemp -d "$PROJECT/Agent/R06_replay_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")"
    cp -a src env.sh reproduce_commands.sh "$dest/"
    printf '%s\n' "$dest"
    tmux new-session -d -s "r06_untie_loop_$(basename "$dest")" -n pipeline -c "$dest" \
        'bash reproduce_commands.sh fresh > logs_replay_start.txt 2>&1' ;;
  fresh)
    test -n "$TMUX"
    test ! -e checks/gate0.json && test ! -e weights/P0_untied.pt || exit 2
    mkdir -p raw checks plans results recordings logs review training work versions variants weights autoresearch
    git -C "$PROJECT" status --short > raw/baseline_git.txt
    { date -u; df -h . /dev/shm; tmux list-sessions; nvidia-smi; } >raw/before.log
    "$TRAIN" src/precheck.py >logs/precheck.log 2>&1
    "$TRAIN" src/cache_check.py >logs/caches.log 2>&1
    "$EASY" src/check_tasks.py >>logs/caches.log 2>&1
    "$TRAIN" src/bench_inputs.py >>logs/caches.log 2>&1
    "$TRAIN" src/data06.py >logs/inputs.log 2>&1
    "$TRAIN" src/check_contract.py > logs/contract.log 2>&1
    "$TRAIN" src/history.py >logs/history.log 2>&1
    "$EASY" src/audit.py >logs/audit.log 2>&1
    "$TRAIN" src/launch_one.py 0 "$EASY" src/step0.py >logs/step0.log 2>&1
    "$TRAIN" src/check_state06.py >logs/checkpoint_regression.log 2>&1
    "$TRAIN" src/round06.py Step0 >logs/gate1.log 2>&1
    "$TRAIN" src/check_step0.py >logs/verify1.log 2>&1
    # 只在检查完成后进入 8 卡 DDP。dispatch 根据容量测试写入独立的 config.json。
    "$TRAIN" src/watch06.py >>logs/watch.log 2>&1 &
    "$TRAIN" src/live_summary.py >>logs/live_summary.log 2>&1 &
    exec "$TRAIN" src/control.py >>logs/controller.log 2>&1 ;;
  *) exit 2 ;;
esac
# control.py 逐阶段调用以下命令。以下仅用于查看对应脚本及参数，不会执行。
: <<'STAGES'
环境由 env.sh 和 devices.env_for 生成，物理 UUID、PCI、EGL 见 checks/health.json。
训练进程只暴露授权的 0–7 卡 UUID，OMP_NUM_THREADS=1 MKL_NUM_THREADS=1，自动分配 NCCL RAS 端口。
仿真进程只暴露所分配的一张卡，MUJOCO_EGL_DEVICE_ID 与其 EGL 设备一致，WAM_EVAL_GRAPHS=0。
"$TRAIN" src/launch_one.py 3 "$TRAIN" src/capacity.py P1
"$TRAIN" src/dispatch.py dry P1
"$TRAIN" src/dispatch.py full P1
# dispatch 内部运行 "$TRAIN" -m torch.distributed.run --standalone --nproc_per_node=8 src/train06.py <配置文件>
"$TRAIN" src/launch_one.py 0 "$TRAIN" src/merge06.py ep6
"$TRAIN" src/launch_one.py 0 "$TRAIN" src/merge06.py ep3
for setting in P1_N5 P1_N2 P1_N6; do "$TRAIN" src/round06.py "$setting"; done
# round06 先运行 "$EASY" src/evaluate.py <设置> --plan，再按八张独立 UUID 并发运行 "$EASY" src/evaluate.py <设置>。
# P1_N5 < 1921 才执行以下三组。
for setting in P1_ep3_N5 P1_ep3_N2 P1_ep3_N6; do "$TRAIN" src/round06.py "$setting"; done
# control.py 选择总分更高的单一 N5 权重，平局保留 ep6，生成 checks/base.json。
"$TRAIN" src/launch_one.py 0 "$TRAIN" src/gate2.py
"$TRAIN" src/launch_one.py <空闲显存最少的授权物理卡> "$TRAIN" src/capacity.py P2
"$TRAIN" src/dispatch.py dry P2
"$TRAIN" src/dispatch.py full P2
"$TRAIN" src/launch_one.py 0 "$TRAIN" src/merge06.py P2
"$TRAIN" src/launch_one.py 0 "$EASY" src/inference.py
for setting in P2_N5 P2_N2; do "$TRAIN" src/round06.py "$setting"; done
"$TRAIN" src/launch_one.py 0 "$TRAIN" src/probe06.py
"$TRAIN" src/report.py final
"$TRAIN" src/report.py verify
STAGES
