#!/usr/bin/env bash
# L30-V1。单模型 M1。无参数时只显示用法。请勿在已有结果上重启新实验。
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
  help|--help|-h)
    printf '%s\n' '从仓库根目录运行 bash Agent/L30_V1_ZScore/reproduce_commands.sh <阶段>' \
      'fetch     官方固定提交，从断点补齐文件并验证 SHA256' \
      'audit     只读取已有原始数据，检查数据、协议、历史、映射及 CPU 单测' \
      'prepare   从经核验的原生权重创建初始参数，执行两个临时 FP32 反传测试' \
      'launch    在独立 tmux 中执行下面列明的全部 GPU 步骤。未通过门禁不能开训' \
      'status    查看非侵入式 GPU 占用与控制器状态' \
      'accept    在全量训练和测速完成后，使用 CPU 复核断点、EMA 和计时原始记录' \
      'report    从本次已完成的 L30-V1 记录复算并生成完整中文报告，保留原报告' \
      'verify    复核全部实测结果和交付物'
    exit 0 ;;
esac
source src/env.sh
case "$1" in
  fetch) bash src/fetch_wan.sh ;;
  audit)
    "$TRAIN" src/devices.py status
    "$EASY" src/devices.py map
    "$EASY" src/check_protocol.py
    "$EASY" src/check_tasks.py
    "$EASY" src/test_recording.py
    "$TRAIN" src/cache_check.py
    "$TRAIN" src/data30.py
    "$TRAIN" src/test_data.py
    "$TRAIN" src/bench_inputs.py
    "$TRAIN" src/check_loader.py
    "$TRAIN" src/analysis30.py history
    "$TRAIN" -c 'from common import OUT,save; from probes import Frames,fixed_ids; save(OUT/"checks/probe_ids.json",dict(split="IN_DIST_PROBE",indices=fixed_ids(Frames())))'
    ;;
  prepare)
    export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
    nice -n 10 "$TRAIN" src/model30.py
    nice -n 10 "$TRAIN" src/test_model.py
    nice -n 10 "$EASY" src/check_flow.py
    nice -n 10 "$EASY" src/check_official.py
    "$TRAIN" src/report30.py
    nice -n 10 "$TRAIN" src/check_matrix.py
    ;;
  launch)
    test ! -e training && test ! -e dry && test ! -e recordings || exit 73
    test -s checks/model_tests.json && test -s checks/data_tests.json || exit 74
    tmux new-session -d -s l30_v1_clean -c "$PWD" 'bash reproduce_commands.sh controller >>logs/controller.log 2>&1'
    tmux new-window -d -t l30_v1_clean -n monitor -c "$PWD" 'source src/env.sh; exec "$TRAIN" src/watch.py >>logs/watch.log 2>&1'
    tmux new-window -d -t l30_v1_clean -n startup -c "$PWD" 'bash src/early_monitor.sh >>logs/startup.log 2>&1'
    ;;
  controller)
    test -n "${TMUX:-}"
    # 每一阶段的实际 UUID、进程数与命令由 src/controller.py 写入 logs/events.jsonl。
    # 新建运行时，由设备核查产生环境变量，禁止传入手写卡号。每卡均使用 UUID。
    # 单卡 CUDA_VISIBLE_DEVICES=$uuid MUJOCO_EGL_DEVICE_ID=$egl L30_GPU=$minor
    # DDP CUDA_VISIBLE_DEVICES=$csv_of_checked_uuids，WORLD_SIZE 由 torchrun 派生
    # "$EASY" src/devices.py probe
    # "$TRAIN" -m torch.distributed.run --standalone --nproc_per_node=8 src/check_shards.py
    # "$TRAIN" src/tail_speed.py
    # 仅训练 M1，8 张卡共用，原始 M0 单测和历史试跑保留。
    # world=8，M1 的试跑和正式训练分别从同一原生初始权重开始。
    # "$TRAIN" -m torch.distributed.run --standalone --nproc_per_node="$world" src/train30.py M1 --dry
    # "$TRAIN" -m torch.distributed.run --standalone --nproc_per_node="$world" src/train30.py M1
    # "$TRAIN" src/post_train.py 在 EMA 导出后串接以下环节。
    # "$EASY" src/inference.py 对 B0_N2、B0_N5、E1a、E1b、E1d、E1d_N6 和 E1c 测速
    # 每组 B0_N5 E1a E1b E1d [E1d_N6] E1c 先锁定计划，再全卡按整任务分片。
    # E1b 与 N=6 更接近时加评 E1d_N6。编号和参数由 latency_benchmark.json 锁定。
    # "$EASY" src/evaluate.py "$case" --plan
    # "$EASY" src/evaluate.py "$case"
    # "$TRAIN" src/probes.py
    # "$TRAIN" src/analysis30.py final
    exec "$TRAIN" src/controller.py
    ;;
  status)
    if test -e training/M1/progress.json; then cat training/M1/progress.json; fi
    if test -e checks/watch_last.json; then cat checks/watch_last.json; fi
    "$TRAIN" src/devices.py status
    if test -e checks/stage.json; then cat checks/stage.json; fi
    if test -e logs/controller.log; then tail -8 logs/controller.log; fi
    ;;
  accept)
    nice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$TRAIN" - <<'PY'
from common import *
from devices import now
from inspect_run import snapshot_check
import csv,math,torch,statistics
ck=OUT/'checks'
td=OUT/'training/M1'
done=read(td/'done.json')
assert done['finite'] and not done['unused'] and done['step']==STEPS==21700
assert done['config']==read(ck/'dry_pass.json')['config']
assert done['config']['pack'] and done['config']['cards']==list(range(8)) and done['config']['shards']==[[8,8]]*8
assert not (OUT/'training/M0').exists()
rt=read(td/'forward_check.json')
assert rt['status']=='PASS' and rt['require_backward_grad_sync']==[False,True] and rt['gradient_as_bucket_view'] and not rt['find_unused_parameters']
assert read(td/'sdpa.json')['dtype']=='torch.bfloat16'
rows=list(csv.DictReader((OUT/'train_metrics.csv').open()))
assert [int(x['step']) for x in rows]==[1]+list(range(10,STEPS+1,10))
assert all(x['model']=='M1' and all(math.isfinite(float(v)) for k,v in x.items() if k!='model') for x in rows)
assert all(abs(float(x['loss_total'])-0.4*float(x['loss_k1'])-0.6*float(x['loss_k2']))<1e-6 for x in rows)
assert all(int(x['effective_batch'])==(81 if int(x['step']) % PER_EPOCH == 0 else 128) for x in rows)
print('training rows',len(rows),flush=True)
snapshot_check()
raw=torch.load(done['raw_path'],map_location='cpu',mmap=True,weights_only=True)
ema=torch.load(done['ema_path'],map_location='cpu',mmap=True,weights_only=True)
assert raw['step']==ema['step']==STEPS and ema['kind']=='EMA' and ema['name']=='M1'
assert validate(raw)==validate(ema)==read(STATS)
assert ema['config']==done['config']==raw['config']
assert ema['native_sha256']==raw['native_sha256']==SHA
assert ema['params'].keys()==raw['ema'].keys() and all(torch.equal(raw['ema'][k],p) for k,p in ema['params'].items())
print('EMA tensors',len(ema["params"]),'same as full checkpoint',flush=True)
for kind in ('ema','raw'):
 assert digest(done[kind+'_path'])==done[kind+'_sha256']
 print(kind,done[kind+'_sha256'],flush=True)
l=read(OUT/'latency_benchmark.json')
assert l['weight_sha256']=={'M1':done['ema_sha256'],OFFICIAL:OFFICIAL_SHA}
assert l['normalization']['M1']['file_sha256']==digest(STATS)
assert l["protocol"]["iterations"]>=100
for b in (1,4):
 assert set(l[f'batch{b}'])==set(TIMING_CASES)
 for key,case in TIMING_CASES.items():
  mt=l[f'batch{b}'][key]
  assert (mt['K'],mt['N'])==case[1:] and mt['total_ms']['mean']>0
  a=read(OUT/f'logs/timing_{b}_{key}.json')
  assert len(a)==l['protocol']['iterations'] and all(len(q)==5 and all(math.isfinite(x) and x>0 for x in q) for q in a)
  assert abs(statistics.mean(q[-1] for q in a)-mt["total_ms"]["mean"])<1e-5
out=dict(status="PASS",utc=now(),step=STEPS,rows=len(rows),csv_sha256=digest(OUT/'train_metrics.csv'),raw_sha256=done['raw_sha256'],ema_sha256=done['ema_sha256'],stats_file_sha256=digest(STATS),raw_ema_export_equal=True,tensors=len(ema['params']),latency_cases=list(TIMING_CASES),eval_cases=eval_labels(),latency_sha256=digest(OUT/'latency_benchmark.json'),last_1000_logged_means={k:statistics.mean(float(x[k]) for x in rows[-100:]) for k in ('loss_total','loss_k1','loss_k2','grad_norm','delta2_batch','beta2_mean')})
save(ck/'training_acceptance.json',out)
print(out,flush=True)
PY
    ;;
  report) "$TRAIN" review/finalize.py report ;;
  verify)
    if "$TRAIN" -c 'from common import OUT,read; raise SystemExit(0 if "review" in read(OUT/"summary_metrics.json") else 1)'; then
      "$TRAIN" review/finalize.py verify
    else
      "$TRAIN" -c 'from report30 import verify; verify()'
    fi
    ;;
  *) exit 2 ;;
esac
