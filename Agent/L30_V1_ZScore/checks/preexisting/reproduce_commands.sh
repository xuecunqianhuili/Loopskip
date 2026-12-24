#!/usr/bin/env bash
# L30-V1 在 Gate 0 中止。仅复现本次只读审计，不写历史文件，不启动训练或仿真。
set -euo pipefail
cd /home/jmguo/code/LooSkip
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled GIT_OPTIONAL_LOCKS=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
audit=Agent/L30_V1_ZScore
case "${1:-audit}" in
  audit) exec /home/jmguo/miniconda3/envs/loopskip/bin/python "$audit/gate0_audit.py" ;;
  native)
    export L30_AUDIT_WAN="${2:-$PWD/checkpoints/Wan2.1-T2V-1.3B}"
    exec /home/jmguo/miniconda3/envs/loopskip/bin/python "$audit/gate0_audit.py" --native
    ;;
  files)
    sha256sum --check "$audit/evidence/auxiliary_sha256.txt"
    tail -n +4 "$audit/evidence/source_lock.txt" | sha256sum --check
    ;;
  search)
    nice -n 15 find /home/jmguo /home/shared /mnt /srv /media -xdev \
      \( -iname '*wan*1.3b*' -o -iname '*wan*1_3b*' -o -iname '*wan*1-3b*' \
      -o -name 'diffusion_pytorch_model*.safetensors*' -o -iname '*wan*dit*.pt*' \
      -o -iname '*wan*1*3*b*.safetensors' -o -iname 'wan2.1*' -o -iname '*dense*30*' \
      -o -iname 'LoopSkip_R06*' -o -iname 'R06*' -o -iname '*L30_V1*' -o -iname '*zscore*' \) \
      -printf '%y %s %p -> %l\n'
    ;;
  interface)
    cd Agent/R05/work
    export WAM_HARNESS_ROOT=/home/shared/RoboSIM/vla-evaluation-harness WAM_EVAL_GRAPHS=0
    export PYTHONPATH="$PWD:$PWD/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PWD/third_git/LoopedWAM/src"
    /home/jmguo/miniconda3/envs/easywam/bin/python - <<'PYCODE'
import os, sys, inspect, hashlib
from pathlib import Path
import torch, vla_eval
from loopskip.wam.harness import WAMServer, WAMBenchmark, SETTLING_STEPS, MAX_STEPS
assert Path(vla_eval.__file__).is_relative_to(Path(os.environ["WAM_HARNESS_ROOT"]) / "src")
print(sys.executable, torch.__version__, vla_eval.__file__, vla_eval.__version__)
print(inspect.getfile(WAMServer), inspect.signature(WAMServer.predict_batch))
print(inspect.signature(WAMBenchmark), SETTLING_STEPS, MAX_STEPS)
g = torch.Generator(device="cpu").manual_seed(42)
z = torch.randn((1,32,7), generator=g, dtype=torch.float32)
print("R05 CPU reset noise sha256", hashlib.sha256(z.numpy().tobytes()).hexdigest())
assert not torch.cuda.is_initialized()
PYCODE
    ;;
  device-info)
    for n in 0 1 2 3 4 5 6; do
      timeout 5 nvidia-smi -i "$n" --query-gpu=index,uuid,pci.bus_id,memory.used,memory.total,utilization.gpu --format=csv,noheader
      timeout 5 nvidia-smi -i "$n" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader
    done
    /home/jmguo/miniconda3/envs/easywam/bin/python Agent/R05/egl_uuid.py |
      /home/jmguo/miniconda3/envs/easywam/bin/python -c 'import sys,json; v=json.load(sys.stdin); print(json.dumps({str(i):v[str(i)] for i in range(7)},indent=2))'
    ;;
  *) echo "Gate 0 only. Choose audit, native, files, search, interface or device-info." >&2; exit 2 ;;
esac
