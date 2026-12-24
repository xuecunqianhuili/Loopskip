#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for envname in easywam loopskip;do
  prefix=logs
  [[ "$envname" == easywam ]] || prefix=logs/loopskip
  mkdir -p "$prefix"
  for gpu_id in 0 1 2 3 4 5 6; do
    if [[ -f "$prefix/gpu_$gpu_id.rc" ]];then continue;fi
    if timeout --kill-after=10s 75s env CUDA_VISIBLE_DEVICES="$gpu_id" PYTORCH_NVML_BASED_CUDA_CHECK=0 "$HOME/miniconda3/envs/$envname/bin/python" -u -c '
import torch
torch.cuda.set_device(0)
x=torch.ones((128,128),device="cuda:0",dtype=torch.bfloat16)
y=x@x
torch.cuda.synchronize(0)
assert y[0,0].item()==128
print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(0))
print(torch.__version__,torch.cuda.get_device_properties(0),torch.cuda.max_memory_allocated(0))
' >"$prefix/gpu_$gpu_id.log" 2>&1; then
      echo 0 > "$prefix/gpu_$gpu_id.rc"; echo "$gpu_id PASS 0"
    else
      rc=$?;echo "$rc" > "$prefix/gpu_$gpu_id.rc";echo "$gpu_id FAIL $rc"
    fi
  done | tee -a "$prefix/gpu_probe.txt"
done
