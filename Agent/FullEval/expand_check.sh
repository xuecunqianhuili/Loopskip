#!/bin/bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=0
for gpu in 6 physical3;do
  id=$gpu
  if [[ "$gpu" == physical3 ]];then id=$(awk '/GPU UUID/{print $NF}' /proc/driver/nvidia/gpus/0000:67:00.0/information);fi
  timeout -k 10 150 env CUDA_VISIBLE_DEVICES="$id" "$HOME/miniconda3/envs/easywam/bin/python" -u devices.py "$gpu" >"logs/retry_$gpu.log" 2>&1
  echo "$?" >"logs/retry_$gpu.rc"
done
