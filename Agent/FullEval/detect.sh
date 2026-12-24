#!/bin/bash
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=0
for gpu in 0 1 2 3 4 5 6 physical3;do
  id=$gpu
  if [[ "$gpu" == physical3 ]];then id=$(awk '/GPU UUID/{print $NF}' /proc/driver/nvidia/gpus/0000:67:00.0/information);fi
  ( timeout -k 10 75 env CUDA_VISIBLE_DEVICES="$id" "$HOME/miniconda3/envs/easywam/bin/python" -u devices.py "$gpu" >"logs/gpu_$gpu.log" 2>&1; code=$?;echo "$code" >logs/gpu_$gpu.rc; echo "$gpu rc=$code" ) &
  sleep .4
done
wait
