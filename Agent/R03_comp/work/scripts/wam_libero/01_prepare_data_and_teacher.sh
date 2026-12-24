#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

bash init_workspace.sh core

echo "[1/4] Downloading Wan2.1-T2V-1.3B (frozen VAE + T5) and pretrained LoopedWAM LIBERO checkpoints..."
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir checkpoints/Wan2.1-T2V-1.3B
hf download anhdao69/LoopedWAM --include "libero/**" --local-dir checkpoints/LoopedWAM

echo "[2/4] Downloading FastWAM LeRobot v3.0 LIBERO demonstrations (4 suites, 40 tasks)..."
hf download yuanty/LIBERO-fastwam --repo-type dataset --include "lerobot_v30/**" --local-dir data/libero

echo "[3/4] Indexing LIBERO training windows and normalization statistics..."
PYTHONPATH=third_git/LoopedWAM/src python third_git/LoopedWAM/scripts/prepare_data.py \
  --benchmark libero --root data/libero/lerobot_v30 --out data/prepared/libero

echo "[4/4] Precomputing frozen T5 instruction embeddings and Wan2.1 VAE latents..."
PYTHONPATH=third_git/LoopedWAM/src python third_git/LoopedWAM/scripts/precompute_text_embeds.py \
  --data data/prepared/libero --wan checkpoints/Wan2.1-T2V-1.3B
if [[ "${OBS_ONLY:-0}" == 1 ]]; then
  torchrun --standalone --nproc_per_node="${GPUS:-4}" -m loopskip.wam.observations
else
  PYTHONPATH=third_git/LoopedWAM/src torchrun --standalone --nproc_per_node="${GPUS:-4}" \
    third_git/LoopedWAM/scripts/precompute_latents.py \
    --data data/prepared/libero --vae checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth
fi
