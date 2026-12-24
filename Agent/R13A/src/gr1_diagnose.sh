set -e
source src/base.sh; source src/gr1_env.sh
export CUDA_VISIBLE_DEVICES=GPU-e846c8a6-3b0e-d274-498f-784b1717edce MUJOCO_EGL_DEVICE_ID=2 R13_GPU=2
exec 9>"$OUT/tmp/gpu2.lock"
flock -n 9
for i in 1; do "$OUT/env/gr1/bin/python" -u src/diagnose_gr.py; done
