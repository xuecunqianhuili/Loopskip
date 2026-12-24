# Source from the project root in easywam. Keep the shared harness tree read-only.
export WAM_HARNESS_ROOT="${WAM_HARNESS_ROOT:-/home/shared/RoboSIM/vla-evaluation-harness}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/outputs/wam_runs/harness_deps:$WAM_HARNESS_ROOT/src:$PWD/third_git/LoopedWAM/src:$PWD/simulator/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/outputs/libero_config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
# The framework's WebSocket is local even when the host uses an HTTP proxy.
export no_proxy="${no_proxy:-${NO_PROXY:-}},127.0.0.1,localhost,::1"
export NO_PROXY="$no_proxy"
