export OUT=/home/jmguo/code/LooSkip/Agent/R13A REPO=/home/jmguo/code/LooSkip
export PY=/home/jmguo/miniconda3/envs/loopskip/bin/python OFF="$REPO/third_git/LoopedWAM"
cd "$OUT"
umask 077
ulimit -c 0
export HOME=$OUT/home TMPDIR=$OUT/tmp TEMP=$OUT/tmp TMP=$OUT/tmp TORCH_HOME=$OUT/cache/torch XDG_CACHE_HOME=$OUT/cache XDG_CONFIG_HOME=$OUT/home/.config
export HF_HOME=$OUT/cache/hf CUDA_CACHE_PATH=$OUT/cache/cuda NUMBA_CACHE_DIR=$OUT/cache/numba MPLCONFIGDIR=$OUT/cache/mpl TRITON_CACHE_DIR=$OUT/cache/triton
export PIP_CACHE_DIR=$OUT/cache/pip PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$OUT/env/vulkan/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
unset PYTHONPATH
mkdir -p tmp home cache logs plans checks results review
