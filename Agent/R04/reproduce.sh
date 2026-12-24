#!/usr/bin/env bash
# Run from this snapshot. By default this only audits existing data, with CUDA hidden.
# bash reproduce.sh resume            resume any incomplete stages in tmux
# bash reproduce.sh new R04_repeat   fresh isolated run with new plan IDs, never overwrite R04
# bash reproduce.sh hashes            verify archived code, results and checkpoints
# bash reproduce.sh audit             regenerate tables once the four groups are complete
set -e
cd "$(dirname "$0")"
root=$PWD
case "${1:-audit}" in
hashes)
    python integrity.py
    ;;
audit)
    flock -n raw/pipeline.lock true
    (source env.sh ""; python "$R/audit.py" all)
    python diagnostics.py
    python training/health_interval.py
    python archive.py
    ;;
resume)
    if [[ -s raw/E3.done && -s audit.json ]];then echo "All four groups completed. Use audit.";exit 0;fi
    bash resume.sh
    ;;
new)
    [[ "$2" =~ ^R04_[a-zA-Z0-9_-]+$ ]]
    dest=$(realpath ..)/"$2"
    mkdir "$dest"
    mkdir -p "$dest"/{plans,recordings,results,logs,raw,training/checkpoints,router}
    cp -a ./*.sh ./*.py work "$dest/"
    cp -a training/{*.sh,*.py,*.yaml,trainwork,stage1.patch,SHA256SUMS,README.md} "$dest/training/"
    cp -a router/{*.sh,*.py,stage2.05.yaml.ref,extract.diff,README.md} "$dest/router/"
    cp -a raw/devices.json "$dest/raw/"
    cd "$dest"
    sed -i "s@$root/work/@$dest/work/@g" work/outputs/libero_config/config.yaml training/trainwork/outputs/libero_config/config.yaml
    for e in easywam loopskip; do /home/jmguo/miniconda3/envs/$e/bin/python environment.py; done
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    for check in --verify-source --verify-sampler;do
        /home/jmguo/miniconda3/envs/loopskip/bin/python training/audit.py "$check"
    done
    bash router/run.sh --audit
    python egl_uuid.py >raw/devices_now.json
    cp raw/devices_now.json raw/devices.json
    for g in {0..7}; do
        (source env.sh "$g"; python -u "$R/reboot_probe.py" >"$R/logs/reboot_$g.log" 2>&1
         cp "$R/raw/reboot_$g.json" "$R/raw/smoke_$g.json") &
    done
    wait
    for g in {0..7}; do test -s raw/smoke_$g.json;done
    bash resume.sh
    ;;
*) exit 64 ;;
esac
# pipeline.sh, next.sh and supervise.py run each foreground command as a child of the
# single tmux pipeline. CUDA_VISIBLE_DEVICES is always assembled from validated UUIDs.
# P1, E1, E2, E3   python freeze.py "$id" && python supervise.py "$id" 0 1 2 3 4 5 6
# Stage 1          python supervise.py train 0 1 2 3 4 5 6 7
#                  -> bash training/resume.sh (torch.distributed.run --resume)
# Stage 2          python supervise.py router 0 1 2 3 4 5 6 7
#                  -> bash router/run.sh "$PWD/training/checkpoints/epoch_10.pt"
