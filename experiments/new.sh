#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )) || [[ ! $1 =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]; then
    echo '用法：bash experiments/new.sh <主题>，例如 intra-loop-skip 或 环内跳层' >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
day="$root/$(date -u +%F)"
mkdir -p -- "$day"

# Lock the day directory while allocating a number, even for different topics.
exec 9<"$day"
flock -x 9
next=1
for existing in "$day"/*-*/; do
    name=${existing%/}
    name=${name##*/}
    if [[ $name =~ ^([0-9]+)- ]]; then
        n=$((10#${BASH_REMATCH[1]}))
        if (( n >= next )); then next=$((n+1)); fi
    fi
done
printf -v target '%s/%02d-%s' "$day" "$next" "$1"
mkdir -- "$target"
flock -u 9

# Keep experiment commits and reverts separate from the parent repository.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR
git init -q "$target"
printf '%s\n' '/runs/' '/outputs/' '/checkpoints/' '/data/' '/autoresearch/' '__pycache__/' '.pytest_cache/' > "$target/.gitignore"
printf '# %s\n\n开始日期 %s UTC\n\n## 假设与对照\n\n## 复现命令\n\n## 结果与结论\n' "$1" "${day##*/}" > "$target/README.md"
printf '%s\n' "$target"
