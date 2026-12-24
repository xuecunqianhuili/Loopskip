#!/bin/bash
set -eu
cd "$(dirname "$0")"
draft=$(mktemp .draft.XXXXXX)
for part in intro.md mechanism.md raw/closed_tables.md cases.md calibration.md raw/efficiency.md review.md recovery.md next.md; do
    if [[ "$part" == review.md && "$#" -eq 1 && "$1" == --pending ]];then
        printf '## 审查状态\n\n模型和评测已结束，已从原记录复算。07:45 起进入交付审查。\n\n' >>"$draft"
        continue
    fi
    cat "$part" >>"$draft"
    printf '\n' >>"$draft"
done
chmod 664 "$draft"
mv "$draft" RETURN.md
wc -cl RETURN.md
