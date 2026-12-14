#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs third_git simulator/datasets
while read -r dir revision remote; do
    case "${1:-all}" in
        core) [[ "$dir" == third_git/Looped-DiT || "$dir" == third_git/LoopedWAM ]] || continue ;;
        all) ;;
        *) echo "Usage: bash init_workspace.sh [core|all]" >&2; exit 2 ;;
    esac
    if [[ ! -e "$dir" ]]; then
        tmp=$(mktemp -d "$dir.XXXXXX")
        git init -q "$tmp"
        git -C "$tmp" remote add origin "$remote"
        git -C "$tmp" fetch --depth=1 origin "$revision"
        git -C "$tmp" checkout -q --detach FETCH_HEAD
        mv "$tmp" "$dir"
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$revision" ]]; then
        echo "Unexpected revision in $dir" >&2
        exit 1
    fi
done < references.lock
for suite in robomimic libero; do
    dest=simulator/datasets/${suite}_hdf5
    var=${suite^^}_ROOT
    if [[ ! -e "$dest" && -n "${!var:-}" ]]; then
        ln -s "$(realpath -e "${!var}")" "$dest"
    else
        mkdir -p "$dest"
    fi
done
