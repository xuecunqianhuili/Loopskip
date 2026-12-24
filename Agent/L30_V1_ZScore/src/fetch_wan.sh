#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights
cd weights
exec 9>.fetch.lock
flock -n 9 || exit 73
base=https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/37ec512624d61f7aa208f7ea8140a131f93afc9a
for file in config.json diffusion_pytorch_model.safetensors; do
    dest=$file
    if [[ ! -e "$file" ]]; then
        dest=$file.part
        curl --proto '=https' --proto-redir '=https' -fsSL --retry 4 --connect-timeout 20 --speed-limit 4096 --speed-time 90 -C - "$base/$file" -o "$dest"
    fi
    if [[ "$file" = config.json ]]; then
        test "$(git hash-object "$dest")" = d203bef600b2f3c64fe1f5f53d70a2087f4ccd2f
    else
        echo "96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f  $dest" | sha256sum -c -
    fi
    if [[ $dest != "$file" ]]; then mv -n "$dest" "$file"; fi
    sha256sum "$file"
done
